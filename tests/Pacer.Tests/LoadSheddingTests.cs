using Pacer.Core;

namespace Pacer.Tests;

public sealed class LoadSheddingTests
{
    private static BatchScheduler Build(IModelRunner runner, BatchSchedulerOptions options) =>
        new(runner, options, new SchedulerMetrics());

    [Fact]
    public async Task AbandonedRequestIsDroppedInsteadOfComputed()
    {
        var runner = new FakeModelRunner();
        await using var scheduler = Build(runner, new BatchSchedulerOptions
        {
            MaxBatchSize = 8,
            MaxWait = TimeSpan.FromMilliseconds(200),
            QuietPeriod = TimeSpan.Zero,
        });

        using var hangup = new CancellationTokenSource();
        Assert.True(scheduler.TryEnqueue([1, 1, 1, 1], hangup.Token, out var abandoned));
        Assert.True(scheduler.TryEnqueue([2, 2, 2, 2], out var kept));
        await hangup.CancelAsync();

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => abandoned);
        Assert.Equal(8f, (await kept)[0]);
        Assert.Equal(1, runner.RowsSeen);
    }

    [Fact]
    public async Task RequestPastItsDeadlineIsFailedInsteadOfComputed()
    {
        var runner = new FakeModelRunner();
        await using var scheduler = Build(runner, new BatchSchedulerOptions
        {
            MaxBatchSize = 8,
            MaxWait = TimeSpan.FromMilliseconds(200),
            QuietPeriod = TimeSpan.Zero,
            RequestDeadline = TimeSpan.FromMilliseconds(20),
        });

        Assert.True(scheduler.TryEnqueue([1, 1, 1, 1], out var completion));

        var late = await Assert.ThrowsAsync<DeadlineExceededException>(() => completion);
        Assert.Equal(TimeSpan.FromMilliseconds(20), late.Deadline);
        Assert.True(late.Waited > late.Deadline);
        Assert.Empty(runner.BatchSizes);
    }

    [Fact]
    public async Task RequestInsideItsDeadlineStillCompletes()
    {
        var runner = new FakeModelRunner();
        await using var scheduler = Build(runner, new BatchSchedulerOptions
        {
            MaxBatchSize = 8,
            MaxWait = TimeSpan.FromMilliseconds(5),
            RequestDeadline = TimeSpan.FromSeconds(5),
        });

        Assert.True(scheduler.TryEnqueue([1, 1, 1, 1], out var completion));

        Assert.Equal(4f, (await completion.WaitAsync(TimeSpan.FromSeconds(5)))[0]);
        Assert.Single(runner.BatchSizes);
    }

    [Fact]
    public async Task AdmissionRejectsOnEstimatedWaitLongBeforeTheQueueFills()
    {
        var runner = new FakeModelRunner(latency: TimeSpan.FromMilliseconds(40));
        await using var scheduler = Build(runner, new BatchSchedulerOptions
        {
            MaxBatchSize = 1,
            MaxWait = TimeSpan.Zero,
            QueueCapacity = 512,
            MaxQueueWait = TimeSpan.FromMilliseconds(100),
        });

        Assert.True(scheduler.TryEnqueue([1, 0, 0, 0], out var seed));
        await seed;

        var accepted = new List<Task<float[]>>();
        Task<float[]>? refused = null;
        for (var i = 0; i < 128 && refused is null; i++)
        {
            if (scheduler.TryEnqueue([i, 0, 0, 0], out var completion)) accepted.Add(completion);
            else refused = completion;
        }

        Assert.NotNull(refused);
        var shed = await Assert.ThrowsAsync<QueueWaitExceededException>(() => refused!);
        Assert.True(shed.Estimated > shed.Budget);

        Assert.InRange(accepted.Count, 1, 16);

        foreach (var task in accepted)
            try { await task; } catch { /* drained by disposal */ }
    }

    [Fact]
    public async Task ShutdownSettlesRequestsLeftInTheQueue()
    {
        var runner = new FakeModelRunner(latency: TimeSpan.FromMilliseconds(30));
        var scheduler = Build(runner, new BatchSchedulerOptions
        {
            MaxBatchSize = 1,
            MaxWait = TimeSpan.Zero,
            QueueCapacity = 64,
        });

        var tasks = Enumerable.Range(0, 32).Select(i =>
        {
            Assert.True(scheduler.TryEnqueue([i, 0, 0, 0], out var completion));
            return completion;
        }).ToArray();

        await scheduler.DisposeAsync();

        var settled = await Task.WhenAll(tasks.Select(async task =>
        {
            try { await task.WaitAsync(TimeSpan.FromSeconds(5)); return true; }
            catch (TimeoutException) { return false; }
            catch { return true; }
        }));

        Assert.All(settled, Assert.True);
        Assert.Contains(tasks, task => task.IsFaulted || task.IsCanceled);
    }
}
