using Pacer.Core;

namespace Pacer.Tests;

public sealed class BatchSchedulerTests
{
    private static BatchScheduler Build(IModelRunner runner, BatchSchedulerOptions options,
                                        out SchedulerMetrics metrics)
    {
        metrics = new SchedulerMetrics();
        return new BatchScheduler(runner, options, metrics);
    }

    [Fact]
    public async Task BatchedResultMatchesSingleRequestResult()
    {
        var runner = new FakeModelRunner();
        await using var batched = Build(runner, new BatchSchedulerOptions
        {
            MaxBatchSize = 16,
            MaxWait = TimeSpan.FromMilliseconds(50),
        }, out _);
        await using var single = Build(new FakeModelRunner(), new BatchSchedulerOptions
        {
            MaxBatchSize = 1,
            MaxWait = TimeSpan.Zero,
        }, out _);

        var inputs = Enumerable.Range(0, 16)
            .Select(i => new[] { i * 1f, i + 0.5f, -i, 2f })
            .ToArray();

        var batchedTasks = inputs.Select(input =>
        {
            Assert.True(batched.TryEnqueue(input, out var completion));
            return completion;
        }).ToArray();
        var batchedResults = await Task.WhenAll(batchedTasks);

        foreach (var (input, expected) in inputs.Zip(batchedResults))
        {
            Assert.True(single.TryEnqueue(input, out var completion));
            Assert.Equal(await completion, expected);
        }
    }

    [Fact]
    public async Task ResultsAreNotReorderedAcrossABatch()
    {
        var runner = new FakeModelRunner();
        await using var scheduler = Build(runner, new BatchSchedulerOptions
        {
            MaxBatchSize = 8,
            MaxWait = TimeSpan.FromMilliseconds(50),
        }, out _);

        var tasks = Enumerable.Range(1, 8).Select(i =>
        {
            Assert.True(scheduler.TryEnqueue([i, 0, 0, 0], out var completion));
            return (i, completion);
        }).ToArray();

        foreach (var (i, completion) in tasks)
        {
            var output = await completion;
            Assert.Equal(i, output[0]);
            Assert.Equal(i * 2, output[1]);
        }
    }

    [Fact]
    public async Task BatchNeverExceedsTheConfiguredMaximum()
    {
        var runner = new FakeModelRunner(maxBatchSize: 64);
        await using var scheduler = Build(runner, new BatchSchedulerOptions
        {
            MaxBatchSize = 4,
            MaxWait = TimeSpan.FromMilliseconds(100),
        }, out _);

        var tasks = Enumerable.Range(0, 40).Select(i =>
        {
            scheduler.TryEnqueue([i, 0, 0, 0], out var completion);
            return completion;
        }).ToArray();
        await Task.WhenAll(tasks);

        Assert.All(runner.BatchSizes, size => Assert.InRange(size, 1, 4));
    }

    [Fact]
    public async Task ModelBatchLimitOverridesALargerSchedulerLimit()
    {
        var runner = new FakeModelRunner(maxBatchSize: 3);
        await using var scheduler = Build(runner, new BatchSchedulerOptions
        {
            MaxBatchSize = 32,
            MaxWait = TimeSpan.FromMilliseconds(100),
        }, out _);

        var tasks = Enumerable.Range(0, 30).Select(i =>
        {
            scheduler.TryEnqueue([i, 0, 0, 0], out var completion);
            return completion;
        }).ToArray();
        await Task.WhenAll(tasks);

        Assert.All(runner.BatchSizes, size => Assert.InRange(size, 1, 3));
    }

    [Fact]
    public async Task PartialBatchIsDispatchedAfterTheWaitWindow()
    {
        var runner = new FakeModelRunner();
        await using var scheduler = Build(runner, new BatchSchedulerOptions
        {
            MaxBatchSize = 64,
            MaxWait = TimeSpan.FromMilliseconds(20),
        }, out _);

        Assert.True(scheduler.TryEnqueue([1, 1, 1, 1], out var completion));
        var result = await completion.WaitAsync(TimeSpan.FromSeconds(5));

        Assert.Equal(4f, result[0]);
        Assert.Single(runner.BatchSizes);
    }

    [Fact]
    public async Task FullQueueShedsLoadInsteadOfAccepting()
    {
        var runner = new FakeModelRunner(latency: TimeSpan.FromMilliseconds(50));
        await using var scheduler = Build(runner, new BatchSchedulerOptions
        {
            MaxBatchSize = 1,
            MaxWait = TimeSpan.Zero,
            QueueCapacity = 4,
        }, out _);

        var accepted = 0;
        var rejected = 0;
        for (var i = 0; i < 200; i++)
        {
            if (scheduler.TryEnqueue([i, 0, 0, 0], out var completion))
            {
                accepted++;
                _ = completion.ContinueWith(_ => { }, TaskScheduler.Default);
            }
            else
            {
                rejected++;
            }
        }

        Assert.True(rejected > 0, "expected the bounded queue to shed load");
        Assert.True(accepted > 0);
    }

    [Fact]
    public async Task RejectedRequestFailsWithQueueFull()
    {
        var runner = new FakeModelRunner(latency: TimeSpan.FromMilliseconds(100));
        await using var scheduler = Build(runner, new BatchSchedulerOptions
        {
            MaxBatchSize = 1,
            MaxWait = TimeSpan.Zero,
            QueueCapacity = 1,
        }, out _);

        Task<float[]>? rejectedCompletion = null;
        for (var i = 0; i < 100 && rejectedCompletion is null; i++)
            if (!scheduler.TryEnqueue([i, 0, 0, 0], out var completion))
                rejectedCompletion = completion;

        Assert.NotNull(rejectedCompletion);
        await Assert.ThrowsAsync<QueueFullException>(() => rejectedCompletion!);
    }

    [Fact]
    public async Task WrongInputWidthIsRejectedBeforeQueueing()
    {
        await using var scheduler = Build(new FakeModelRunner(inputWidth: 4),
            new BatchSchedulerOptions(), out _);
        Assert.Throws<ArgumentException>(() => scheduler.TryEnqueue([1, 2], out _));
    }

    [Fact]
    public async Task ModelFailurePropagatesToEveryRequestInTheBatch()
    {
        await using var scheduler = Build(new ThrowingRunner(), new BatchSchedulerOptions
        {
            MaxBatchSize = 8,
            MaxWait = TimeSpan.FromMilliseconds(20),
        }, out _);

        var tasks = Enumerable.Range(0, 8).Select(i =>
        {
            scheduler.TryEnqueue([i, 0, 0, 0], out var completion);
            return completion;
        }).ToArray();

        foreach (var task in tasks)
            await Assert.ThrowsAsync<InvalidOperationException>(() => task);
    }

    [Fact]
    public async Task PooledBuffersDoNotLeakBetweenBatches()
    {
        var runner = new FakeModelRunner();
        await using var scheduler = Build(runner, new BatchSchedulerOptions
        {
            MaxBatchSize = 32,
            MaxWait = TimeSpan.FromMilliseconds(2),
        }, out _);

        foreach (var size in (int[])[32, 1, 17, 4, 29, 2, 32])
        {
            var pending = Enumerable.Range(1, size).Select(i =>
            {
                Assert.True(scheduler.TryEnqueue([i, i, i, i], out var completion));
                return (i, completion);
            }).ToArray();

            foreach (var (i, completion) in pending)
            {
                var output = await completion.WaitAsync(TimeSpan.FromSeconds(5));
                Assert.Equal(i * 4f, output[0]);
                Assert.Equal(i * 8f, output[1]);
            }
        }
    }

    private sealed class ThrowingRunner : IModelRunner
    {
        public int InputWidth => 4;
        public int OutputWidth => 2;
        public int MaxBatchSize => 32;
        public void Run(ReadOnlyMemory<float> batchedInput, int batchSize, Memory<float> output) =>
            throw new InvalidOperationException("model blew up");
    }
}
