using System.Diagnostics;
using System.Threading.Channels;

namespace Pacer.Core;

/// <summary>
/// Accumulates requests into batches bounded by size and wait time, then runs
/// them through the model on a single dispatch loop.
/// </summary>
public sealed class BatchScheduler : IAsyncDisposable
{
    private readonly IModelRunner _runner;
    private readonly BatchSchedulerOptions _options;
    private readonly SchedulerMetrics _metrics;
    private readonly Channel<InferenceRequest> _queue;
    private readonly CancellationTokenSource _shutdown = new();
    private readonly Task _loop;
    private readonly int _maxBatchSize;

    public BatchScheduler(IModelRunner runner, BatchSchedulerOptions options,
                          SchedulerMetrics metrics)
    {
        _runner = runner;
        _options = options;
        _metrics = metrics;
        _maxBatchSize = Math.Min(options.MaxBatchSize, runner.MaxBatchSize);
        _queue = Channel.CreateBounded<InferenceRequest>(new BoundedChannelOptions(options.QueueCapacity)
        {
            // Wait, not DropWrite: DropWrite makes TryWrite report success while
            // discarding the item, which would leave the caller awaiting a task
            // that never completes.
            FullMode = BoundedChannelFullMode.Wait,
            SingleReader = true,
        });
        _loop = Task.Run(() => RunLoopAsync(_shutdown.Token));
    }

    /// <summary>
    /// Returns false when the queue is full, which the server surfaces as 503.
    /// Shedding here is deliberate: accepting the request would only move the
    /// failure to a timeout later, after the work had already been paid for.
    /// </summary>
    public bool TryEnqueue(float[] input, out Task<float[]> completion)
    {
        if (input.Length != _runner.InputWidth)
            throw new ArgumentException(
                $"expected {_runner.InputWidth} features, got {input.Length}", nameof(input));

        var request = new InferenceRequest(input, Stopwatch.GetTimestamp());
        if (!_queue.Writer.TryWrite(request))
        {
            _metrics.Rejected.Add(1);
            completion = Task.FromException<float[]>(new QueueFullException());
            return false;
        }

        _metrics.Admitted.Add(1);
        _metrics.QueueDepthChanged(1);
        completion = request.Completion;
        return true;
    }

    private async Task RunLoopAsync(CancellationToken token)
    {
        var batch = new List<InferenceRequest>(_maxBatchSize);
        var reader = _queue.Reader;

        while (!token.IsCancellationRequested)
        {
            try
            {
                if (!await reader.WaitToReadAsync(token).ConfigureAwait(false)) break;
            }
            catch (OperationCanceledException) { break; }

            if (!reader.TryRead(out var first)) continue;

            batch.Clear();
            batch.Add(first);
            await FillBatchAsync(reader, batch, token).ConfigureAwait(false);
            Dispatch(batch);
        }

        DrainOnShutdown(reader, batch);
    }

    private async Task FillBatchAsync(ChannelReader<InferenceRequest> reader,
                                      List<InferenceRequest> batch, CancellationToken token)
    {
        if (_options.MaxWait <= TimeSpan.Zero) 
        {
            while (batch.Count < _maxBatchSize && reader.TryRead(out var immediate))
                batch.Add(immediate);
            return;
        }

        var windowStart = Stopwatch.GetTimestamp();
        while (batch.Count < _maxBatchSize)
        {
            if (reader.TryRead(out var next))
            {
                batch.Add(next);
                continue;
            }

            var remaining = _options.MaxWait - Stopwatch.GetElapsedTime(windowStart);
            if (remaining <= TimeSpan.Zero) break;

            // Wait in quiet-period slices rather than one long sleep, so a lull
            // in arrivals dispatches the partial batch immediately instead of
            // holding it for the full window.
            var slice = _options.QuietPeriod > TimeSpan.Zero
                ? (remaining < _options.QuietPeriod ? remaining : _options.QuietPeriod)
                : remaining;

            using var window = CancellationTokenSource.CreateLinkedTokenSource(token);
            window.CancelAfter(slice);
            try
            {
                if (!await reader.WaitToReadAsync(window.Token).ConfigureAwait(false)) break;
            }
            catch (OperationCanceledException)
            {
                break;
            }
        }
    }

    private void Dispatch(List<InferenceRequest> batch)
    {
        _metrics.QueueDepthChanged(-batch.Count);
        _metrics.BatchSize.Record(batch.Count);
        foreach (var request in batch)
            _metrics.QueueTimeMs.Record(request.QueueTime.TotalMilliseconds);

        var width = _runner.InputWidth;
        var flattened = new float[batch.Count * width];
        for (var row = 0; row < batch.Count; row++)
            batch[row].Input.CopyTo(flattened, row * width);

        float[] outputs;
        var started = Stopwatch.GetTimestamp();
        try
        {
            outputs = _runner.Run(flattened, batch.Count);
        }
        catch (Exception error)
        {
            foreach (var request in batch) request.Fail(error);
            return;
        }
        _metrics.InferenceMs.Record(Stopwatch.GetElapsedTime(started).TotalMilliseconds);

        var outputWidth = _runner.OutputWidth;
        for (var row = 0; row < batch.Count; row++)
        {
            var slice = new float[outputWidth];
            Array.Copy(outputs, row * outputWidth, slice, 0, outputWidth);
            batch[row].Complete(slice);
        }
    }

    private void DrainOnShutdown(ChannelReader<InferenceRequest> reader,
                                 List<InferenceRequest> batch)
    {
        batch.Clear();
        while (reader.TryRead(out var pending)) batch.Add(pending);
        foreach (var request in batch)
            request.Fail(new OperationCanceledException("server shutting down"));
    }

    public async ValueTask DisposeAsync()
    {
        _queue.Writer.TryComplete();
        await _shutdown.CancelAsync().ConfigureAwait(false);
        try { await _loop.ConfigureAwait(false); } catch (OperationCanceledException) { }
        _shutdown.Dispose();
    }
}

public sealed class QueueFullException() : Exception("inference queue is full");
