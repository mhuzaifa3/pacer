using System.Buffers;
using System.Diagnostics;
using System.Threading.Channels;

namespace Pacer.Core;

public sealed class BatchScheduler : IAsyncDisposable
{
    private readonly IModelRunner _runner;
    private readonly BatchSchedulerOptions _options;
    private readonly SchedulerMetrics _metrics;
    private readonly ServiceTimeEstimator _serviceTime = new();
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
            // DropWrite reports success while dropping, hanging the caller forever.
            FullMode = BoundedChannelFullMode.Wait,
            SingleReader = true,
        });
        _metrics.TrackQueueWait(() => EstimatedWait().TotalMilliseconds);
        _loop = Task.Run(() => RunLoopAsync(_shutdown.Token));
    }

    public TimeSpan EstimatedWait() => _serviceTime.EstimatedWait(_metrics.QueueDepth);

    public bool TryEnqueue(float[] input, out Task<float[]> completion) =>
        TryEnqueue(input, CancellationToken.None, out completion);

    public bool TryEnqueue(float[] input, CancellationToken caller, out Task<float[]> completion)
    {
        if (input.Length != _runner.InputWidth)
            throw new ArgumentException(
                $"expected {_runner.InputWidth} features, got {input.Length}", nameof(input));

        if (_options.MaxQueueWait > TimeSpan.Zero)
        {
            var estimated = EstimatedWait();
            if (estimated > _options.MaxQueueWait)
            {
                _metrics.Reject("queue_wait");
                completion = Task.FromException<float[]>(
                    new QueueWaitExceededException(estimated, _options.MaxQueueWait));
                return false;
            }
        }

        var request = new InferenceRequest(input, Stopwatch.GetTimestamp(), caller);
        if (!_queue.Writer.TryWrite(request))
        {
            _metrics.Reject("queue_full");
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

        var live = 0;
        for (var i = 0; i < batch.Count; i++)
        {
            var request = batch[i];
            _metrics.QueueTimeMs.Record(request.QueueTime.TotalMilliseconds);
            if (ShouldDrop(request)) continue;
            batch[live++] = request;
        }
        batch.RemoveRange(live, batch.Count - live);
        if (batch.Count == 0) return;

        _metrics.BatchSize.Record(batch.Count);

        var width = _runner.InputWidth;
        var outputWidth = _runner.OutputWidth;
        var input = ArrayPool<float>.Shared.Rent(batch.Count * width);
        var output = ArrayPool<float>.Shared.Rent(batch.Count * outputWidth);
        try
        {
            for (var row = 0; row < batch.Count; row++)
                batch[row].Input.CopyTo(input, row * width);

            var started = Stopwatch.GetTimestamp();
            try
            {
                _runner.Run(input.AsMemory(0, batch.Count * width), batch.Count,
                            output.AsMemory(0, batch.Count * outputWidth));
            }
            catch (Exception error)
            {
                foreach (var request in batch) request.Fail(error);
                return;
            }

            var elapsed = Stopwatch.GetElapsedTime(started);
            _metrics.InferenceMs.Record(elapsed.TotalMilliseconds);
            _serviceTime.Record(elapsed, batch.Count);

            for (var row = 0; row < batch.Count; row++)
            {
                // Caller keeps this after the pooled buffer goes back, so never pool it.
                var slice = new float[outputWidth];
                output.AsSpan(row * outputWidth, outputWidth).CopyTo(slice);
                batch[row].Complete(slice);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(input);
            ArrayPool<float>.Shared.Return(output);
        }
    }

    private bool ShouldDrop(InferenceRequest request)
    {
        if (request.IsAbandoned)
        {
            _metrics.Abandoned.Add(1);
            request.Abandon();
            return true;
        }

        if (_options.RequestDeadline > TimeSpan.Zero &&
            request.QueueTime > _options.RequestDeadline)
        {
            _metrics.Expired.Add(1);
            request.Fail(new DeadlineExceededException(request.QueueTime, _options.RequestDeadline));
            return true;
        }

        return false;
    }

    private static void DrainOnShutdown(ChannelReader<InferenceRequest> reader,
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
