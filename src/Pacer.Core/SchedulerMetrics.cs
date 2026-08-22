using System.Diagnostics.Metrics;

namespace Pacer.Core;

public sealed class SchedulerMetrics : IDisposable
{
    public const string MeterName = "Pacer.Scheduler";

    private readonly Meter _meter;
    private int _queueDepth;
    private Func<double>? _queueWaitMs;

    public SchedulerMetrics()
    {
        _meter = new Meter(MeterName);
        Admitted = _meter.CreateCounter<long>("pacer.requests.admitted");
        Rejected = _meter.CreateCounter<long>("pacer.requests.rejected");
        Expired = _meter.CreateCounter<long>("pacer.requests.expired");
        Abandoned = _meter.CreateCounter<long>("pacer.requests.abandoned");
        BatchSize = _meter.CreateHistogram<int>("pacer.batch.size");
        QueueTimeMs = _meter.CreateHistogram<double>("pacer.queue.time", "ms");
        InferenceMs = _meter.CreateHistogram<double>("pacer.inference.time", "ms");
        _meter.CreateObservableGauge("pacer.queue.depth", () => QueueDepth);
        _meter.CreateObservableGauge("pacer.queue.wait.estimate",
            () => _queueWaitMs?.Invoke() ?? 0, "ms");
    }

    public Counter<long> Admitted { get; }
    public Counter<long> Rejected { get; }

    public Counter<long> Expired { get; }

    public Counter<long> Abandoned { get; }

    public Histogram<int> BatchSize { get; }
    public Histogram<double> QueueTimeMs { get; }
    public Histogram<double> InferenceMs { get; }

    public int QueueDepth => Volatile.Read(ref _queueDepth);

    public void QueueDepthChanged(int delta) => Interlocked.Add(ref _queueDepth, delta);

    public void Reject(string reason) =>
        Rejected.Add(1, new KeyValuePair<string, object?>("reason", reason));

    public void TrackQueueWait(Func<double> estimateMs) => _queueWaitMs = estimateMs;

    public void Dispose() => _meter.Dispose();
}
