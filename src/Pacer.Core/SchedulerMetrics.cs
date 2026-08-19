using System.Diagnostics.Metrics;

namespace Pacer.Core;

/// <summary>Instrumentation for the serving path, exported via OpenTelemetry.</summary>
public sealed class SchedulerMetrics : IDisposable
{
    public const string MeterName = "Pacer.Scheduler";

    private readonly Meter _meter;
    private int _queueDepth;

    public SchedulerMetrics()
    {
        _meter = new Meter(MeterName);
        Admitted = _meter.CreateCounter<long>("pacer.requests.admitted");
        Rejected = _meter.CreateCounter<long>("pacer.requests.rejected");
        BatchSize = _meter.CreateHistogram<int>("pacer.batch.size");
        QueueTimeMs = _meter.CreateHistogram<double>("pacer.queue.time", "ms");
        InferenceMs = _meter.CreateHistogram<double>("pacer.inference.time", "ms");
        _meter.CreateObservableGauge("pacer.queue.depth", () => Volatile.Read(ref _queueDepth));
    }

    public Counter<long> Admitted { get; }
    public Counter<long> Rejected { get; }
    public Histogram<int> BatchSize { get; }
    public Histogram<double> QueueTimeMs { get; }
    public Histogram<double> InferenceMs { get; }

    public void QueueDepthChanged(int delta) => Interlocked.Add(ref _queueDepth, delta);

    public void Dispose() => _meter.Dispose();
}
