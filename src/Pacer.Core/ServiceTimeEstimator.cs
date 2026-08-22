namespace Pacer.Core;

public sealed class ServiceTimeEstimator
{
    private const double Alpha = 0.1;
    private double _perRowMs;

    public double PerRowMs => Volatile.Read(ref _perRowMs);

    public void Record(TimeSpan inference, int batchSize)
    {
        if (batchSize <= 0) return;

        // D rows drain in (D / batch) * latency, so depth times per-row is the wait.
        var sample = inference.TotalMilliseconds / batchSize;
        var current = _perRowMs;
        Volatile.Write(ref _perRowMs, current == 0 ? sample : current + Alpha * (sample - current));
    }

    public TimeSpan EstimatedWait(int queueDepth) =>
        TimeSpan.FromMilliseconds(queueDepth * PerRowMs);
}
