namespace Pacer.Core;

public sealed class BatchSchedulerOptions
{
    /// <summary>Upper bound on rows dispatched in one call to the model.</summary>
    public int MaxBatchSize { get; init; } = 32;

    /// <summary>
    /// How long the scheduler will hold a partial batch waiting for company.
    /// This is the whole latency/throughput tradeoff: longer windows fill
    /// batches and raise throughput, at the cost of queue time on every request.
    /// </summary>
    public TimeSpan MaxWait { get; init; } = TimeSpan.FromMilliseconds(5);

    /// <summary>
    /// Bounded admission queue. Beyond this the server sheds load rather than
    /// accepting work it cannot serve, which is what keeps the tail bounded
    /// under overload.
    /// </summary>
    public int QueueCapacity { get; init; } = 1024;

    /// <summary>
    /// Dispatch early once no new request has arrived for this long. A fixed
    /// MaxWait alone makes every request pay the full window at low load, where
    /// no batch was ever going to form. Set to zero to wait out MaxWait always.
    /// </summary>
    public TimeSpan QuietPeriod { get; init; } = TimeSpan.FromMicroseconds(250);
}
