namespace Pacer.Core;

// A zero TimeSpan disables the knob it belongs to.
public sealed class BatchSchedulerOptions
{
    public int MaxBatchSize { get; init; } = 32;

    public TimeSpan MaxWait { get; init; } = TimeSpan.FromMilliseconds(5);

    public int QueueCapacity { get; init; } = 1024;

    public TimeSpan QuietPeriod { get; init; } = TimeSpan.FromMicroseconds(250);

    public TimeSpan MaxQueueWait { get; init; } = TimeSpan.Zero;

    public TimeSpan RequestDeadline { get; init; } = TimeSpan.Zero;
}
