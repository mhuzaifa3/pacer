namespace Pacer.Core;

public sealed class QueueFullException() : Exception("inference queue is full");

public sealed class QueueWaitExceededException(TimeSpan estimated, TimeSpan budget)
    : Exception($"estimated queue wait {estimated.TotalMilliseconds:0.##}ms " +
                $"exceeds the {budget.TotalMilliseconds:0.##}ms budget")
{
    public TimeSpan Estimated { get; } = estimated;
    public TimeSpan Budget { get; } = budget;
}

public sealed class DeadlineExceededException(TimeSpan waited, TimeSpan deadline)
    : Exception($"request waited {waited.TotalMilliseconds:0.###}ms, " +
                $"past its {deadline.TotalMilliseconds:0.###}ms deadline")
{
    public TimeSpan Waited { get; } = waited;
    public TimeSpan Deadline { get; } = deadline;
}
