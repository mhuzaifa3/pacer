using System.Diagnostics;

namespace Pacer.Core;

public sealed class InferenceRequest
{
    private readonly TaskCompletionSource<float[]> _completion =
        new(TaskCreationOptions.RunContinuationsAsynchronously);
    private readonly CancellationToken _caller;

    public InferenceRequest(float[] input, long enqueuedTimestamp,
                            CancellationToken caller = default)
    {
        Input = input;
        EnqueuedTimestamp = enqueuedTimestamp;
        _caller = caller;
    }

    public float[] Input { get; }
    public long EnqueuedTimestamp { get; }
    public Task<float[]> Completion => _completion.Task;

    public TimeSpan QueueTime => Stopwatch.GetElapsedTime(EnqueuedTimestamp);

    public bool IsAbandoned => _caller.IsCancellationRequested;

    public void Complete(float[] output) => _completion.TrySetResult(output);
    public void Fail(Exception error) => _completion.TrySetException(error);
    public void Abandon() => _completion.TrySetCanceled(_caller);
}
