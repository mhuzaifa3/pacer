using System.Diagnostics;

namespace Pacer.Core;

/// <summary>One inference in flight, from admission to completion.</summary>
public sealed class InferenceRequest
{
    private readonly TaskCompletionSource<float[]> _completion =
        new(TaskCreationOptions.RunContinuationsAsynchronously);

    public InferenceRequest(float[] input, long enqueuedTimestamp)
    {
        Input = input;
        EnqueuedTimestamp = enqueuedTimestamp;
    }

    public float[] Input { get; }
    public long EnqueuedTimestamp { get; }
    public Task<float[]> Completion => _completion.Task;

    public TimeSpan QueueTime => Stopwatch.GetElapsedTime(EnqueuedTimestamp);

    public void Complete(float[] output) => _completion.TrySetResult(output);
    public void Fail(Exception error) => _completion.TrySetException(error);
}
