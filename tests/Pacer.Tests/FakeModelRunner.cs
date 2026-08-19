using Pacer.Core;

namespace Pacer.Tests;

/// <summary>
/// Deterministic stand-in for a model: each output row depends only on its own
/// input row, so any cross-row contamination in the scheduler shows up as a
/// wrong answer rather than a silent reordering.
/// </summary>
public sealed class FakeModelRunner : IModelRunner
{
    private readonly List<int> _batchSizes = [];
    private readonly TimeSpan _latency;

    public FakeModelRunner(int inputWidth = 4, int outputWidth = 2, int maxBatchSize = 64,
                           TimeSpan latency = default)
    {
        InputWidth = inputWidth;
        OutputWidth = outputWidth;
        MaxBatchSize = maxBatchSize;
        _latency = latency;
    }

    public int InputWidth { get; }
    public int OutputWidth { get; }
    public int MaxBatchSize { get; }

    public IReadOnlyList<int> BatchSizes
    {
        get { lock (_batchSizes) return _batchSizes.ToArray(); }
    }

    public float[] Run(ReadOnlySpan<float> batchedInput, int batchSize)
    {
        lock (_batchSizes) _batchSizes.Add(batchSize);
        if (_latency > TimeSpan.Zero) Thread.Sleep(_latency);

        var output = new float[batchSize * OutputWidth];
        for (var row = 0; row < batchSize; row++)
        {
            var sum = 0f;
            for (var col = 0; col < InputWidth; col++)
                sum += batchedInput[row * InputWidth + col];
            for (var col = 0; col < OutputWidth; col++)
                output[row * OutputWidth + col] = sum * (col + 1);
        }
        return output;
    }
}
