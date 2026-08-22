using Pacer.Core;

namespace Pacer.Tests;

// Each output row depends only on its own input row, so contamination is visible.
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

    public int RowsSeen
    {
        get { lock (_batchSizes) return _batchSizes.Sum(); }
    }

    public void Run(ReadOnlyMemory<float> batchedInput, int batchSize, Memory<float> output)
    {
        lock (_batchSizes) _batchSizes.Add(batchSize);
        if (_latency > TimeSpan.Zero) Thread.Sleep(_latency);

        var input = batchedInput.Span;
        var results = output.Span;
        for (var row = 0; row < batchSize; row++)
        {
            var sum = 0f;
            for (var col = 0; col < InputWidth; col++)
                sum += input[row * InputWidth + col];
            for (var col = 0; col < OutputWidth; col++)
                results[row * OutputWidth + col] = sum * (col + 1);
        }
    }
}
