namespace Pacer.Core;

public interface IModelRunner
{
    int InputWidth { get; }
    int OutputWidth { get; }
    int MaxBatchSize { get; }

    // Buffers are pooled and reused, so do not retain them or write to the input.
    void Run(ReadOnlyMemory<float> batchedInput, int batchSize, Memory<float> output);
}
