namespace Pacer.Core;

/// <summary>
/// A model that can run a batch of rows at once. Implementations must treat
/// input as row-major [batch, InputWidth] and return [batch, OutputWidth].
/// </summary>
public interface IModelRunner
{
    int InputWidth { get; }
    int OutputWidth { get; }
    int MaxBatchSize { get; }

    float[] Run(ReadOnlySpan<float> batchedInput, int batchSize);
}
