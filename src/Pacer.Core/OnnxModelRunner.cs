using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace Pacer.Core;

/// <summary>
/// Wraps an ONNX model whose first dimension is a dynamic batch axis.
/// Not thread safe by design: only the scheduler's single dispatch loop calls it.
/// </summary>
public sealed class OnnxModelRunner : IModelRunner, IDisposable
{
    private readonly InferenceSession _session;
    private readonly string _inputName;
    private readonly string _outputName;

    public OnnxModelRunner(string modelPath, int maxBatchSize = 128)
    {
        _session = new InferenceSession(modelPath);
        var input = _session.InputMetadata.First();
        var output = _session.OutputMetadata.First();
        _inputName = input.Key;
        _outputName = output.Key;

        InputWidth = DimensionsAfterBatch(input.Value.Dimensions);
        OutputWidth = DimensionsAfterBatch(output.Value.Dimensions);
        MaxBatchSize = maxBatchSize;
    }

    public int InputWidth { get; }
    public int OutputWidth { get; }
    public int MaxBatchSize { get; }

    private static int DimensionsAfterBatch(int[] dimensions)
    {
        var width = 1;
        for (var i = 1; i < dimensions.Length; i++)
            width *= dimensions[i] <= 0 ? 1 : dimensions[i];
        return width;
    }

    public float[] Run(ReadOnlySpan<float> batchedInput, int batchSize)
    {
        var tensor = new DenseTensor<float>(batchedInput.ToArray(), [batchSize, InputWidth]);
        using var results =
            _session.Run([NamedOnnxValue.CreateFromTensor(_inputName, tensor)]);
        return results.First(r => r.Name == _outputName).AsEnumerable<float>().ToArray();
    }

    public void Dispose() => _session.Dispose();
}
