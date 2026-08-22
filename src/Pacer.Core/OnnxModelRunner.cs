using System.Runtime.InteropServices;
using Microsoft.ML.OnnxRuntime;

namespace Pacer.Core;

public sealed class OnnxModelRunner : IModelRunner, IDisposable
{
    private readonly InferenceSession _session;
    private readonly RunOptions _runOptions = new();
    private readonly string[] _inputNames;
    private readonly string[] _outputNames;

    // Reused per call: the session is single threaded and ORT copies the shape.
    private readonly long[] _inputShape = [0, 0];
    private readonly long[] _outputShape = [0, 0];

    public OnnxModelRunner(string modelPath, int maxBatchSize = 128)
    {
        _session = new InferenceSession(modelPath);
        var input = _session.InputMetadata.First();
        var output = _session.OutputMetadata.First();
        _inputNames = [input.Key];
        _outputNames = [output.Key];

        InputWidth = DimensionsAfterBatch(input.Value.Dimensions);
        OutputWidth = DimensionsAfterBatch(output.Value.Dimensions);
        MaxBatchSize = maxBatchSize;

        _inputShape[1] = InputWidth;
        _outputShape[1] = OutputWidth;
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

    public void Run(ReadOnlyMemory<float> batchedInput, int batchSize, Memory<float> output)
    {
        _inputShape[0] = batchSize;
        _outputShape[0] = batchSize;

        // ORT only reads this, but CreateTensorValueFromMemory has no read-only overload.
        var readable = MemoryMarshal.AsMemory(batchedInput[..(batchSize * InputWidth)]);

        using var inputValue = OrtValue.CreateTensorValueFromMemory(
            OrtMemoryInfo.DefaultInstance, readable, _inputShape);
        using var outputValue = OrtValue.CreateTensorValueFromMemory(
            OrtMemoryInfo.DefaultInstance, output[..(batchSize * OutputWidth)], _outputShape);

        _session.Run(_runOptions, _inputNames, [inputValue], _outputNames, [outputValue]);
    }

    public void Dispose()
    {
        _runOptions.Dispose();
        _session.Dispose();
    }
}
