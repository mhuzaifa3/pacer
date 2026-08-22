using Pacer.Core;

namespace Pacer.Tests;

public sealed class OnnxEquivalenceTests(Xunit.Abstractions.ITestOutputHelper output)
{
    private static string ModelPath()
    {
        var directory = new DirectoryInfo(AppContext.BaseDirectory);
        while (directory is not null)
        {
            var candidate = Path.Combine(directory.FullName, "models", "mlp.onnx");
            if (File.Exists(candidate)) return candidate;
            directory = directory.Parent;
        }
        throw new FileNotFoundException("models/mlp.onnx not found; run scripts/make_model.py");
    }

    private static float[] SingleRow(IModelRunner runner, float[] row)
    {
        var output = new float[runner.OutputWidth];
        runner.Run(row, 1, output);
        return output;
    }

    private static float[][] Inputs(int count, int width)
    {
        var rng = new Random(7);
        return Enumerable.Range(0, count)
            .Select(_ => Enumerable.Range(0, width)
                .Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray())
            .ToArray();
    }

    [Fact]
    public void BatchedInferenceMatchesSingleRowInference()
    {
        using var runner = new OnnxModelRunner(ModelPath());
        var rows = Inputs(32, runner.InputWidth);

        var flattened = new float[rows.Length * runner.InputWidth];
        for (var i = 0; i < rows.Length; i++)
            rows[i].CopyTo(flattened, i * runner.InputWidth);
        var batched = new float[rows.Length * runner.OutputWidth];
        runner.Run(flattened, rows.Length, batched);

        var maxDelta = 0f;
        var single = new float[runner.OutputWidth];
        for (var i = 0; i < rows.Length; i++)
        {
            runner.Run(rows[i], 1, single);
            for (var j = 0; j < runner.OutputWidth; j++)
            {
                var delta = Math.Abs(single[j] - batched[i * runner.OutputWidth + j]);
                maxDelta = Math.Max(maxDelta, delta);
            }
        }

        // Batching changes the GEMM shape, so the tolerance is the serving contract.
        output.WriteLine($"max |batched - single| across {rows.Length} rows: {maxDelta:E3}");
        Assert.True(maxDelta < 1e-5f, $"max difference {maxDelta:E3} exceeded tolerance");
    }

    [Fact]
    public void RunnerStaysCorrectAcrossChangingBatchSizes()
    {
        using var runner = new OnnxModelRunner(ModelPath());
        var rows = Inputs(32, runner.InputWidth);
        var expected = rows.Select(row => SingleRow(runner, row)).ToArray();

        foreach (var size in (int[])[32, 1, 7, 32, 3, 16])
        {
            var flattened = new float[size * runner.InputWidth];
            for (var i = 0; i < size; i++)
                rows[i].CopyTo(flattened, i * runner.InputWidth);
            var batched = new float[size * runner.OutputWidth];
            runner.Run(flattened, size, batched);

            for (var i = 0; i < size; i++)
                for (var j = 0; j < runner.OutputWidth; j++)
                    Assert.True(
                        Math.Abs(expected[i][j] - batched[i * runner.OutputWidth + j]) < 1e-5f,
                        $"batch {size} row {i} column {j} diverged");
        }
    }

    [Fact]
    public async Task SchedulerPreservesPerRowResultsUnderConcurrency()
    {
        using var runner = new OnnxModelRunner(ModelPath());
        using var metrics = new SchedulerMetrics();
        await using var scheduler = new BatchScheduler(runner, new BatchSchedulerOptions
        {
            MaxBatchSize = 16,
            MaxWait = TimeSpan.FromMilliseconds(10),
        }, metrics);

        var rows = Inputs(64, runner.InputWidth);
        var expected = rows.Select(row => SingleRow(runner, row)).ToArray();

        var tasks = rows.Select(row =>
        {
            Assert.True(scheduler.TryEnqueue(row, out var completion));
            return completion;
        }).ToArray();
        var actual = await Task.WhenAll(tasks);

        for (var i = 0; i < rows.Length; i++)
            for (var j = 0; j < runner.OutputWidth; j++)
                Assert.True(Math.Abs(expected[i][j] - actual[i][j]) < 1e-5f,
                            $"row {i} column {j} diverged");
    }
}
