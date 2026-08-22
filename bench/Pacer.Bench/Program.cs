using System.Diagnostics;
using Pacer.Core;

// Drives the scheduler in process, so the numbers exclude HTTP and JSON overhead.
var modelPath = ResolveModel("models/mlp.onnx")
                ?? throw new FileNotFoundException("run scripts/make_model.py first");

int[] concurrencies = [1, 4, 16, 64, 256];
const double MaxWaitMs = 5.0;
const int RequestsPerClient = 400;

(string Label, TimeSpan Quiet)[] modes =
[
    ("fixed window", TimeSpan.Zero),
    ("adaptive", TimeSpan.FromMicroseconds(250)),
];

Console.WriteLine($"pacer load sweep, MaxWait={MaxWaitMs}ms, {RequestsPerClient} requests per client\n");
Console.WriteLine($"{"mode",14} {"clients",8} {"throughput",12} {"p50",9} {"p99",10} {"p99.9",10} " +
                  $"{"batch",7} {"alloc/req",10} {"gen0",6}");

foreach (var (label, quiet) in modes)
{
    foreach (var clients in concurrencies)
    {
        var result = await RunAsync(modelPath, MaxWaitMs, quiet, clients, RequestsPerClient);
        Console.WriteLine($"{label,14} {clients,8} {result.Throughput,10:N0}/s " +
                          $"{result.P50,7:0.00}ms {result.P99,8:0.00}ms {result.P999,8:0.00}ms " +
                          $"{result.MeanBatch,7:0.0} {result.BytesPerRequest,8:0.0} B {result.Gen0,6}");
    }
    Console.WriteLine();
}

static async Task<Result> RunAsync(string modelPath, double waitMs, TimeSpan quiet,
                                   int clients, int perClient)
{
    using var inner = new OnnxModelRunner(modelPath);
    var runner = new BatchSizeRecordingRunner(inner);
    using var metrics = new SchedulerMetrics();
    await using var scheduler = new BatchScheduler(runner, new BatchSchedulerOptions
    {
        MaxBatchSize = 64,
        MaxWait = TimeSpan.FromMilliseconds(waitMs),
        QuietPeriod = quiet,
        QueueCapacity = 1 << 16,
    }, metrics);

    var rng = new Random(11);
    var payload = Enumerable.Range(0, runner.InputWidth)
        .Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();

    for (var i = 0; i < 200; i++)
    {
        scheduler.TryEnqueue(payload, out var warm);
        await warm;
    }
    runner.Reset();

    var latencies = new double[clients * perClient];

    // Process wide, so this covers the client loop too, not just the serving path.
    var gen0Before = GC.CollectionCount(0);
    var allocatedBefore = GC.GetTotalAllocatedBytes(precise: true);
    var started = Stopwatch.GetTimestamp();

    await Task.WhenAll(Enumerable.Range(0, clients).Select(client => Task.Run(async () =>
    {
        for (var i = 0; i < perClient; i++)
        {
            var sent = Stopwatch.GetTimestamp();
            if (!scheduler.TryEnqueue(payload, out var completion)) continue;
            await completion;
            latencies[client * perClient + i] =
                Stopwatch.GetElapsedTime(sent).TotalMilliseconds;
        }
    })));

    var seconds = Stopwatch.GetElapsedTime(started).TotalSeconds;
    var allocated = GC.GetTotalAllocatedBytes(precise: true) - allocatedBefore;
    var gen0 = GC.CollectionCount(0) - gen0Before;

    Array.Sort(latencies);
    return new Result(
        latencies.Length / seconds,
        Percentile(latencies, 0.50),
        Percentile(latencies, 0.99),
        Percentile(latencies, 0.999),
        runner.MeanBatchSize,
        (double)allocated / latencies.Length,
        gen0);
}

static double Percentile(double[] sorted, double q) =>
    sorted[(int)(q * (sorted.Length - 1))];

static string? ResolveModel(string relative)
{
    var directory = new DirectoryInfo(AppContext.BaseDirectory);
    while (directory is not null)
    {
        var candidate = Path.Combine(directory.FullName, relative);
        if (File.Exists(candidate)) return candidate;
        directory = directory.Parent;
    }
    return null;
}

internal readonly record struct Result(
    double Throughput, double P50, double P99, double P999, double MeanBatch,
    double BytesPerRequest, int Gen0);

internal sealed class BatchSizeRecordingRunner(IModelRunner inner) : IModelRunner
{
    private long _batches;
    private long _rows;

    public int InputWidth => inner.InputWidth;
    public int OutputWidth => inner.OutputWidth;
    public int MaxBatchSize => inner.MaxBatchSize;

    public double MeanBatchSize =>
        Interlocked.Read(ref _batches) == 0
            ? 0
            : (double)Interlocked.Read(ref _rows) / Interlocked.Read(ref _batches);

    public void Reset()
    {
        Interlocked.Exchange(ref _batches, 0);
        Interlocked.Exchange(ref _rows, 0);
    }

    public void Run(ReadOnlyMemory<float> batchedInput, int batchSize, Memory<float> output)
    {
        Interlocked.Increment(ref _batches);
        Interlocked.Add(ref _rows, batchSize);
        inner.Run(batchedInput, batchSize, output);
    }
}
