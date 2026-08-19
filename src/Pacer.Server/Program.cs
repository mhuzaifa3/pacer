using OpenTelemetry.Metrics;
using Pacer.Core;

var builder = WebApplication.CreateBuilder(args);

var configuredPath = builder.Configuration["Model:Path"] ?? "models/mlp.onnx";
var modelPath = ResolveModel(configuredPath);
if (modelPath is null)
{
    Console.Error.WriteLine($"model not found at {configuredPath}; run scripts/make_model.py");
    return 1;
}

// A relative path is searched upward from the content root, so `dotnet run
// --project` works regardless of the directory it was launched from.
static string? ResolveModel(string path)
{
    if (Path.IsPathRooted(path)) return File.Exists(path) ? path : null;
    var directory = new DirectoryInfo(AppContext.BaseDirectory);
    while (directory is not null)
    {
        var candidate = Path.Combine(directory.FullName, path);
        if (File.Exists(candidate)) return candidate;
        directory = directory.Parent;
    }
    return File.Exists(path) ? Path.GetFullPath(path) : null;
}

var options = new BatchSchedulerOptions
{
    MaxBatchSize = builder.Configuration.GetValue("Scheduler:MaxBatchSize", 32),
    MaxWait = TimeSpan.FromMilliseconds(
        builder.Configuration.GetValue("Scheduler:MaxWaitMs", 5.0)),
    QuietPeriod = TimeSpan.FromMicroseconds(
        builder.Configuration.GetValue("Scheduler:QuietPeriodMicroseconds", 250.0)),
    QueueCapacity = builder.Configuration.GetValue("Scheduler:QueueCapacity", 1024),
};

builder.Services.AddSingleton<IModelRunner>(_ => new OnnxModelRunner(modelPath));
builder.Services.AddSingleton<SchedulerMetrics>();
builder.Services.AddSingleton(options);
builder.Services.AddSingleton<BatchScheduler>();

builder.Services.AddOpenTelemetry().WithMetrics(metrics => metrics
    .AddMeter(SchedulerMetrics.MeterName)
    .AddPrometheusExporter());

var app = builder.Build();

var scheduler = app.Services.GetRequiredService<BatchScheduler>();
var runner = app.Services.GetRequiredService<IModelRunner>();

app.MapGet("/healthz", () => Results.Ok(new
{
    status = "ok",
    inputWidth = runner.InputWidth,
    outputWidth = runner.OutputWidth,
    maxBatchSize = options.MaxBatchSize,
    maxWaitMs = options.MaxWait.TotalMilliseconds,
    quietPeriodMicroseconds = options.QuietPeriod.TotalMicroseconds,
    queueCapacity = options.QueueCapacity,
}));

app.MapPost("/predict", async (PredictRequest request, CancellationToken token) =>
{
    if (request.Input is null || request.Input.Length != runner.InputWidth)
        return Results.BadRequest(new { error = $"expected {runner.InputWidth} features" });

    if (!scheduler.TryEnqueue(request.Input, out var completion))
        return Results.Json(new { error = "queue full" }, statusCode: 503);

    try
    {
        var output = await completion.WaitAsync(token);
        return Results.Ok(new PredictResponse(output));
    }
    catch (OperationCanceledException)
    {
        return Results.StatusCode(499);
    }
});

app.MapPrometheusScrapingEndpoint();

app.Lifetime.ApplicationStopping.Register(() => scheduler.DisposeAsync().AsTask().GetAwaiter().GetResult());

app.Run();
return 0;

internal sealed record PredictRequest(float[] Input);
internal sealed record PredictResponse(float[] Output);
