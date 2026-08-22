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

// Searched upward from the content root so dotnet run works from any directory.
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
    MaxQueueWait = TimeSpan.FromMilliseconds(
        builder.Configuration.GetValue("Scheduler:MaxQueueWaitMs", 50.0)),
    RequestDeadline = TimeSpan.FromMilliseconds(
        builder.Configuration.GetValue("Scheduler:RequestDeadlineMs", 250.0)),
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
    maxQueueWaitMs = options.MaxQueueWait.TotalMilliseconds,
    requestDeadlineMs = options.RequestDeadline.TotalMilliseconds,
}));

app.MapPost("/predict", async (PredictRequest request, CancellationToken token) =>
{
    if (request.Input is null || request.Input.Length != runner.InputWidth)
        return Results.BadRequest(new { error = $"expected {runner.InputWidth} features" });

    if (!scheduler.TryEnqueue(request.Input, token, out var completion))
        return Results.Json(new { error = Shed(completion) }, statusCode: 503);

    try
    {
        var output = await completion.WaitAsync(token);
        return Results.Ok(new PredictResponse(output));
    }
    catch (DeadlineExceededException late)
    {
        return Results.Json(new { error = late.Message }, statusCode: 504);
    }
    catch (OperationCanceledException)
    {
        return Results.StatusCode(499);
    }
});

static string Shed(Task<float[]> completion) =>
    completion.Exception?.InnerException?.Message ?? "overloaded";

app.MapPrometheusScrapingEndpoint();

app.Lifetime.ApplicationStopping.Register(() => scheduler.DisposeAsync().AsTask().GetAwaiter().GetResult());

app.Run();
return 0;

internal sealed record PredictRequest(float[] Input);
internal sealed record PredictResponse(float[] Output);
