# pacer

An ONNX model server in C# that batches requests adaptively, sheds load rather
than queueing it without bound, and reports what it is doing through Prometheus.

The interesting problem in model serving is not running the model. It is
deciding how long to wait for other requests before running it.

## The batching tradeoff

Batching raises throughput and costs latency. The usual implementation holds a
partial batch for a fixed window, which is fine under load and terrible without
it: every request pays the full window waiting for company that never arrives.

Measured on the same model and machine, with a 5ms window:

| clients | fixed window | adaptive |
|---|---|---|
| 1 | 173/s, p50 5.77ms | 39,606/s, p50 0.02ms |
| 4 | 840/s, p50 4.73ms | 160,098/s, p50 0.02ms |
| 16 | 3,531/s, p50 4.56ms | 317,037/s, p50 0.05ms |
| 64 | 596,457/s, p50 0.07ms | 933,084/s, p50 0.06ms |
| 256 | 674,654/s, p50 0.14ms | 1,621,141/s, p50 0.14ms |

A single client is 229 times faster, and the tail at 64 clients drops from
7.65ms to 0.87ms at p99.9.

The fix is small. Instead of sleeping out the whole window, the scheduler waits
in short slices and dispatches as soon as arrivals go quiet. `MaxWait` stays as
the hard ceiling, and `QuietPeriod` (250us by default) is how long a partial
batch waits for the next arrival before giving up on it.

Mean batch size at 256 clients is 63.7 against the fixed window's 63.3, so none
of the batching benefit is given away to get the latency back. Reproduce with
`dotnet run --project bench/Pacer.Bench -c Release`.

## Load shedding

The admission queue is bounded. When it is full, `/predict` returns 503 rather
than accepting work it cannot serve in time, because a request that will miss
its deadline is better refused at admission than after the compute is spent.

The queue uses `BoundedChannelFullMode.Wait` deliberately. `DropWrite` reports
success to the caller while discarding the item, which would leave a client
awaiting a task that never completes.

## Correctness

Batched inference must produce the same answer as running each row alone. That
is the invariant the whole design rests on, and it is tested two ways: against a
deterministic stand-in model where any cross-row contamination shows up as a
wrong number, and against the real ONNX session.

For the shipped model the measured difference between batched and single-row
inference is exactly zero. The test keeps a 1e-5 tolerance anyway, because
batching changes the shape of the matrix multiply and identical results are
not guaranteed in general.

## Architecture

```
POST /predict -> admission queue (bounded) -> batch scheduler -> ONNX session
                        |                          |
                        v                          v
                   503 when full            Prometheus metrics
```

| Component | Responsibility |
|---|---|
| `BatchScheduler` | single dispatch loop, size and time bounded batching |
| `OnnxModelRunner` | ONNX Runtime session, dynamic batch axis |
| `SchedulerMetrics` | queue depth, batch size, queue time, inference time |
| `Pacer.Server` | minimal API, load shedding, `/metrics` |

## Running

```bash
python scripts/make_model.py          # optional, the model is committed
dotnet run --project src/Pacer.Server
```

```bash
curl -s localhost:5011/healthz
curl -s -X POST localhost:5011/predict \
  -H 'Content-Type: application/json' \
  -d "{\"input\": [$(python -c 'print(",".join(["0.1"]*64))')]}"
curl -s localhost:5011/metrics | grep pacer_
```

```bash
dotnet test                                          # 11 tests
dotnet run --project bench/Pacer.Bench -c Release     # load sweep
```

## Limitations

- Single model per process. Multi-model hosting is a routing problem, not a
  batching one, and belongs in front of this.
- Runs on CPU only. The batching logic is unchanged on GPU but the numbers
  here would not transfer.
- No request deadlines. The queue bounds how much work is accepted, but a
  request already admitted is not dropped when it becomes too late to matter.
- Benchmarks drive the scheduler in process, so they exclude HTTP and JSON
  overhead. That is deliberate, since the subject is the batching policy.

## License

MIT
