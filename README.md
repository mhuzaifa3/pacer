# pacer

An ONNX model server in C# with adaptive batching, deadline-aware load
shedding, and Prometheus metrics.

The hard problem in model serving is deciding how long to wait for other
requests before running the model.

## Adaptive batching

Batching raises throughput and costs latency. The usual implementation holds a
partial batch for a fixed window, which is fine under load and terrible without
it: every request pays the full window waiting for company that never arrives.

The scheduler waits in short slices and dispatches as soon as arrivals go quiet.
`MaxWait` stays the hard ceiling, and `QuietPeriod` (250us) is how long a partial
batch waits for the next arrival before giving up on it.

Apple M3, .NET 9.0.102, ONNX Runtime 1.29.0, 5ms window:

| clients | fixed window | adaptive |
|---|---|---|
| 1 | 161/s, p50 6.38ms | 52,055/s, p50 0.02ms |
| 4 | 784/s, p50 5.17ms | 170,124/s, p50 0.02ms |
| 16 | 3,201/s, p50 5.06ms | 339,103/s, p50 0.05ms |
| 64 | 739,628/s, p50 0.06ms | 1,133,747/s, p50 0.05ms |
| 256 | 1,412,743/s, p50 0.13ms | 1,965,726/s, p50 0.11ms |

Mean batch size at 256 clients holds at 62.4 against the fixed window's 64.0,
so the low-load win costs nothing under load. Throughput swings around 20%
between runs; the percentiles hold.

## Load shedding

The server refuses work in three places. `/predict` returns 503 once the
bounded admission queue fills.

Depth is a poor proxy for time: 500 queued rows are comfortable in front of a
fast model and hopeless in front of a slow one. So the scheduler measures what
one row costs to serve and rejects at admission once depth times that estimate
passes `MaxQueueWait`.

The last check runs at dispatch. A client that hung up gets no inference, and a
request older than `RequestDeadline` fails with 504. Neither answer would reach
anyone in time, and the batch slot goes to a row that can still use it.

`pacer_requests_rejected_total` carries a `reason` label of `queue_full` or
`queue_wait`, `pacer_requests_expired_total` and `pacer_requests_abandoned_total`
cover the dispatch drops, and `pacer_queue_wait_estimate_milliseconds` exports
the estimate admission reads.

## Allocation

The scheduler rents batch buffers from `ArrayPool` and binds ONNX Runtime input
and output tensors onto them, so a batch runs without copying through an
intermediate tensor either way. Bytes allocated per request:

| clients | 1 | 4 | 16 | 64 | 256 |
|---|---|---|---|---|---|
| before | 3,338 B | 1,435 B | 927 B | 812 B | 775 B |
| after | 1,962 B | 690 B | 334 B | 240 B | 218 B |

Gen0 collections over the 256-client run fall from 9 to 3. One `float[]` per
response remains, which the caller owns after the pooled buffer goes back.

## Correctness

Batched inference must produce the same answer as running each row alone. Four
tests cover it: a deterministic stand-in model where contamination surfaces as a
wrong number, the real ONNX session, a run that varies batch size between calls
to catch a stale shape, and one that cycles sizes through the buffer pool to
catch a dirty rented buffer. For the shipped model the difference is
zero. The tests keep a 1e-5 tolerance because batching changes the shape of the
matrix multiply and nothing guarantees identical results in general.

## Architecture

| Component | Responsibility |
|---|---|
| `BatchScheduler` | single dispatch loop, size and time bounded batching |
| `ServiceTimeEstimator` | per-row service cost, which turns depth into a wait |
| `OnnxModelRunner` | ONNX Runtime session, dynamic batch axis, bound tensors |
| `SchedulerMetrics` | queue depth and wait, batch size, queue and inference time |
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
dotnet test                                          # 22 tests
dotnet run --project bench/Pacer.Bench -c Release     # load sweep
```

## Limitations

- Single model per process. Multi-model hosting is a routing problem and
  belongs in front of this.
- CPU only. The batching logic is unchanged on GPU but the numbers would not
  transfer.
- `RequestDeadline` is one server-side ceiling for everyone. A caller cannot
  send its own deadline, the way gRPC allows.
- One dispatch loop drives one session, so nothing overlaps batch assembly with
  inference the way instance groups would.
- Benchmarks drive the scheduler in process, so they exclude HTTP and JSON
  overhead. That is by design, since the subject is the batching policy.

## License

MIT
