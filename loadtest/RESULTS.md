# Load test (2026-12-12)

Harness: `loadtest/run_load.py` (async httpx, closed loop) against two servers on the same machine
(16 logical CPUs, no GPU; PostgreSQL, Redis and the API all local).

- **stub**: `loadtest/stub_llm_server.py` on :8001. The real API and stack (auth, Redis rate limit and
  conversation lock, PostgreSQL memory, PostgresSaver, bge-m3 + Chroma + BM25, BGE reranker, TF-GDC loaded)
  with the LLM replaced by a fixed 0.5 s stub (3 calls per turn). Shows what the service itself sustains.
- **real**: `api_main.py` on :8000 with DeepSeek. Dominated by the provider's latency; reported separately.

Each run builds a fresh session and sends one warm-up request that is not counted.
Questions cycle through `evals/golden_dataset.jsonl`; every request uses its own conversation except the lock test.

## Throughput (stub LLM, 0.5 s per call)

| concurrency | requests | errors | throughput (req/s) | p50 s | p95 s | p99 s |
|---|---|---|---|---|---|---|
| 1 | 20 | 0 | 0.249 | 3.88 | 4.78 | 4.92 |
| 4 | 40 | 0 | 0.477 | 7.64 | 10.84 | 11.70 |
| 8 | 48 | 0 | 0.497 | 14.60 | 20.17 | 21.88 |

Throughput stops growing at about 0.5 req/s from concurrency 4; extra requests only queue.
Per-agent timing at concurrency 1: planner 0.50 s, diagnosis 0.50 s, reviewer 0.50 s (the stub),
retrieval 2.1 to 3.2 s. Retrieval (bge-m3 query embedding plus cross-encoder rerank of the candidates,
both on CPU in the API process) is the service's own bottleneck. Ways to raise it, not done here:
GPU or a separate embedding/rerank service, fewer rerank candidates, more API worker processes.

## Guards under concurrency

| scenario | setup | result |
|---|---|---|
| conversation lock | 6 concurrent turns on one conversation, lock wait 5 s | 2 x 200, 4 x 409, no 5xx, no mixed checkpoint state |
| rate limit | `RATE_LIMIT_PER_MINUTE=30`, 3 setup requests + 40 at once | 27 x 200, 13 x 429 with `Retry-After: 18`; 3 + 27 = 30 allowed, exact |

## Real LLM (DeepSeek), small run

| concurrency | requests | errors | throughput (req/s) | p50 s | p95 s |
|---|---|---|---|---|---|
| 5 | 10 | 0 | 0.288 | 15.09 | 18.85 |

Single-request latency with DeepSeek is about 6.6 s (p50, dev set). At concurrency 5 the p50 is 15 s:
local retrieval queueing plus provider latency. Ten requests is a smoke test, not a capacity number.

Result files: `loadtest/results/*.json`.