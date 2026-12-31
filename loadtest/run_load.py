"""Async load generator for the diagnosis API.

    python loadtest/run_load.py --base-url http://127.0.0.1:8001 --scenario throughput --concurrency 8 --requests 200
    python loadtest/run_load.py --scenario lock        # concurrent turns on one conversation -> 409
    python loadtest/run_load.py --scenario ratelimit   # burst past RATE_LIMIT_PER_MINUTE -> 429
    python loadtest/run_load.py --base-url http://127.0.0.1:8000 --scenario throughput --concurrency 5 --requests 10 --label real_llm

Results go to loadtest/results/<label>.json and are printed as one markdown table.
"""

import argparse
import asyncio
import json
import os
import statistics
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).parents[1]
load_dotenv(ROOT / ".env")
FIXTURES = ROOT / "evals" / "fixtures"
QUESTIONS = [json.loads(line)["question"] for line in
             (ROOT / "evals" / "golden_dataset.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


def headers() -> dict:
    return {"X-API-Key": os.getenv("API_CLIENT_KEY", "")}


def pct(values: list[float], q: float) -> float | None:
    values = sorted(values)
    if not values:
        return None
    rank = max(1, -(-len(values) * q // 100))
    return round(values[int(rank) - 1], 3)


async def make_session(client: httpx.AsyncClient, base: str) -> str:
    with (FIXTURES / "fault_battery.csv").open("rb") as f:
        r = await client.post(f"{base}/upload_csv", files={"file": f}, headers=headers())
    r.raise_for_status()
    session_id = r.json()["session_id"]
    with (FIXTURES / "battery_manual.pdf").open("rb") as f:
        r = await client.post(f"{base}/build_agent", files={"file": f}, data={"session_id": session_id},
                              headers=headers(), timeout=600)
    r.raise_for_status()
    return session_id


async def one(client: httpx.AsyncClient, base: str, session_id: str, query: str, conversation: str) -> dict:
    started = time.perf_counter()
    try:
        r = await client.post(f"{base}/diagnose", headers=headers(), timeout=600,
                              json={"query": query, "session_id": session_id, "conversation_id": conversation})
        status = r.status_code
        retry_after = r.headers.get("retry-after")
    except httpx.HTTPError as exc:
        status, retry_after = type(exc).__name__, None
    return {"status": status, "seconds": time.perf_counter() - started, "retry_after": retry_after}


async def run_pool(client, base, session_id, total, concurrency, same_conversation=False) -> tuple[list[dict], float]:
    queue = asyncio.Queue()
    for i in range(total):
        queue.put_nowait(i)
    shared = str(uuid.uuid4())
    results = []

    async def worker():
        while True:
            try:
                i = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            conversation = shared if same_conversation else str(uuid.uuid4())
            results.append(await one(client, base, session_id, QUESTIONS[i % len(QUESTIONS)], conversation))

    started = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    return results, time.perf_counter() - started


def summarize(results: list[dict], wall: float) -> dict:
    ok = [r["seconds"] for r in results if r["status"] == 200]
    return {
        "requests": len(results),
        "status_counts": dict(Counter(str(r["status"]) for r in results)),
        "error_rate": round(1 - len(ok) / len(results), 4) if results else None,
        "throughput_rps": round(len(ok) / wall, 3) if wall else None,
        "wall_seconds": round(wall, 2),
        "p50_seconds": pct(ok, 50), "p95_seconds": pct(ok, 95), "p99_seconds": pct(ok, 99),
        "mean_seconds": round(statistics.mean(ok), 3) if ok else None,
        "retry_after": sorted({r["retry_after"] for r in results if r["retry_after"]}),
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8001")
    parser.add_argument("--scenario", choices=["throughput", "lock", "ratelimit"], default="throughput")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--label")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    label = args.label or f"{args.scenario}_c{args.concurrency}"

    burst = args.scenario in ("lock", "ratelimit")
    # Burst scenarios need one connection per request, or the pool itself queues them.
    limits = httpx.Limits(max_connections=(args.requests if burst else max(args.concurrency, 10)) + 10)
    async with httpx.AsyncClient(timeout=600, limits=limits) as client:
        health = (await client.get(f"{base}/health")).json()
        session_id = await make_session(client, base)
        # One warm-up request so model loading and Chroma reuse are not in the numbers.
        await one(client, base, session_id, QUESTIONS[0], str(uuid.uuid4()))
        if args.scenario == "lock":
            results, wall = await run_pool(client, base, session_id, args.requests, args.requests, same_conversation=True)
        elif args.scenario == "ratelimit":
            # All at once: a closed loop at service speed may never exceed the per-minute budget.
            results, wall = await run_pool(client, base, session_id, args.requests, args.requests)
        else:
            results, wall = await run_pool(client, base, session_id, args.requests, args.concurrency)
    summary = summarize(results, wall)
    meta = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "base_url": base,
            "scenario": args.scenario, "concurrency": args.requests if args.scenario in ("lock", "ratelimit") else args.concurrency,
            "rate_limit_per_minute": health.get("config", {}).get("rate_limit_per_minute"),
            "stub_llm_seconds": os.getenv("STUB_LLM_SECONDS") if "8001" in base else None}
    out = ROOT / "loadtest" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{label}.json").write_text(json.dumps({"meta": meta, "summary": summary, "results": results},
                                                  ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"label": label, **meta, **summary}, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())