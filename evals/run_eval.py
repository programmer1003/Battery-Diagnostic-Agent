"""Single-command benchmark: build an agent, run the golden set, score with Ragas.

    python evals/run_eval.py                    # full run (needs API key in .env)
    python evals/run_eval.py --skip-ragas       # latency/token numbers only
    python evals/run_eval.py --rescore --label X  # re-score saved answers in results/X.json

Writes evals/results/<label>.json (raw per-question data) and <label>.md (summary).
Run `python evals/make_fixtures.py` first to create the CSV and PDF.
"""

import argparse
import json
import os
import re
import statistics
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).parents[1]
FIXTURES = ROOT / "evals" / "fixtures"
load_dotenv(ROOT / ".env")


def load_dataset(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def api_headers() -> dict:
    return {"X-API-Key": os.getenv("API_CLIENT_KEY", "")}


def post_ok(url: str, **kwargs) -> dict:
    response = requests.post(url, headers=api_headers(), **kwargs)
    response.raise_for_status()
    payload = response.json()
    if payload.get("status") != "success":
        raise RuntimeError(f"{url} failed: {payload.get('message')}")
    return payload


def build_session(base: str, csv_path: Path, pdf_path: Path) -> tuple[str, float]:
    with csv_path.open("rb") as f:
        session_id = post_ok(f"{base}/upload_csv", files={"file": f}, timeout=120)["session_id"]
    started = time.perf_counter()
    with pdf_path.open("rb") as f:
        post_ok(f"{base}/build_agent", files={"file": f}, data={"session_id": session_id}, timeout=600)
    return session_id, time.perf_counter() - started


def run_questions(base: str, session_id: str, dataset: list[dict]) -> list[dict]:
    rows = []
    for item in dataset:
        print(f"[run] {item['id']}", flush=True)
        started = time.perf_counter()
        row = {**item, "status": "error", "answer": None, "contexts": [], "probe_contexts": [], "metrics": {}, "error": None}
        try:
            payload = post_ok(
                f"{base}/diagnose",
                json={"query": item["question"], "session_id": session_id, "conversation_id": str(uuid.uuid4()),
                      "include_probe": True},
                timeout=600,
            )
            row.update(status="success", answer=payload.get("diagnosis"),
                       contexts=payload.get("contexts", []), probe_contexts=payload.get("probe_contexts", []),
                       metrics=payload.get("metrics", {}), plan=payload.get("plan", {}),
                       safety=payload.get("safety", {}), review=payload.get("review", {}))
        except Exception as exc:
            row["error"] = str(exc)
            print(f"[run]   failed: {exc}", flush=True)
        row["client_seconds"] = round(time.perf_counter() - started, 3)
        rows.append(row)
    return rows


JUDGES = {
    # name: (key env, base url env, model env, default base url, default model)
    "qwen": ("DASHSCOPE_API_KEY", "JUDGE_BASE_URL", "JUDGE_MODEL",
             "https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-plus"),
    "deepseek": ("DEEPSEEK_API_KEY", "LLM_BASE_URL", "LLM_MODEL", "https://api.deepseek.com", "deepseek-chat"),
}


def judge_config(name: str) -> dict:
    """Resolve the judge model. A missing key is a hard error, never a silent switch to another vendor."""
    key_env, base_env, model_env, default_base, default_model = JUDGES[name]
    key = os.getenv(key_env)
    if not key:
        raise SystemExit(f"judge '{name}' needs {key_env} in .env (or use --skip-ragas)")
    return {"name": name, "api_key": key, "base_url": os.getenv(base_env, default_base),
            "model": os.getenv(model_env, default_model)}


def judge_label(judge: dict | None) -> str | None:
    return None if judge is None else f"{judge['name']}:{judge['model']}"


def measure_stream(base: str, session_id: str, dataset: list[dict], limit: int) -> list[dict]:
    """Time the SSE endpoint: first status event, first answer token, and the end of the stream."""
    rows = []
    for item in [i for i in dataset if i.get("category") not in NO_CONTEXT][:limit]:
        started = time.perf_counter()
        row = {"id": item["id"], "first_event": None, "first_token": None, "total": None, "error": None}
        try:
            with requests.post(f"{base}/diagnose_stream", headers=api_headers(), stream=True, timeout=600,
                               json={"query": item["question"], "session_id": session_id,
                                     "conversation_id": str(uuid.uuid4())}) as response:
                response.raise_for_status()
                for line in response.iter_lines(decode_unicode=True):
                    if not line or not line.startswith("data: "):
                        continue
                    kind = json.loads(line[6:]).get("type")
                    elapsed = round(time.perf_counter() - started, 3)
                    if row["first_event"] is None:
                        row["first_event"] = elapsed
                    if kind == "token" and row["first_token"] is None:
                        row["first_token"] = elapsed
                    if kind == "error":
                        row["error"] = line[6:][:200]
                    if kind in ("done", "error"):
                        break
            row["total"] = round(time.perf_counter() - started, 3)
        except Exception as exc:
            row["error"] = str(exc)[:200]
        print(f"[sse] {row}", flush=True)
        rows.append(row)
    return rows


def score_with_ragas(rows: list[dict], judge_cfg: dict, checkpoint: Path | None = None) -> None:
    """Attach context_recall and faithfulness to each answerable row, in place.

    Samples are scored one at a time with a per-sample timeout, so one stalled
    judge call costs one sample instead of the whole run. Rows that already have
    both scores are skipped, which makes --rescore resumable.
    """
    import asyncio

    from langchain_openai import ChatOpenAI
    from ragas.dataset_schema import SingleTurnSample
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import ContextRecall, Faithfulness

    judge = LangchainLLMWrapper(ChatOpenAI(
        api_key=judge_cfg["api_key"],
        base_url=judge_cfg["base_url"],
        model=judge_cfg["model"],
        temperature=0,
        timeout=120,
        max_retries=3,
    ))
    metrics = {"context_recall": ContextRecall(llm=judge), "faithfulness": Faithfulness(llm=judge)}
    timeout = float(os.getenv("RAGAS_SAMPLE_TIMEOUT", "240"))

    # Unanswerable questions have no supporting context; they are scored by refusal_rate instead.
    todo = [r for r in rows if r["status"] == "success" and r["answer"] and r.get("category") not in NO_CONTEXT]

    async def score_all() -> None:
        for index, row in enumerate(todo, 1):
            # Empty contexts are kept as-is so a retrieval miss scores 0 instead of being hidden.
            sample = SingleTurnSample(user_input=row["question"], response=row["answer"],
                                      retrieved_contexts=row["contexts"], reference=row["ground_truth"])
            for name, metric in metrics.items():
                if isinstance(row.get(name), (int, float)):
                    continue
                try:
                    value = await asyncio.wait_for(metric.single_turn_ascore(sample), timeout)
                    row[name] = None if value != value else round(float(value), 4)
                except Exception as exc:
                    row[name] = None
                    row.setdefault("ragas_errors", {})[name] = f"{type(exc).__name__}: {exc}"[:200]
            print(f"[ragas] {index}/{len(todo)} {row['id']} recall={row.get('context_recall')} "
                  f"faith={row.get('faithfulness')}", flush=True)
            if checkpoint is not None:
                checkpoint.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")

    asyncio.run(score_all())

# Fault codes such as P3001, P3A11, U0100. Used for a retrieval check that needs no LLM judge.
FAULT_CODE = re.compile(r"\b[PU][0-9][0-9A-F]{3}\b")
# Categories with no supporting manual context: no Ragas, no retrieval metrics.
NO_CONTEXT = ("unanswerable", "chitchat")
PLAN_FLAGS = ("need_data", "need_retrieval", "need_safety")
# Yuan per million tokens; cache hits are not separated, so this is the cache-miss upper bound.
PRICE_INPUT = float(os.getenv("PRICE_INPUT_PER_M", "2"))
PRICE_OUTPUT = float(os.getenv("PRICE_OUTPUT_PER_M", "3"))
REFUSAL = re.compile("未覆盖|未收录|未检索到|未找到|无法依据|不能凭空|零条|没有.{0,8}(记录|相关|信息|内容|定义|条目)|不在.{0,4}(手册|知识库)")


def entries_seen(row: dict) -> tuple[list[str], list[str]]:
    """(retrieved entries, required safety entries) the Diagnosis Agent was given this turn."""
    retrieved, required = [], []
    for step in row.get("metrics", {}).get("agent_trace", []) or []:
        if step.get("agent") == "retrieval":
            retrieved += [e for e in step.get("entries", []) if e not in retrieved]
        elif step.get("agent") == "safety":
            required += [e for e in step.get("required", []) if e not in required]
    return retrieved, required


def annotate(rows: list[dict]) -> None:
    """Add deterministic checks to each row, in place."""
    for r in rows:
        if r["status"] != "success":
            continue
        answer = r["answer"] or ""
        if r.get("expected_route"):
            r["route_ok"] = r["metrics"].get("route", "full") == r["expected_route"]
        if r.get("expected_plan"):
            got = r.get("plan") or {}
            r["routing"] = {flag: bool(got.get(flag)) == bool(r["expected_plan"][flag]) for flag in PLAN_FLAGS}
        if r.get("required_safety"):
            r["safety_hit"] = all(e in answer for e in r["required_safety"])
        if r.get("category") == "unanswerable":
            r["refused"] = bool(REFUSAL.search(answer))
            continue
        if r.get("category") == "chitchat":
            continue
        r["false_refusal"] = bool(REFUSAL.search(answer))
        gold = set(r.get("gold_entries") or [])
        retrieved, required = entries_seen(r)
        if gold:
            # Precision is the retriever's: safety entries are added by rule, not retrieved.
            r["entry_precision"] = round(len(gold & set(retrieved)) / len(retrieved), 4) if retrieved else 0.0
            r["entry_recall"] = round(len(gold & (set(retrieved) | set(required))) / len(gold), 4)
            r["all_gold_seen"] = gold <= (set(retrieved) | set(required))
            # Cited in the answer: the gold entry id appears in a source tag or in the text.
            r["gold_answered"] = round(sum(g in answer for g in gold) / len(gold), 4)
        codes = set(FAULT_CODE.findall(r["ground_truth"]))
        if codes:
            # code_hit: the agent saw the right entry. probe_code_hit: one raw-question retrieval did.
            r["code_hit"] = all(code in "\n".join(r["contexts"]) for code in codes)
            r["probe_code_hit"] = all(code in "\n".join(r.get("probe_contexts", [])) for code in codes)


def mean(values: list) -> float | None:
    values = [v for v in values if isinstance(v, (int, float))]
    return round(statistics.mean(values), 4) if values else None


def percentile(values: list, q: float) -> float | None:
    """Nearest-rank percentile; None when there are no values."""
    values = sorted(v for v in values if isinstance(v, (int, float)))
    if not values:
        return None
    rank = max(1, -(-len(values) * q // 100))
    return round(values[int(rank) - 1], 3)


def rate(flags: list) -> float | None:
    flags = [bool(f) for f in flags if f is not None]
    return round(sum(flags) / len(flags), 4) if flags else None


def summarize(rows: list[dict], build_seconds: float, stream_rows: list[dict] | None = None) -> dict:
    ok = [r for r in rows if r["status"] == "success"]
    # Unanswerable questions have no supporting context, so they are scored by refusal instead.
    answerable = [r for r in ok if r.get("category") not in NO_CONTEXT]
    unanswerable = [r for r in ok if r.get("category") == "unanswerable"]
    coded = [r for r in answerable if "code_hit" in r]
    graph = [r["metrics"].get("graph_seconds") for r in ok]
    client = [r["client_seconds"] for r in ok]
    routed = [r for r in ok if "routing" in r]
    costs = [(r["metrics"].get("input_tokens", 0) * PRICE_INPUT + r["metrics"].get("output_tokens", 0) * PRICE_OUTPUT) / 1e6
             for r in ok if r["metrics"].get("total_tokens")]
    phase3 = {
        "entry_precision": mean([r.get("entry_precision") for r in answerable]),
        "entry_recall": mean([r.get("entry_recall") for r in answerable]),
        "false_refusal_rate": rate([r.get("false_refusal") for r in answerable]),
        "routing_exact_match": rate([all(r["routing"].values()) for r in routed]),
        **{f"routing_{flag}_acc": rate([r["routing"][flag] for r in routed]) for flag in PLAN_FLAGS},
        "safety_recall": rate([r.get("safety_hit") for r in ok if "safety_hit" in r]),
        "error_rate": round(1 - len(ok) / len(rows), 4) if rows else None,
        "p95_graph_seconds": percentile(graph, 95),
        "p99_graph_seconds": percentile(graph, 99),
        "p50_client_seconds": percentile(client, 50),
        "p95_client_seconds": percentile(client, 95),
        "p99_client_seconds": percentile(client, 99),
        "avg_cost_cny": round(statistics.mean(costs), 5) if costs else None,
    }
    if stream_rows:
        good = [s for s in stream_rows if not s["error"]]
        phase3.update({
            "sse_samples": len(stream_rows),
            "p50_first_event_seconds": percentile([s["first_event"] for s in good], 50),
            "p95_first_event_seconds": percentile([s["first_event"] for s in good], 95),
            "p50_first_token_seconds": percentile([s["first_token"] for s in good], 50),
        })
    return {
        "samples": len(rows),
        "succeeded": len(ok),
        "context_recall": mean([r.get("context_recall") for r in answerable]),
        "faithfulness": mean([r.get("faithfulness") for r in answerable]),
        "code_hit_rate": round(sum(r["code_hit"] for r in coded) / len(coded), 4) if coded else None,
        "probe_code_hit_rate": round(sum(r["probe_code_hit"] for r in coded) / len(coded), 4) if coded else None,
        "avg_search_calls": mean([len(r["contexts"]) for r in answerable]),
        "refusal_rate": round(sum(r["refused"] for r in unanswerable) / len(unanswerable), 4) if unanswerable else None,
        "avg_graph_seconds": mean(graph),
        "p50_graph_seconds": round(statistics.median([g for g in graph if g is not None]), 3) if any(graph) else None,
        "avg_client_seconds": mean([r["client_seconds"] for r in ok]),
        "avg_total_tokens": mean([r["metrics"].get("total_tokens") for r in ok]),
        "avg_input_tokens": mean([r["metrics"].get("input_tokens") for r in ok]),
        "avg_output_tokens": mean([r["metrics"].get("output_tokens") for r in ok]),
        "avg_review_attempts": mean([r["metrics"].get("review_attempts") for r in ok]),
        "evidence_request_rate": rate([bool(r["metrics"].get("evidence_requests")) for r in ok]),
        "all_gold_seen_rate": rate([r.get("all_gold_seen") for r in answerable]),
        "route_accuracy": rate([r.get("route_ok") for r in ok if "route_ok" in r]),
        "clarify_recall": rate([r["metrics"].get("route") == "clarify" for r in ok if r.get("expected_route") == "clarify"]),
        "false_clarify_rate": rate([r["metrics"].get("route") == "clarify" for r in ok
                                    if r.get("expected_route") and r.get("expected_route") != "clarify"]),
        "gold_answered": mean([r.get("gold_answered") for r in answerable]),
        "build_agent_seconds": round(build_seconds, 3),
        # Older result files have no labels; their phase-3 fields are simply None.
        **phase3,
    }


def to_markdown(label: str, summary: dict, rows: list[dict], meta: dict) -> str:
    lines = [
        f"# Evaluation: {label}",
        "",
        f"- time: {meta['time']}",
        f"- model: {meta['model']}",
        f"- judge: {meta.get('judge') or 'deepseek:deepseek-chat (legacy, same family as generator)'}",
        f"- dataset: {meta['dataset']} ({summary['samples']} samples, {summary['succeeded']} succeeded)",
        f"- embedding: {meta['embedding_model']} / chunking: {meta['chunk_strategy']}",
        f"- cost basis: {PRICE_INPUT} / {PRICE_OUTPUT} CNY per 1M input / output tokens (cache-miss price, upper bound)",
        "",
        "| metric | value |",
        "|---|---|",
    ]
    lines += [f"| {k} | {v} |" for k, v in summary.items() if k not in ("samples", "succeeded") and v is not None]
    categories = sorted({r.get("category", "original") for r in rows})
    lines += ["", "| category | n | recall | faithfulness | code hit |", "|---|---|---|---|---|"]
    for cat in categories:
        group = [r for r in rows if r.get("category", "original") == cat and r["status"] == "success"]
        coded = [r for r in group if "code_hit" in r]
        hit = round(sum(r["code_hit"] for r in coded) / len(coded), 3) if coded else None
        lines.append(f"| {cat} | {len(group)} | {mean([r.get('context_recall') for r in group])} "
                     f"| {mean([r.get('faithfulness') for r in group])} | {hit} |")
    lines += ["", "| id | category | recall | faithfulness | code hit | graph s | tokens | reviews | nodes |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        m = r["metrics"]
        lines.append(
            f"| {r['id']} | {r.get('category', 'original')} | {r.get('context_recall')} | {r.get('faithfulness')} "
            f"| {r.get('code_hit', r.get('refused'))} | {m.get('graph_seconds')} "
            f"| {m.get('total_tokens')} | {m.get('review_attempts')} | {' > '.join(m.get('node_path', []))} |"
        )
    failed = [r for r in rows if r["status"] != "success"]
    if failed:
        lines += ["", "Failures:"] + [f"- {r['id']}: {r['error']}" for r in failed]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default=os.getenv("API_BASE_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--csv", type=Path, default=FIXTURES / "fault_battery.csv")
    parser.add_argument("--pdf", type=Path, default=FIXTURES / "battery_manual.pdf")
    parser.add_argument("--dataset", type=Path, default=ROOT / "evals" / "golden_dataset.jsonl")
    parser.add_argument("--label", default="baseline_single_agent")
    parser.add_argument("--skip-ragas", action="store_true")
    parser.add_argument("--stream-samples", type=int, default=0,
                        help="after the run, time this many questions through /diagnose_stream")
    parser.add_argument("--rescore", action="store_true", help="re-score results/<label>.json without calling the API")
    parser.add_argument("--rescore-from", metavar="SRC_LABEL",
                        help="with --rescore: copy answers from results/SRC_LABEL.json, drop old scores, score as --label")
    parser.add_argument("--judge", choices=sorted(JUDGES), default="qwen",
                        help="Ragas judge model; defaults to Qwen so the judge differs from the DeepSeek generator")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    out_dir = ROOT / "evals" / "results"
    judge = None if args.skip_ragas else judge_config(args.judge)

    if args.rescore and args.rescore_from:
        src = out_dir / f"{args.rescore_from}.json"
        if not src.exists():
            raise SystemExit(f"nothing to copy: {src}")
        dst, dst_ckpt = out_dir / f"{args.label}.json", out_dir / f"{args.label}.scoring.json"
        if dst.exists() or dst_ckpt.exists():
            raise SystemExit(f"{dst.name} already exists; pick a new --label or run --rescore without --rescore-from")
        saved = json.loads(src.read_text(encoding="utf-8"))
        for row in saved["rows"]:
            for name in ("context_recall", "faithfulness", "ragas_errors"):
                row.pop(name, None)
        saved["meta"]["rescored_from"] = args.rescore_from
        # Recorded now so a resumed --rescore knows these scores are this judge's.
        saved["meta"]["judge"] = judge_label(judge)
        dst.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.rescore:
        result_file, checkpoint = out_dir / f"{args.label}.json", out_dir / f"{args.label}.scoring.json"
        if result_file.exists():
            saved = json.loads(result_file.read_text(encoding="utf-8"))
            rows, meta = saved["rows"], saved["meta"]
            if checkpoint.exists():
                rows = json.loads(checkpoint.read_text(encoding="utf-8"))
        elif checkpoint.exists():
            # The run died during scoring, before results/<label>.json was written.
            # The checkpoint has the answers and every score finished so far.
            rows = json.loads(checkpoint.read_text(encoding="utf-8"))
            meta = recover_meta(args.label, args.dataset.name)
            saved = {"summary": {"build_agent_seconds": meta.pop("build_agent_seconds", 0.0)}}
        else:
            raise SystemExit(f"nothing to rescore for {args.label}")
        annotate(rows)
        if judge is None:
            raise SystemExit("--rescore needs a judge; drop --skip-ragas")
        scored = any(isinstance(r.get(m), (int, float)) for r in rows for m in ("context_recall", "faithfulness"))
        # Runs from before the judge switch have no "judge" field; their scores came from DeepSeek.
        saved_judge = meta.get("judge") or ("deepseek:deepseek-chat" if scored else None)
        if scored and saved_judge != judge_label(judge):
            raise SystemExit(f"saved scores came from {saved_judge}; use --rescore-from to score with another judge")
        meta["judge"] = judge_label(judge)
        print(f"[ragas] re-scoring saved answers with {meta['judge']} ...", flush=True)
        score_with_ragas(rows, judge, checkpoint=out_dir / f"{args.label}.scoring.json")
        stream_rows = saved.get("stream_rows")
        summary = summarize(rows, saved["summary"]["build_agent_seconds"], stream_rows)
        write_results(out_dir, args.label, meta, summary, rows, stream_rows)
        return

    health = requests.get(f"{base}/health", timeout=30)
    print(f"[health] {health.status_code} {health.text}", flush=True)

    session_id, build_seconds = build_session(base, args.csv, args.pdf)
    print(f"[build] session={session_id} build_agent={build_seconds:.1f}s", flush=True)
    dataset = load_dataset(args.dataset)
    rows = run_questions(base, session_id, dataset)
    stream_rows = measure_stream(base, session_id, dataset, args.stream_samples) if args.stream_samples else None
    annotate(rows)
    if not args.skip_ragas:
        print("[ragas] scoring ...", flush=True)
        score_with_ragas(rows, judge, checkpoint=ROOT / "evals" / "results" / f"{args.label}.scoring.json")

    summary = summarize(rows, build_seconds, stream_rows)
    meta = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": os.getenv("LLM_MODEL", "deepseek-chat"),
        "dataset": args.dataset.name,
        "judge": judge_label(judge),
        "health": health.json() if health.headers.get("content-type", "").startswith("application/json") else None,
    }
    health_body = meta["health"] or {}
    # New API reports settings under "config"; older runs had them in "checks".
    checks = {**health_body.get("checks", {}), **health_body.get("config", {})}
    meta["embedding_model"] = checks.get("embedding_model", "unknown")
    meta["chunk_strategy"] = checks.get("chunk_strategy", "unknown")
    meta["graph"] = checks.get("graph", "single_agent")
    write_results(out_dir, args.label, meta, summary, rows, stream_rows)


def recover_meta(label: str, dataset_name: str) -> dict:
    """Best-effort meta for a run whose process died before writing results.

    Health and build time are read from the original run log when EVAL_LOG
    points to it; otherwise they are left unknown.
    """
    meta = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": os.getenv("LLM_MODEL", "deepseek-chat"), "dataset": dataset_name,
            "health": None, "recovered_from_checkpoint": True}
    log = os.getenv("EVAL_LOG")
    if log and Path(log).exists():
        for line in Path(log).read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("[health] "):
                try:
                    meta["health"] = json.loads(line.split(" ", 2)[2])
                except (IndexError, json.JSONDecodeError):
                    pass
            match = re.search(r"build_agent=([0-9.]+)s", line)
            if match:
                meta["build_agent_seconds"] = float(match.group(1))
    health_body = meta["health"] or {}
    checks = {**health_body.get("checks", {}), **health_body.get("config", {})}
    meta["embedding_model"] = checks.get("embedding_model", "unknown")
    meta["chunk_strategy"] = checks.get("chunk_strategy", "unknown")
    meta["graph"] = checks.get("graph", "single_agent")
    return meta


def write_results(out_dir: Path, label: str, meta: dict, summary: dict, rows: list[dict],
                  stream_rows: list[dict] | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"meta": meta, "summary": summary, "rows": rows}
    if stream_rows:
        payload["stream_rows"] = stream_rows
    (out_dir / f"{label}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    report = to_markdown(label, summary, rows, meta)
    (out_dir / f"{label}.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()