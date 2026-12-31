"""Retrieval-only evaluation: no agent, no answer generation.

Builds the retriever from the fixture PDF and scores each golden question
against its gold_entries labels.

    python evals/retrieval_eval.py                     # all ablation configs
    python evals/retrieval_eval.py --configs R0,R4     # a subset
    python evals/retrieval_eval.py --refresh-rewrites  # re-run the LLM rewrites

Metrics, answerable questions (gold_entries not empty, data_analysis excluded):
  hit@k     at least one gold entry in the returned top_k
  recall@k  share of gold entries in the returned top_k
  mrr       1 / rank of the first gold entry (0 when absent)
  false_refusal  the retriever returned "no evidence"
Unanswerable and out-of-scope questions (gold_entries empty,
evals/retrieval_negatives.jsonl is used here only):
  refusal   the retriever returned "no evidence"

Query rewrites come from the same prompt as the agent and are cached in
evals/rewrites_cache.json so every run sees identical rewrites.
"""

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from chunking import split_manual_text
from retrieval import REWRITE_PROMPT, HybridRetriever, build_documents, build_vectorstore, tokenize_whitespace, tokenize_zh

DATASET = ROOT / "evals" / "golden_dataset.jsonl"
PDF = ROOT / "evals" / "fixtures" / "battery_manual.pdf"
NEGATIVES = ROOT / "evals" / "retrieval_negatives.jsonl"
REWRITES = ROOT / "evals" / "rewrites_cache.json"
RESULTS = ROOT / "evals" / "results"

# R0 reproduces the pipeline before this round (whitespace BM25, recall and rerank on
# the rewrite only). Each later config switches on one change.
CONFIGS = {
    "R0": dict(desc="old: whitespace BM25, rewrite-only recall+rerank", tokenizer="ws", mode="rewrite_only", code_match=False, gate=False),
    "R1": dict(desc="+ jieba BM25 with domain terms", tokenizer="zh", mode="rewrite_only", code_match=False, gate=False),
    "R2": dict(desc="+ recall on rewrite and question, rerank on question", tokenizer="zh", mode="both", code_match=False, gate=False),
    "R3": dict(desc="+ rerank score gate (no-evidence)", tokenizer="zh", mode="both", code_match=False, gate=True),
    "R4": dict(desc="+ exact fault-code match from metadata", tokenizer="zh", mode="both", code_match=True, gate=True),
}


def load_dataset() -> list[dict]:
    """Golden questions plus out-of-scope questions used only to calibrate the no-evidence gate."""
    rows = []
    for path in (DATASET, NEGATIVES):
        if path.exists():
            with path.open(encoding="utf-8") as handle:
                rows += [json.loads(line) for line in handle if line.strip()]
    return rows


def load_text() -> str:
    from PyPDF2 import PdfReader

    return "".join(page.extract_text() or "" for page in PdfReader(str(PDF)).pages)


def get_rewrites(dataset: list[dict], refresh: bool) -> dict[str, str]:
    cache = json.loads(REWRITES.read_text(encoding="utf-8")) if REWRITES.exists() and not refresh else {}
    missing = [item for item in dataset if item["question"] not in cache]
    if missing:
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(
            openai_api_key=os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
            model=os.getenv("LLM_MODEL", "deepseek-chat"),
            temperature=0,
        )
        for item in missing:
            cache[item["question"]] = llm.invoke(REWRITE_PROMPT.format(query=item["question"])).content.strip()
            print(f"[rewrite] {item['id']}: {cache[item['question']]}", flush=True)
        REWRITES.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    return cache


def run_config(name, cfg, docs, store, reranker, dataset, rewrites, top_k, min_score):
    retriever = HybridRetriever(
        docs,
        vectorstore=store,
        reranker=reranker,
        tokenizer=tokenize_zh if cfg["tokenizer"] == "zh" else tokenize_whitespace,
        top_k=top_k,
        k=5,
        min_score=min_score if cfg["gate"] else float("-inf"),
        code_match=cfg["code_match"],
    )
    rows = []
    for item in dataset:
        question, rewrite = item["question"], rewrites[item["question"]]
        result = retriever.retrieve(rewrite) if cfg["mode"] == "rewrite_only" else retriever.retrieve(question, recall_query=rewrite)
        returned = result.entry_ids()
        gold = item.get("gold_entries", [])
        row = {"id": item["id"], "category": item.get("category", ""), "gold": gold, "returned": returned,
               "scores": [round(s, 4) for s in result.scores], "top_score": result.top_score,
               "no_evidence": result.no_evidence}
        if gold:
            ranks = [returned.index(g) + 1 for g in gold if g in returned]
            row.update(hit=bool(ranks), recall=len(ranks) / len(gold), mrr=1 / min(ranks) if ranks else 0.0)
        rows.append(row)
    return rows


def summarize(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["gold"] and r["category"] != "data_analysis"]
    unanswerable = [r for r in rows if not r["gold"]]
    mean = lambda values: round(statistics.mean(values), 3) if values else None
    return {
        "n_answerable": len(answerable),
        "hit": mean([r["hit"] for r in answerable]),
        "recall": mean([r["recall"] for r in answerable]),
        "mrr": mean([r["mrr"] for r in answerable]),
        "false_refusal": mean([r["no_evidence"] for r in answerable]),
        "refusal": mean([r["no_evidence"] for r in unanswerable]),
    }


def per_category(rows: list[dict]) -> dict[str, dict]:
    groups = {}
    for row in rows:
        if row["gold"] and row["category"] != "data_analysis":
            groups.setdefault(row["category"] or "core", []).append(row)
    return {cat: {"n": len(items), "hit": round(statistics.mean(r["hit"] for r in items), 3),
                  "recall": round(statistics.mean(r["recall"] for r in items), 3)} for cat, items in sorted(groups.items())}


def score_gap(rows: list[dict]) -> str:
    """Top rerank score of answerable vs unanswerable questions, to calibrate the gate."""
    answerable = sorted(r["top_score"] for r in rows if r["gold"] and r["top_score"] is not None)
    unanswerable = sorted(r["top_score"] for r in rows if not r["gold"] and r["top_score"] is not None)
    fmt = lambda values: ", ".join(f"{v:.4f}" for v in values)
    return f"answerable lowest 5: {fmt(answerable[:5])}\nunanswerable: {fmt(unanswerable)}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", default=",".join(CONFIGS))
    parser.add_argument("--top-k", type=int, default=int(os.getenv("RETRIEVAL_TOP_K", "3")))
    parser.add_argument("--min-score", type=float, default=float(os.getenv("RERANK_MIN_SCORE", "0.05")))
    parser.add_argument("--refresh-rewrites", action="store_true")
    parser.add_argument("--label", default="retrieval_eval")
    args = parser.parse_args()

    from langchain_huggingface import HuggingFaceEmbeddings
    from sentence_transformers import CrossEncoder

    reranker = CrossEncoder(os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base"))
    dataset = load_dataset()
    rewrites = get_rewrites(dataset, args.refresh_rewrites)
    docs = build_documents(split_manual_text(load_text()))
    embedding_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    started = time.perf_counter()
    embeddings = HuggingFaceEmbeddings(model_name=embedding_name, encode_kwargs={"normalize_embeddings": True})
    store, collection, reused = build_vectorstore(docs, embeddings, embedding_name, os.getenv("CHROMA_PERSIST_DIR") or None)
    print(f"[index] {len(docs)} chunks, collection {collection}, reused={reused}, {time.perf_counter() - started:.1f}s")

    report = {"embedding": embedding_name, "chunks": len(docs), "top_k": args.top_k, "min_score": args.min_score, "configs": {}}
    lines = [f"# Retrieval-only eval ({len(dataset)} questions, {len(docs)} chunks, top_k={args.top_k}, gate={args.min_score})", "",
             f"Embedding: `{Path(embedding_name).name}`. Rewrites cached in `evals/rewrites_cache.json`.", "",
             "| config | change | hit@k | recall@k | MRR | false refusal | refusal (unanswerable) |",
             "|---|---|---|---|---|---|---|"]
    for name in args.configs.split(","):
        cfg = CONFIGS[name]
        rows = run_config(name, cfg, docs, store, reranker, dataset, rewrites, args.top_k, args.min_score)
        summary = summarize(rows)
        report["configs"][name] = {"desc": cfg["desc"], "summary": summary, "by_category": per_category(rows), "rows": rows}
        lines.append(f"| {name} | {cfg['desc']} | {summary['hit']} | {summary['recall']} | {summary['mrr']} | {summary['false_refusal']} | {summary['refusal']} |")
        print(f"[{name}] {summary}")
        print(score_gap(rows))
        for row in rows:
            if row["gold"] and row.get("recall", 1) < 1:
                print(f"   miss {row['id']}: gold={row['gold']} got={row['returned']}")

    # BM25 on its own, so the tokenizer change is visible without the reranker masking it.
    from langchain_community.retrievers import BM25Retriever

    answerable = [item for item in dataset if item.get("gold_entries") and item.get("category") != "data_analysis"]
    lines += ["", "BM25 alone (no dense search, no rerank), answerable questions:", "",
              "| tokenizer | query | hit@1 | hit@5 |", "|---|---|---|---|"]
    for tok_name, tok in (("whitespace", tokenize_whitespace), ("jieba + domain terms", tokenize_zh)):
        bm25 = BM25Retriever.from_documents(docs, preprocess_func=tok, k=5)
        for query_name, pick in (("question", lambda it: it["question"]), ("rewrite", lambda it: rewrites[it["question"]])):
            ranked = [[d.metadata["entry_id"] for d in bm25.invoke(pick(it))] for it in answerable]
            hit1 = statistics.mean(bool(r) and r[0] in it["gold_entries"] for r, it in zip(ranked, answerable))
            hit5 = statistics.mean(any(g in r for g in it["gold_entries"]) for r, it in zip(ranked, answerable))
            lines.append(f"| {tok_name} | {query_name} | {hit1:.3f} | {hit5:.3f} |")

    last = args.configs.split(",")[-1]
    lines += ["", f"Per category ({last}):", "", "| category | n | hit@k | recall@k |", "|---|---|---|---|"]
    for cat, values in report["configs"][last]["by_category"].items():
        lines.append(f"| {cat} | {values['n']} | {values['hit']} | {values['recall']} |")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{args.label}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    (RESULTS / f"{args.label}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[done] evals/results/{args.label}.md")


if __name__ == "__main__":
    main()