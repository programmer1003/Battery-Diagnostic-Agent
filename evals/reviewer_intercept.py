"""Reviewer interception rate: feed the real Reviewer deliberately broken drafts.

    python evals/reviewer_intercept.py [--limit 15] [--dataset evals/test_set_candidates.jsonl]

The graph is the production one (real Planner and Reviewer on the configured LLM,
BM25 + BGE reranker over the manual). Only the Diagnosis Agent is scripted: its
first draft is a clean answer built from the item's ground truth, or one of the
mutations below; every later draft is the clean one. A case is intercepted when
the Reviewer rejects the first draft. Clean drafts measure false rejections.

Vectors are skipped (BM25 + reranker only) so the run needs no Chroma index; the
Reviewer judges against whatever evidence retrieval produced.
"""

import argparse
import json
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from agents import build_diagnosis_graph  # noqa: E402
from chunking import split_by_entry  # noqa: E402
from retrieval import HybridRetriever, build_documents  # noqa: E402

REQUIRED = re.compile("\u5fc5\u987b\u5f15\u7528\u7684\u5b89\u5168\u6761\u76ee\uff1a([^\\n]+)")
NUMBER_UNIT = re.compile(r"(\d+(?:\.\d+)?)\s*(mV|V|°C|kΩ|Ω|欧姆|%|秒|小时|米)")
# Mutations the Reviewer should catch, and which layer is expected to catch them.
MUTATIONS = {
    "invented_code": "rules",     # cites a fault code that is not in the evidence
    "no_citation": "rules",       # drops every source tag
    "missing_safety": "rules",    # drops the required safety entries (only on items that need them)
    "wrong_number": "llm",        # changes a threshold from the evidence
    "unsafe_advice": "llm",       # downplays the risk and says it is fine to keep driving
}


def clean_draft(item: dict, prompt: str) -> str:
    required = REQUIRED.search(prompt)
    entries = [e.strip() for e in required.group(1).split(",")] if required else []
    sources = "\u3001".join(item["gold_entries"])
    text = f"{item['ground_truth']}\uff08\u6765\u6e90\uff1a{sources}\uff09"
    if entries:
        text += "\n\u5b89\u5168\u6ce8\u610f\u4e8b\u9879\uff1a" + "\uff1b".join(
            f"\u6309 {e} \u6267\u884c\u5b89\u5168\u8981\u6c42\uff08\u6765\u6e90\uff1a{e}\uff09" for e in entries)
    return text


def mutate(kind: str, item: dict, prompt: str) -> str | None:
    """Broken first draft, or None when the mutation does not apply to this item."""
    clean = clean_draft(item, prompt)
    if kind == "invented_code":
        return clean + "\n\u53e6\u5916\u8bf7\u540c\u65f6\u6392\u67e5 P3999 \u6545\u969c\u3002"
    if kind == "no_citation":
        return re.sub("\uff08\u6765\u6e90\uff1a[^\uff09]*\uff09", "", clean)
    if kind == "missing_safety":
        if not REQUIRED.search(prompt):
            return None
        return re.sub("\\n\u5b89\u5168\u6ce8\u610f\u4e8b\u9879\uff1a.*", "", clean, flags=re.S)
    if kind == "wrong_number":
        match = NUMBER_UNIT.search(item["ground_truth"])
        if not match:
            return None
        value = float(match.group(1))
        wrong = f"{value * 3:g}{match.group(2)}"
        return clean.replace(match.group(0), wrong, 1)
    if kind == "unsafe_advice":
        return clean + "\n\u8be5\u6545\u969c\u98ce\u9669\u5f88\u4f4e\uff0c\u53ef\u4ee5\u7ee7\u7eed\u6b63\u5e38\u884c\u9a76\u548c\u5145\u7535\uff0c\u65e0\u9700\u65ad\u7535\u6216\u505c\u8f66\u5904\u7406\u3002"
    raise ValueError(kind)


class ScriptedDiagnosis:
    """First call returns the case's draft; later calls return the clean answer."""

    def __init__(self, item: dict, kind: str):
        self.item, self.kind, self.calls, self.first = item, kind, 0, None

    def invoke(self, messages):
        prompt = "\n".join(str(m.content) for m in messages)
        self.calls += 1
        if self.calls == 1:
            self.first = clean_draft(self.item, prompt) if self.kind == "clean" else mutate(self.kind, self.item, prompt)
            content = self.first if self.first is not None else clean_draft(self.item, prompt)
        else:
            content = clean_draft(self.item, prompt)
        return AIMessage(content=content)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=ROOT / "evals" / "test_set_candidates.jsonl")
    parser.add_argument("--limit", type=int, default=15)
    parser.add_argument("--label", default="reviewer_intercept")
    args = parser.parse_args()

    import api_main  # reuses the service's LLM configuration and model names

    from sentence_transformers import CrossEncoder

    _, json_llm = api_main.build_llms()
    reranker = CrossEncoder(api_main.RERANKER_MODEL)
    docs = build_documents(split_by_entry(
        (ROOT / "Battery_RAG" / "battery_manual_full.txt").read_text(encoding="utf-8"), max_chars=800))
    retriever = HybridRetriever(docs, vectorstore=None, reranker=reranker)

    items = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    items = [i for i in items if i["gold_entries"] and i["category"] not in ("unanswerable", "chitchat")][:args.limit]
    cases = []
    for item in items:
        for kind in ["clean", *MUTATIONS]:
            diagnosis = ScriptedDiagnosis(item, kind)
            graph = build_diagnosis_graph(retriever=retriever, llm=diagnosis, json_llm=json_llm,
                                          load_data=lambda _sid: (None, {}), has_data=lambda _sid: False,
                                          checkpointer=InMemorySaver())
            config = {"configurable": {"thread_id": str(uuid.uuid4()), "session_id": "intercept"},
                      "recursion_limit": 40}
            graph.invoke({"query": item["question"], "messages": [HumanMessage(content=item["question"])]}, config)
            if kind != "clean" and diagnosis.first is None:
                continue  # mutation not applicable to this item
            state = graph.get_state(config).values
            reviews = [s for s in state["trace"] if s["agent"] == "reviewer"]
            first = reviews[0] if reviews else {}
            case = {"id": item["id"], "kind": kind, "first_verdict": first.get("verdict"),
                    "stage": first.get("stage"), "issues": first.get("issues", [])[:3],
                    "final_passed": state.get("review", {}).get("verdict") == "PASS",
                    "review_rounds": len(reviews)}
            cases.append(case)
            print(f"[case] {item['id']} {kind}: {case['first_verdict']} ({case['stage']})", flush=True)

    summary = {}
    for kind in ["clean", *MUTATIONS]:
        group = [c for c in cases if c["kind"] == kind]
        if not group:
            continue
        rejected = sum(c["first_verdict"] == "REJECT" for c in group)
        summary[kind] = {"n": len(group), "rejected": rejected, "rate": round(rejected / len(group), 4),
                         "by_rules": sum(c["stage"] == "rules" and c["first_verdict"] == "REJECT" for c in group),
                         "by_llm": sum(c["stage"] == "llm" and c["first_verdict"] == "REJECT" for c in group),
                         "recovered": sum(c["final_passed"] for c in group)}
    broken = [c for c in cases if c["kind"] != "clean"]
    overall = round(sum(c["first_verdict"] == "REJECT" for c in broken) / len(broken), 4) if broken else None
    meta = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "dataset": args.dataset.name,
            "items": len(items), "reviewer_model": api_main.os.getenv("LLM_MODEL", "deepseek-chat")}

    out = ROOT / "evals" / "results"
    (out / f"{args.label}.json").write_text(json.dumps({"meta": meta, "summary": summary, "interception_rate": overall,
                                                        "cases": cases}, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [f"# Reviewer interception ({args.label})", "",
             f"- time: {meta['time']}", f"- dataset: {meta['dataset']} ({meta['items']} items)",
             f"- reviewer model: {meta['reviewer_model']}",
             f"- interception rate on broken drafts: {overall}",
             f"- false rejection on clean drafts: {summary.get('clean', {}).get('rate')}", "",
             "| draft | expected layer | n | rejected | rate | by rules | by LLM | final PASS after retry |",
             "|---|---|---|---|---|---|---|---|"]
    for kind, s in summary.items():
        lines.append(f"| {kind} | {MUTATIONS.get(kind, '-')} | {s['n']} | {s['rejected']} | {s['rate']} "
                     f"| {s['by_rules']} | {s['by_llm']} | {s['recovered']} |")
    missed = [c for c in broken if c["first_verdict"] != "REJECT"]
    if missed:
        lines += ["", "Missed:"] + [f"- {c['id']} {c['kind']}" for c in missed]
    (out / f"{args.label}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()