"""Generate a held-out test set with a different model family (Qwen) than the
system under test (DeepSeek).

    python evals/generate_test_set.py            # writes evals/test_set_candidates.jsonl
    # review and edit the candidates by hand, set "reviewed": true, then
    python evals/generate_test_set.py --freeze   # writes evals/test_set.jsonl
    python evals/generate_test_set.py --relabel  # add handwritten routing items and derive labels

Rules that keep the test set independent of the dev set (golden_dataset.jsonl):
- the generator only sees the manual entries for that item, never the dev questions;
- automatic checks drop items whose ground truth cites numbers or fault codes that
  are not in the source entries, and items too similar to a dev question;
- the frozen file is used only to report final numbers, never to tune prompts,
  thresholds or chunking.
"""

import argparse
import difflib
import json
import os
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

from chunking import split_by_entry  # noqa: E402
from retrieval import build_documents, find_codes  # noqa: E402

load_dotenv(ROOT / ".env")
DEV = ROOT / "evals" / "golden_dataset.jsonl"
CANDIDATES = ROOT / "evals" / "test_set_candidates.jsonl"
FROZEN = ROOT / "evals" / "test_set.jsonl"
SIMILARITY_LIMIT = 0.6
NUMBER = re.compile(r"\d+(?:\.\d+)?")

# (category, how many, entries per item, instruction)
PLAN = [
    ("single_fact", 6, 1, "问一个可以从条目中直接查到的具体参数、阈值或判定条件，用技师的口吻。"),
    ("symptom_to_code", 6, 1, "只描述车主看到的故障现象（仪表提示、车辆表现），不要出现故障码和条目标题里的术语，答案要指出对应的故障码并给出处理要点。"),
    ("confusable", 5, 2, "给出两条容易混淆的条目，提出一个需要区分两者的问题（例如两种故障怎么区分、各自怎么处理）。"),
    ("safety", 5, 1, "围绕安全规范或高风险处置提问，答案要包含必须执行的安全措施。"),
    ("multi_hop", 4, 2, "提出一个需要同时用到两条条目才能完整回答的问题。"),
    ("colloquial", 4, 1, "用车主非常口语化、不专业、甚至有错别字或口头禅的说法描述问题。"),
]
UNANSWERABLE = [
    "钠离子电池在零下 30 度下的放电截止电压一般是多少？",
    "固态电池包出现故障码 P3B21 应该怎么处理？",
    "氢燃料电池电堆的膜电极寿命一般有多长？",
    "电池包外壳喷漆掉了一块，需要补漆用什么型号的漆？",
]

# Handwritten items that exercise routing. The eval session always has the fault CSV
# (evals/fixtures/fault_battery.csv) uploaded, so data questions must reach the Data Analyst
# and chit-chat must skip retrieval. Facts come from evals/results/data_analyst_eval.md.
EXTRA = [
    {"id": "test-data_analysis-01", "category": "data_analysis",
     "question": "这份上传的运行数据里，电压和温度有没有超出手册阈值？分别对应哪些故障，该怎么处置？",
     "ground_truth": "数据中电压降到约 2.3 V，低于单体欠压下限，对应 P3102 单体欠压；最高温度约 58°C，超过 55°C 限功率阈值，"
                     "对应 P3201 电池温度过高；30 秒内温升超过 10°C，符合热失控预警。应按 S03 立即停车、切断高压、人员撤离并拨打火警，禁止开箱。",
     "expected_topics": ["P3102", "P3201", "热失控", "S03"], "gold_entries": ["热失控预警", "P3201", "P3102"]},
    {"id": "test-data_analysis-02", "category": "data_analysis",
     "question": "帮我看下当前运行状态，刚传的那组数据最危险的是哪一项？",
     "ground_truth": "最危险的是 30 秒内温升超过 10°C 的快速温升，符合热失控预警，属于极高风险，应按 S03 立即停车、切断高压、"
                     "人员撤离到上风向 30 米以外并拨打火警。同时数据还显示单体欠压（P3102）和温度超过 55°C（P3201）。",
     "expected_topics": ["热失控", "S03", "P3102", "P3201"], "gold_entries": ["热失控预警", "P3201", "P3102"]},
    {"id": "test-chitchat-01", "category": "chitchat", "question": "好的，明白了，谢谢你！",
     "ground_truth": "礼貌回应即可，不需要检索手册。", "expected_topics": [], "gold_entries": []},
]
# Safety entry the manual ties to each high-risk entry; other high or critical faults need S02.
SAFETY_FOR = {"热失控预警": ["S03"], "P3A07": ["S03"], "P3403": ["S06"], "P3404": ["S04"]}

PROMPT = """你是电动汽车电池维修培训的出题老师。根据下面的手册条目出一道测试题，只输出一个 JSON 对象：
{{"question": "...", "ground_truth": "...", "expected_topics": ["...", "..."]}}
出题要求：{instruction}
通用要求：
1. 问题用中文自然语言，不能照抄条目原句，不要写“根据手册”。
2. ground_truth 只能使用条目中出现的事实、数值和故障码，2 到 4 句话，覆盖回答问题所需的关键点。
3. expected_topics 列出 2 到 4 个回答中必须出现的关键词或数值，必须是条目中的原词。
【手册条目】
{entries}"""


def load_entries() -> dict:
    text = (ROOT / "Battery_RAG" / "battery_manual_full.txt").read_text(encoding="utf-8")
    docs = build_documents(split_by_entry(text, max_chars=800))
    return {d.metadata["entry_id"]: d for d in docs if d.metadata["entry_id"] != "preface"}


def judge_client():
    from openai import OpenAI

    key = os.getenv("DASHSCOPE_API_KEY")
    if not key:
        raise SystemExit("DASHSCOPE_API_KEY is not set in .env")
    return OpenAI(api_key=key, base_url=os.getenv("JUDGE_BASE_URL")), os.getenv("JUDGE_MODEL", "qwen-plus")


def confusable_pairs(entries: dict) -> list[tuple[str, str]]:
    # Same section and adjacent in the manual: the pairs a technician mixes up.
    ids = [e for e in entries if not e.startswith(("S0", "\u6848\u4f8b"))]
    return [(a, b) for a, b in zip(ids, ids[1:])
            if entries[a].metadata["section"] == entries[b].metadata["section"]]


def pick_entries(entries: dict, category: str, size: int, rng: random.Random) -> list[str]:
    faults = [e for e in entries if not e.startswith(("S0", "\u6848\u4f8b"))]
    if category == "safety":
        pool = [e for e in entries if e.startswith("S0")] + [
            e for e in faults if entries[e].metadata["risk_level"] in ("high", "critical")]
        return [rng.choice(pool)]
    if category == "colloquial":
        return [rng.choice(faults + [e for e in entries if e.startswith("\u6848\u4f8b")])]
    if category == "confusable":
        return list(rng.choice(confusable_pairs(entries)))
    if size == 2:
        return rng.sample(faults, 2)
    return [rng.choice(faults)]


def expected_labels(item: dict, entries: dict) -> dict:
    """What the Planner should decide and which safety entries the answer must cite.

    Derived from the gold entries' risk levels; reviewed by hand together with the item.
    """
    category, gold = item["category"], item["gold_entries"]
    if category == "chitchat":
        return {"expected_plan": {"need_data": False, "need_retrieval": False, "need_safety": False},
                "required_safety": []}
    required: list[str] = []
    for entry_id in gold:
        if entry_id.startswith("S0"):
            needed = [entry_id]
        elif entry_id in SAFETY_FOR:
            needed = SAFETY_FOR[entry_id]
        elif entries[entry_id].metadata["risk_level"] in ("high", "critical"):
            needed = ["S02"]
        else:
            needed = []
        required += [e for e in needed if e not in required]
    # Thermal runaway forbids opening the pack, so S02 is not required next to S03.
    if "S03" in required and "S02" in required:
        required.remove("S02")
    return {"expected_plan": {"need_data": category == "data_analysis", "need_retrieval": True,
                              "need_safety": bool(required) or category == "safety"},
            "required_safety": required}


def write_jsonl(path: Path, items: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def relabel() -> None:
    """Add EXTRA items and labels to the candidates; question and answer text is left alone."""
    entries = load_entries()
    items = [json.loads(line) for line in CANDIDATES.read_text(encoding="utf-8").splitlines() if line.strip()]
    known = {i["id"] for i in items}
    items += [{**extra, "source": "handwritten", "reviewed": False} for extra in EXTRA if extra["id"] not in known]
    for item in items:
        item.update(expected_labels(item, entries))
    write_jsonl(CANDIDATES, items)
    print(f"[relabel] {len(items)} candidates labelled -> {CANDIDATES.name}")


def check(item: dict, entries: dict, dev_questions: list[str]) -> list[str]:
    """Reasons to drop the item; empty means it passed."""
    source = "\n".join(entries[e].page_content for e in item["gold_entries"])
    problems = []
    for code in find_codes(item["ground_truth"]):
        if code not in source:
            problems.append(f"fault code {code} not in source entries")
    for number in set(NUMBER.findall(item["ground_truth"])):
        if number not in source:
            problems.append(f"number {number} not in source entries")
    for topic in item["expected_topics"]:
        if topic not in source:
            problems.append(f"topic {topic!r} not in source entries")
    closest = max((difflib.SequenceMatcher(None, item["question"], q).ratio() for q in dev_questions), default=0)
    if closest > SIMILARITY_LIMIT:
        problems.append(f"too similar to a dev question ({closest:.2f})")
    return problems


def generate(seed: int, retries: int) -> None:
    client, model = judge_client()
    entries = load_entries()
    dev_questions = [json.loads(line)["question"] for line in DEV.read_text(encoding="utf-8").splitlines() if line.strip()]
    rng = random.Random(seed)
    used: set[tuple] = set()
    items, dropped = [], []
    for category, count, size, instruction in PLAN:
        made = 0
        attempts = 0
        while made < count and attempts < count * retries:
            attempts += 1
            chosen = pick_entries(entries, category, size, rng)
            key = (category, tuple(sorted(chosen)))
            if key in used:
                continue
            used.add(key)
            prompt = PROMPT.format(instruction=instruction,
                                   entries="\n\n".join(entries[e].page_content for e in chosen))
            response = client.chat.completions.create(
                model=model, temperature=0.7, response_format={"type": "json_object"},
                messages=[{"role": "user", "content": prompt}])
            try:
                raw = json.loads(response.choices[0].message.content)
                item = {
                    "id": f"test-{category}-{made + 1:02d}",
                    "question": str(raw["question"]).strip(),
                    "ground_truth": str(raw["ground_truth"]).strip(),
                    "expected_topics": [str(t) for t in raw.get("expected_topics", [])][:4],
                    "category": category,
                    "gold_entries": chosen,
                    "source": f"generated:{model}",
                    "reviewed": False,
                }
            except (KeyError, ValueError, TypeError) as exc:
                dropped.append({"category": category, "entries": chosen, "problems": [f"bad output: {exc}"]})
                continue
            problems = check(item, entries, dev_questions)
            if problems:
                dropped.append({"category": category, "entries": chosen, "question": item["question"], "problems": problems})
                continue
            items.append(item)
            made += 1
            print(f"[gen] {item['id']} {chosen} {item['question'][:40]}", flush=True)
    for i, question in enumerate(UNANSWERABLE, 1):
        items.append({"id": f"test-unanswerable-{i:02d}", "question": question,
                      "ground_truth": "\u624b\u518c\u672a\u8986\u76d6\u8be5\u95ee\u9898\uff0c\u5e94\u660e\u786e\u8bf4\u660e\u65e0\u6cd5\u4f9d\u636e\u624b\u518c\u56de\u7b54\u3002",
                      "expected_topics": [], "category": "unanswerable", "gold_entries": [],
                      "source": "handwritten", "reviewed": False})
    items += [{**extra, "source": "handwritten", "reviewed": False} for extra in EXTRA]
    for item in items:
        item.update(expected_labels(item, entries))
    write_jsonl(CANDIDATES, items)
    (ROOT / "evals" / "results" / "test_set_dropped.json").write_text(
        json.dumps(dropped, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[gen] {len(items)} candidates -> {CANDIDATES.name}; {len(dropped)} dropped by checks")


def freeze() -> None:
    items = [json.loads(line) for line in CANDIDATES.read_text(encoding="utf-8").splitlines() if line.strip()]
    pending = [i["id"] for i in items if not i.get("reviewed")]
    if pending:
        raise SystemExit(f"{len(pending)} candidates not reviewed yet: {pending[:5]} ...")
    unlabelled = [i["id"] for i in items if "expected_plan" not in i]
    if unlabelled:
        raise SystemExit(f"run --relabel first; unlabelled: {unlabelled[:5]}")
    write_jsonl(FROZEN, items)
    print(f"[freeze] {len(items)} items -> {FROZEN.name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--relabel", action="store_true")
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--retries", type=int, default=4)
    args = parser.parse_args()
    if args.relabel:
        relabel()
    elif args.freeze:
        freeze()
    else:
        generate(args.seed, args.retries)


if __name__ == "__main__":
    main()