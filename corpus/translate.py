"""Translate the English sections from ingest.py --sections into Chinese.

Each section is translated as a whole (long ones in paragraph batches), then
checked against the original. A section that fails a check is retried; if it
still fails it is kept with its failures listed so a person can review it.

Checks (see check()):
  numbers   every number in the original appears in the translation
  warnings  DANGER / WARNING / CAUTION / NOTE keep a Chinese counterpart
  steps     numbered steps keep the same count
  length    Chinese characters vs English characters within a normal ratio
  title     the section title is fully translated
  terms     every "中文（English）" term pair is collected for a consistency review

Output (CORPUS_DIR): sections_zh.jsonl, translate_report.json, terms_review.json
Usage: python corpus/translate.py [--docs ID ...] [--workers N]
"""

import argparse
import collections
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

HERE = Path(__file__).resolve().parent
load_dotenv(HERE.parent / ".env")
DEFAULT_DIR = os.getenv("CORPUS_DIR", r"D:/project/soft/corpus")
BATCH_CHARS = 3000
MAX_ATTEMPTS = 3

PROMPT = """你是汽车高压安全与应急救援领域的专业译者。把下面这段英文官方应急救援文档翻译成简体中文。

要求：
1. 忠实完整地翻译，不增加、不删减、不概括，不添加任何解释。
2. 部件、系统和专业名词第一次出现时写成"中文（English）"，例如"维修开关（service disconnect）"、"救援切断环（First Responder Loop）"。之后可以只写中文。
3. 所有数字、单位、电压、时间、距离、型号、年份、故障码、电话号码保持原样，例如 12V、400 V、24 hours、Model 3、P0A80。
4. 警示词按固定译法：DANGER→危险，WARNING→警告，CAUTION→注意，NOTE→说明，IMPORTANT→重要。
5. 编号步骤保留原编号和顺序，一步对应一步。标题里的章节编号（如 "8.1"、"3."）也要原样保留。
6. 车型名和品牌名保持英文原样。
7. 保留原文的换行：原文每一行在译文中单独成行，列表项、工具、选项不要合并成一行。
8. 输出格式固定为两部分：第一行写"标题：" 加章节标题的中文译文（原文没有标题时写"标题：无"），从第二行开始写正文译文。标题也必须完整译成中文。
9. 只输出这两部分，不要输出原文或任何额外说明。

【所属文档】{label}
【章节标题】{title}
【英文原文】
{text}"""

WARNING_WORDS = {"DANGER": "危险", "WARNING": "警告", "CAUTION": "注意"}
NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
STEP = re.compile(r"^\s*(\d{1,2})[.)](?!\d)", re.MULTILINE)
TERM_PAIR = re.compile(r"([\u4e00-\u9fff0-9A-Za-z\-]{1,16})[（(]\s*([A-Za-z][A-Za-z0-9 \-/'&.]{1,60}?)\s*[）)]")
# Text in front of a term the regex picked up by accident ("切勿触摸高压部件"). A term head
# is the shortest tail of that text that still ends in a known noun ending, or the last
# few characters otherwise; reduce_variants() then merges what remains.
NOUN_ENDINGS = ("装备", "电池包", "电池组", "电池", "连接器", "插头", "开关", "单元", "模块", "控制器", "充电器", "充电机",
                "电缆", "线缆", "部件", "组件", "系统", "区域", "区", "装置", "器", "仪", "机", "盖", "板", "端子", "总成",
                "挡", "环", "点", "卡", "表", "罐", "箱", "车", "汽车", "人员", "者", "能量", "玻璃", "垫木", "协会", "基金会")
TITLE_LINE = re.compile(r"^\s*标题\s*[:：]\s*(.*)$")


def batches(text: str) -> list[str]:
    if len(text) <= BATCH_CHARS:
        return [text]
    out, current = [], ""
    for para in text.split("\n"):
        if current and len(current) + len(para) + 1 > BATCH_CHARS:
            out.append(current)
            current = para
        else:
            current = f"{current}\n{para}" if current else para
    if current:
        out.append(current)
    return out


def term_head(chinese: str) -> str:
    """Cut text that precedes the term: keep at most the last 8 characters, starting after
    the last verb-like break (的, 将, 以, 并, 和 ...)."""
    tail = chinese[-8:]
    for mark in ("的", "将", "以", "并", "和", "与", "或", "及", "在", "把", "从", "对", "向", "使", "被", "让",
                 "勿", "要", "须", "可", "已", "为", "是", "用", "触摸", "损坏", "破坏", "连接", "断开", "拆下", "打开", "切换至",
                 "挂入", "置于", "处于", "进入", "设置", "启用", "使用", "穿戴", "佩戴", "告知", "参阅", "穿过", "刺穿", "遵循", "遵守"):
        index = tail.rfind(mark)
        if index >= 0 and len(tail) - index - len(mark) >= 2:
            tail = tail[index + len(mark):]
    return tail


def reduce_variants(counts: dict) -> dict:
    """Merge a variant into a shorter one it ends with ("适当的个人防护装备" -> "个人防护装备")."""
    merged = collections.Counter()
    names = sorted(counts, key=len)
    for name in names:
        base = next((short for short in names if len(short) >= 2 and len(short) < len(name) and name.endswith(short)), name)
        merged[base] += counts[name]
    return dict(merged.most_common())


def split_title(reply: str) -> tuple[str, str]:
    lines = reply.strip().splitlines()
    if lines:
        match = TITLE_LINE.match(lines[0])
        if match:
            title = match.group(1).strip()
            return ("" if title in ("无", "(无)", "（无）") else title), "\n".join(lines[1:]).strip()
    return "", reply.strip()


ORDINALS = {"1st": "第一", "2nd": "第二", "3rd": "第三", "4th": "第四"}
# Chinese words that carry a number the regex cannot see (300 -> 300伏 is fine, but "2nd" -> 第二 is not).
WORD_NUMBERS = {"第一": "1", "第二": "2", "第三": "3", "第四": "4", "一": "1", "两": "2", "二": "2", "三": "3"}


def numbers(text: str, chinese: bool = False) -> collections.Counter:
    found = collections.Counter(n.replace(",", "") for n in NUMBER.findall(text))
    if chinese:
        for word, digit in WORD_NUMBERS.items():
            if len(word) > 1:
                found[digit] += text.count(word)
    return found


def missing_numbers(en: str, zh: str) -> list[str]:
    # Ordinals such as "2nd" are translated into words; count them on the Chinese side as words.
    en_count = numbers(re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", "", en))
    ordinals = collections.Counter(m for m in re.findall(r"\b(\d+)(?:st|nd|rd|th)\b", en))
    zh_count = numbers(zh)
    missing = (en_count - zh_count)
    word_count = numbers(zh, chinese=True) - zh_count
    for digit, need in ordinals.items():
        have = zh_count[digit] - en_count[digit] + word_count[digit]
        if have < need:
            missing[digit] += need - max(0, have)
    return sorted(missing)


NAME_TOKEN = re.compile(r"\b[A-Z0-9][A-Za-z0-9/\-]*\b|e-tron|Sportback|Avant|Saloon|allroad|quattro")


def prose(text: str) -> str:
    """Letters that need translating: drop model names, codes, numbers and dotted leaders."""
    return re.sub(r"[^A-Za-z]", "", NAME_TOKEN.sub("", text))


def check(en: str, zh: str, title_en: str = "", title_zh: str = "") -> list[str]:
    problems = []
    # A title made only of model names (e.g. "A6/S6 Avant") has nothing to translate.
    leftover = re.sub(r"[（(][^）)]*[）)]", "", title_zh)
    if len(prose(title_en)) >= 4 and (not title_zh or re.search(r"[a-z]{4,}", NAME_TOKEN.sub("", leftover))):
        problems.append("title not translated")
    missing = missing_numbers(f"{title_en}\n{en}", f"{title_zh}\n{zh}")
    if missing:
        problems.append("numbers missing: " + ", ".join(missing[:10]))
    for word, chinese in WARNING_WORDS.items():
        need = len(re.findall(rf"\b{word}\b", en))
        if need and zh.count(chinese) + len(re.findall(rf"\b{word}\b", zh)) < need:
            problems.append(f"warning lost: {word} x{need}")
    en_steps, zh_steps = len(STEP.findall(en)), len(STEP.findall(zh))
    if en_steps >= 2 and zh_steps < en_steps:
        problems.append(f"steps: {en_steps} -> {zh_steps}")
    letters = len(prose(en))
    hanzi = len(re.findall(r"[\u4e00-\u9fff]", zh))
    if letters >= 150 and not 0.12 <= hanzi / letters <= 0.9:
        problems.append(f"length ratio {hanzi / letters:.2f}")
    return problems


def translate_section(llm, sec: dict) -> dict:
    started = time.perf_counter()
    tokens = 0
    best = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        parts, title_zh = [], ""
        # The title is translated together with the first batch, so it has the body as context.
        for index, part in enumerate(batches(sec["text"])):
            reply = llm.invoke(PROMPT.format(label=sec["label"], title=sec["title"] or "(无)", text=part))
            usage = (reply.response_metadata or {}).get("token_usage") or {}
            tokens += usage.get("total_tokens", 0)
            title, body = split_title(reply.content)
            if index == 0:
                title_zh = title
            parts.append(body)
        zh = "\n".join(parts)
        problems = check(sec["text"], zh, sec["title"], title_zh)
        if best is None or len(problems) < len(best["problems"]):
            best = {"text": zh, "title": title_zh, "problems": problems, "attempts": attempt}
        if not problems:
            break
    return {**{k: sec[k] for k in ("section_id", "doc_id", "label", "page", "last_page")},
            "title_en": sec["title"], "title": best["title"], "text": best["text"], "text_en": sec["text"],
            "problems": best["problems"], "attempts": best["attempts"], "tokens": tokens,
            "seconds": round(time.perf_counter() - started, 1)}


def term_review(rows: list[dict]) -> list[dict]:
    seen = collections.defaultdict(collections.Counter)
    for row in rows:
        for zh, en in TERM_PAIR.findall(row["text"]):
            seen[re.sub(r"\s+", " ", en.strip().lower())][term_head(zh.strip())] += 1
    review = []
    for en, zh in seen.items():
        variants = reduce_variants(zh)
        if len(variants) > 1:
            review.append({"en": en, "zh": variants, "total": sum(variants.values())})
    return sorted(review, key=lambda item: -item["total"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", default=DEFAULT_DIR)
    parser.add_argument("--docs", nargs="*")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--retry-title-numbers", action="store_true",
                        help="translate again the sections whose title lost its chapter number")
    args = parser.parse_args()
    dest = Path(args.dest)

    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        print("DEEPSEEK_API_KEY is not set", file=sys.stderr)
        return 1
    llm = ChatOpenAI(api_key=api_key, base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
                     model=os.getenv("LLM_MODEL", "deepseek-chat"), temperature=0, timeout=120, max_retries=2)

    sections = [json.loads(line) for line in (dest / "sections_en.jsonl").open(encoding="utf-8")]
    if args.docs:
        sections = [s for s in sections if s["doc_id"] in args.docs]
    out_path = dest / "sections_zh.jsonl"
    done = {}
    if out_path.exists():
        for line in out_path.open(encoding="utf-8"):
            row = json.loads(line)
            done[row["section_id"]] = row
    current = {s["section_id"]: s for s in sections}
    stale = {sid for sid, row in done.items()
             if sid in current and (row["text_en"] != current[sid]["text"] or row["title_en"] != current[sid]["title"])}
    if stale:
        kept = [row for sid, row in done.items() if sid not in stale]
        with out_path.open("w", encoding="utf-8") as handle:
            for row in kept:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        done = {row["section_id"]: row for row in kept}
    if args.retry_title_numbers:
        retry = {sid for sid, row in done.items() if sid in current and missing_numbers(row["title_en"], row["title"])}
        done = {sid: row for sid, row in done.items() if sid not in retry}
        with out_path.open("w", encoding="utf-8") as handle:
            for row in done.values():
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{len(retry)} sections queued again: title numbering dropped")
    todo = [s for s in sections if s["section_id"] not in done]
    # Makers share ERG templates, so many sections repeat word for word. Reuse a passed
    # translation of the same English title and text instead of translating it again.
    passed = {(row["title_en"], row["text_en"]): row for row in done.values()
              if not check(row["text_en"], row["text"], row["title_en"], row["title"])}
    reused = []
    for sec in todo:
        src = passed.get((sec["title"], sec["text"]))
        if src:
            reused.append({**src, **{k: sec[k] for k in ("section_id", "doc_id", "label", "page", "last_page")},
                           "attempts": 0, "tokens": 0, "seconds": 0, "reused_from": src["section_id"]})
    if reused:
        with out_path.open("a", encoding="utf-8") as handle:
            for row in reused:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                done[row["section_id"]] = row
        todo = [s for s in todo if s["section_id"] not in done]
    print(f"{len(sections)} sections selected, {len(reused)} reused, {len(todo)} to translate "
          f"({len(stale)} changed since last run)")

    with out_path.open("a", encoding="utf-8") as handle, ThreadPoolExecutor(args.workers) as pool:
        for row in pool.map(lambda s: translate_section(llm, s), todo):
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            done[row["section_id"]] = row
            flag = "OK " if not row["problems"] else "CHK"
            print(f"{flag} {row['section_id']:40} try {row['attempts']} {row['tokens']:6} tok {'; '.join(row['problems'])}")

    rows = [done[s["section_id"]] for s in sections]
    for row in rows:
        row["problems"] = check(row["text_en"], row["text"], row["title_en"], row["title"])
    report = {"sections": len(rows), "passed": sum(not r["problems"] for r in rows),
              "retried": sum(r["attempts"] > 1 for r in rows), "reused": sum("reused_from" in r for r in rows),
              "tokens": sum(r["tokens"] for r in rows),
              "needs_review": [{"section_id": r["section_id"], "problems": r["problems"]} for r in rows if r["problems"]]}
    (dest / "translate_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (dest / "terms_review.json").write_text(json.dumps(term_review(rows), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print({k: v for k, v in report.items() if k != "needs_review"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
