"""Unify term translations in the Chinese sections (output of translate.py).

The table below is the reviewed list in terms_proposal.md. Replacements are regexes so a
longer correct term is not rewritten (高强度区 must not touch 高强度区域). A rule with
"needs" only applies to sections whose English original contains that phrase, for words
whose meaning depends on context (残余能量 is airbag energy in some sections).

Reads CORPUS_DIR/sections_zh.jsonl, writes CORPUS_DIR/sections_zh_unified.jsonl and
prints how often each rule fired. The raw translation file is left unchanged.
Usage: python corpus/unify_terms.py
"""

import collections
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from translate import check  # noqa: E402

DEFAULT_DIR = os.getenv("CORPUS_DIR", r"D:/project/soft/corpus")

# (pattern, replacement, English phrase required in the section or None)
RULES = [
    (r"电池组(?!件)", "电池包", None),
    (r"高压电力电缆|高压电源电缆", "高压电缆", None),
    (r"维修联锁连接器", "维修互锁连接器", None),
    (r"维修插头", "维修开关", None),
    (r"SRS\s*控制单元|辅助约束系统控制单元", "安全气囊控制单元", None),
    (r"储气式气体发生器|储存气体充气装置|储存气体充气器", "储气式充气器", None),
    (r"遥控钥匙", "钥匙遥控器", None),
    (r"(?:电缆|线缆)切割(?![器钳刀工])", "电缆切断", None),
    (r"第一响应人员", "第一响应者", None),
    (r"第二响应者|二次救援人员", "二次响应人员", None),
    (r"残余能量", "滞留能量", "stranded energy"),
    (r"热成像摄像头|热成像摄像机", "热成像仪", None),
    (r"充电口盖板|充电端口门", "充电口盖", None),
    (r"烟火式驱动器", "烟火式执行器", None),
    (r"车载充电器", "车载充电机", None),
    (r"电池电芯|电池单体", "电芯", None),
    (r"高强度区(?!域)", "高强度区域", None),
    (r"滑移小车", "滑车", None),
    # Added after the corpus expansion (second review round).
    (r"救援信息表|救援表|救援单(?!位)", "救援卡", None),
    (r"电子驻车制动器|电动驻车制动器?", "电子驻车制动", None),
    (r"高电压电池", "高压电池", None),
    (r"高压蓄电池", "高压电池", None),
]


def unify(row: dict, fired: collections.Counter) -> dict:
    english = f"{row['title_en']}\n{row['text_en']}".lower()
    out = dict(row)
    for field in ("title", "text"):
        value = row[field]
        for pattern, replacement, needs in RULES:
            if needs and needs not in english:
                continue
            value, count = re.subn(pattern, replacement, value)
            fired[f"{pattern} -> {replacement}"] += count
        out[field] = value
    return out


def main() -> int:
    dest = Path(DEFAULT_DIR)
    rows = [json.loads(line) for line in (dest / "sections_zh.jsonl").open(encoding="utf-8")]
    fired = collections.Counter()
    unified = [unify(row, fired) for row in rows]
    changed = 0
    with (dest / "sections_zh_unified.jsonl").open("w", encoding="utf-8") as handle:
        for before, after in zip(rows, unified):
            changed += before["text"] != after["text"] or before["title"] != after["title"]
            after["problems"] = check(after["text_en"], after["text"], after["title_en"], after["title"])
            handle.write(json.dumps(after, ensure_ascii=False) + "\n")
    for rule, count in fired.most_common():
        print(f"{count:4}  {rule}")
    print(f"{changed} of {len(rows)} sections changed; "
          f"{sum(not row['problems'] for row in unified)} pass the checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
