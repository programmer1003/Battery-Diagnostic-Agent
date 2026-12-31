"""Turn the downloaded public PDFs into retrieval chunks.

Reads corpus/sources.json and the PDFs fetched by corpus/download.py, and writes
one JSON line per chunk to CORPUS_DIR/chunks.jsonl plus a stats file.

Steps per document:
  1. Extract text lines with font size and weight (PyMuPDF).
  2. Drop running headers and footers: short lines that repeat on many pages,
     and table-of-contents chunks.
  3. Mark headings: short lines set clearly larger than the body font.
  4. Group lines into sections under the nearest heading, then split long
     sections. Every chunk starts with the vehicle and section title so it
     still makes sense on its own.

Usage: python corpus/ingest.py [--dest DIR] [--max-chars N] [--sections]
"""

import argparse
import collections
import json
import os
import re
import sys
from pathlib import Path

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

HERE = Path(__file__).resolve().parent
DEFAULT_DIR = os.getenv("CORPUS_DIR", r"D:/project/soft/corpus")
# Downloaded but not indexed, with the reason recorded in chunks_stats.json.
SKIP = {
    "hyundai-ioniq5-2025-erg": "image-only PDF, no text layer (OCR out of scope)",
    "polestar-2-2021-2025-erg": "image-only PDF, no text layer (OCR out of scope)",
    "polestar-3-2024-2026-erg": "image-only PDF, no text layer (OCR out of scope)",
    "audi-q6-etron-2026-erg": "near-duplicate of audi-2025-erg (95% of sentences identical)",
    "nfpa-ev-training-3": "project report: budget, ad placements and a 100-page media coverage appendix",
}
# Table-of-contents pages: many "Page N" references or dotted leaders.
TOC_LINE = re.compile(r"Page \d+|\.{5,}")
MIN_SECTION_CHARS = 80
HEADING_MAX_CHARS = 90
SEPARATORS = ["\n\n", "\n", ". ", "; ", ", ", " ", ""]


def normalise(line: str) -> str:
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", line)).strip().lower()


def read_lines(path: Path) -> list[dict]:
    lines = []
    with pymupdf.open(path) as pdf:
        for page_no, page in enumerate(pdf, start=1):
            # Some guides print the same text twice at one position (e.g. a white layer
            # under a black one); keep the first span at each position.
            placed = set()
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    spans = []
                    for span in line["spans"]:
                        if not span["text"].strip():
                            continue
                        key = (round(span["bbox"][0]), round(span["bbox"][1]), span["text"].strip())
                        if key in placed:
                            continue
                        placed.add(key)
                        spans.append(span)
                    if not spans:
                        continue
                    text = re.sub(r"\s+", " ", "".join(s["text"] for s in spans)).strip()
                    # Soft hyphen used for line-end hyphenation in some guides.
                    text = text.replace("\u00ad", "")
                    lines.append({"page": page_no, "text": text,
                                  "size": round(max(s["size"] for s in spans), 1),
                                  "bold": any(s["flags"] & 16 for s in spans)})
    return lines


def drop_running_lines(lines: list[dict]) -> list[dict]:
    pages = {line["page"] for line in lines}
    if len(pages) < 4:
        return lines
    seen = collections.defaultdict(set)
    for line in lines:
        if len(line["text"]) <= 80:
            seen[normalise(line["text"])].add(line["page"])
    running = {key for key, on in seen.items() if len(on) >= max(3, 0.4 * len(pages))}
    return [line for line in lines if normalise(line["text"]) not in running]


def body_size(lines: list[dict]) -> float:
    weight = collections.Counter()
    for line in lines:
        weight[line["size"]] += len(line["text"])
    return weight.most_common(1)[0][0]


def is_heading(line: dict, body: float) -> bool:
    text = line["text"]
    if len(text) > HEADING_MAX_CHARS or len(text) < 3 or not re.search(r"[A-Za-z]", text):
        return False
    if text.endswith((".", ",", ";", ":")) and not re.match(r"^\d+(\.\d+)*\.?\s", text):
        return False
    return line["size"] >= body * 1.08 or (line["bold"] and line["size"] > body)


def sections(lines: list[dict], body: float) -> list[dict]:
    out, current = [], None
    for line in lines:
        if is_heading(line, body):
            # Consecutive heading lines are one wrapped title.
            if current and not current["body"] and current["title_lines"] < 3:
                current["title"] += " " + line["text"]
                current["title_lines"] += 1
                continue
            current = {"title": line["text"], "title_lines": 1, "page": line["page"],
                       "last_page": line["page"], "body": []}
            out.append(current)
            continue
        if current is None:
            current = {"title": "", "title_lines": 0, "page": line["page"], "last_page": line["page"], "body": []}
            out.append(current)
        current["body"].append(line["text"])
        current["last_page"] = line["page"]
    return out


def join_lines(lines: list[str]) -> str:
    text = ""
    for line in lines:
        if not text:
            text = line
        elif text.endswith("-") and line[:1].islower():
            text = text[:-1] + line
        elif re.match(r"^(\d+\.|[-\u2022\u25cf])\s*", line) or text.endswith((".", ":", "!", "?")):
            text += "\n" + line
        else:
            text += " " + line
    return text


def merge_small(secs: list[dict]) -> list[dict]:
    """Fold sections with almost no body text into the next one, keeping both titles."""
    merged, carry = [], None
    for sec in secs:
        sec = dict(sec, text=join_lines(sec["body"]))
        if carry:
            sec["title"] = " / ".join(t for t in (carry["title"], sec["title"]) if t)
            sec["text"] = (carry["text"] + "\n" + sec["text"]).strip()
            sec["page"] = carry["page"]
            carry = None
        if len(sec["text"]) < MIN_SECTION_CHARS:
            carry = sec
            continue
        merged.append(sec)
    if carry and merged:
        merged[-1]["text"] += "\n" + carry["title"] + "\n" + carry["text"]
    elif carry:
        merged.append(carry)
    return merged


def document_label(doc: dict) -> str:
    model = doc["model"] if doc["model"] not in ("generic", "multiple", "unverified") else ""
    years = doc["years"] if doc["years"] != "unknown" else ""
    return " ".join(part for part in (doc["maker"], model, years) if part)


def document_sections(doc: dict, path: Path) -> list[dict]:
    """Whole sections of one document in reading order, table-of-contents pages removed."""
    lines = drop_running_lines(read_lines(path))
    out = []
    for index, sec in enumerate(merge_small(sections(lines, body_size(lines))), start=1):
        if len(TOC_LINE.findall(sec["text"])) >= 4:
            continue
        out.append({"section_id": f"{doc['id']}:s{index:03d}", "doc_id": doc["id"],
                    "label": document_label(doc), "title": re.sub(r"\s+", " ", sec["title"]).strip(),
                    "page": sec["page"], "last_page": sec["last_page"], "text": sec["text"]})
    return out


def chunk_document(doc: dict, path: Path, max_chars: int) -> list[dict]:
    lines = drop_running_lines(read_lines(path))
    body = body_size(lines)
    splitter = RecursiveCharacterTextSplitter(chunk_size=max_chars, chunk_overlap=0, separators=SEPARATORS)
    label = document_label(doc)
    chunks, used = [], collections.Counter()
    for sec in merge_small(sections(lines, body)):
        title = re.sub(r"\s+", " ", sec["title"]).strip()
        header = f"[{label}] {title}".strip() if title else f"[{label}]"
        for piece in splitter.split_text(sec["text"]):
            if len(TOC_LINE.findall(piece)) >= 4:
                continue
            base = f"{doc['id']}:p{sec['page']}"
            used[base] += 1
            entry_id = base if used[base] == 1 else f"{base}-{used[base]}"
            chunks.append({
                "text": f"{header}\n{piece}",
                "metadata": {"entry_id": entry_id, "doc_id": doc["id"], "title": title, "page": sec["page"],
                             "last_page": sec["last_page"], "maker": doc["maker"], "model": doc["model"],
                             "years": doc["years"], "doc_type": doc["doc_type"], "chemistry": doc["chemistry"],
                             "language": doc["language"], "publisher": doc["publisher"], "source": "public"},
            })
    return chunks


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", default=DEFAULT_DIR)
    parser.add_argument("--max-chars", type=int, default=int(os.getenv("CORPUS_MAX_CHARS", "1200")))
    parser.add_argument("--sections", action="store_true",
                        help="write whole English sections to sections_en.jsonl (input for translate.py)")
    args = parser.parse_args()
    dest = Path(args.dest)
    sources = json.loads((HERE / "sources.json").read_text(encoding="utf-8"))["documents"]

    if args.sections:
        count = 0
        with (dest / "sections_en.jsonl").open("w", encoding="utf-8") as handle:
            for doc in sources:
                path = dest / "raw" / f"{doc['id']}.pdf"
                if doc["id"] in SKIP or not path.exists():
                    continue
                for sec in document_sections(doc, path):
                    handle.write(json.dumps(sec, ensure_ascii=False) + "\n")
                    count += 1
        print(f"{count} sections -> {dest / 'sections_en.jsonl'}")
        return 0

    all_chunks, stats = [], []
    for doc in sources:
        path = dest / "raw" / f"{doc['id']}.pdf"
        if doc["id"] in SKIP:
            stats.append({"id": doc["id"], "skipped": SKIP[doc["id"]]})
            continue
        if not path.exists():
            print(f"missing {path}; run corpus/download.py first", file=sys.stderr)
            return 1
        chunks = chunk_document(doc, path, args.max_chars)
        sizes = [len(c["text"]) for c in chunks]
        stats.append({"id": doc["id"], "chunks": len(chunks), "chars": sum(sizes),
                      "sections": len({c["metadata"]["title"] for c in chunks}),
                      "max_chunk": max(sizes) if sizes else 0})
        all_chunks.extend(chunks)

    with (dest / "chunks.jsonl").open("w", encoding="utf-8") as handle:
        for chunk in all_chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    (dest / "chunks_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    for row in stats:
        print(row)
    sizes = sorted(len(c["text"]) for c in all_chunks)
    print(f"{len(all_chunks)} chunks, {sum(sizes)} chars, median {sizes[len(sizes)//2]}, "
          f"p90 {sizes[int(len(sizes)*0.9)]}, under 200: {sum(s < 200 for s in sizes)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
