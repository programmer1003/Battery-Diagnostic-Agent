"""Split manual text into retrieval chunks.

Two strategies, selected with CHUNK_STRATEGY:
  recursive  fixed-size windows (CHUNK_SIZE / CHUNK_OVERLAP) on Chinese
             paragraph, line and sentence boundaries.
  entry      one chunk per manual entry. An entry starts with a heading such
             as "【P3001】...". Long entries are split further and every piece
             keeps the entry heading, so a fault code never loses its context.
             Falls back to recursive when the text has no entry headings.
"""

import os
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

DEFAULT_CHUNK_SIZE = 300
DEFAULT_CHUNK_OVERLAP = 50
DEFAULT_ENTRY_MAX_CHARS = 800
SEPARATORS = ["\n\n", "\n", "\u3002", "\uff1b", "\uff0c", " ", ""]
# PDF extraction may put spaces around the brackets, so allow them.
ENTRY_HEADING = re.compile(r"^\s*\u3010[^\u3011\n]+\u3011.*$", re.MULTILINE)


def _recursive(text: str, size: int, overlap: int) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap, separators=SEPARATORS)
    return [chunk for chunk in splitter.split_text(text) if chunk.strip()]


def split_by_entry(text: str, max_chars: int = DEFAULT_ENTRY_MAX_CHARS) -> list[str]:
    starts = [m.start() for m in ENTRY_HEADING.finditer(text)]
    if not starts:
        return []
    chunks = []
    preface = text[: starts[0]].strip()
    if preface:
        chunks.extend(_recursive(preface, max_chars, 0))
    for begin, end in zip(starts, starts[1:] + [len(text)]):
        entry = text[begin:end].strip()
        if len(entry) <= max_chars:
            chunks.append(entry)
            continue
        heading, _, body = entry.partition("\n")
        heading = heading.strip()
        for piece in _recursive(body, max_chars - len(heading) - 1, 0):
            chunks.append(f"{heading}\n{piece}")
    return chunks


def split_manual_text(
    text: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    strategy: str | None = None,
) -> list[str]:
    strategy = (strategy or os.getenv("CHUNK_STRATEGY", "recursive")).lower()
    if strategy == "entry":
        max_chars = int(os.getenv("ENTRY_MAX_CHARS", DEFAULT_ENTRY_MAX_CHARS))
        chunks = split_by_entry(text, max_chars)
        if chunks:
            return chunks
    size = chunk_size or int(os.getenv("CHUNK_SIZE", DEFAULT_CHUNK_SIZE))
    overlap = chunk_overlap if chunk_overlap is not None else int(os.getenv("CHUNK_OVERLAP", DEFAULT_CHUNK_OVERLAP))
    return _recursive(text, size, overlap)