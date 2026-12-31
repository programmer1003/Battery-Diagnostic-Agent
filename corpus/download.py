"""Download the public documents listed in corpus/sources.json.

PDFs are stored outside the repository (CORPUS_DIR, default D:/project/soft/corpus/raw)
because they remain under their publishers' terms. A manifest with size and
SHA256 is written next to them so a later run can detect changed files.

Usage: python corpus/download.py [--dest DIR] [--only ID ...]
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
DEFAULT_DEST = os.getenv("CORPUS_DIR", r"D:/project/soft/corpus") + "/raw"
HEADERS = {"User-Agent": "Battery-Diagnostic-Agent corpus fetch (research use)"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url: str, target: Path, retries: int = 3) -> None:
    partial = target.with_suffix(".part")
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, headers=HEADERS, stream=True, timeout=60) as response:
                response.raise_for_status()
                with partial.open("wb") as handle:
                    for block in response.iter_content(1 << 16):
                        handle.write(block)
            with partial.open("rb") as handle:
                if handle.read(5) != b"%PDF-":
                    raise ValueError("response is not a PDF")
            partial.replace(target)
            return
        except Exception:
            partial.unlink(missing_ok=True)
            if attempt == retries:
                raise
            time.sleep(2 * attempt)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", default=DEFAULT_DEST)
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()

    sources = json.loads((HERE / "sources.json").read_text(encoding="utf-8"))["documents"]
    if args.only:
        sources = [doc for doc in sources if doc["id"] in args.only]
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    manifest, failed = [], []
    for doc in sources:
        target = dest / f"{doc['id']}.pdf"
        try:
            if not target.exists():
                fetch(doc["url"], target)
                status = "downloaded"
            else:
                status = "cached"
            manifest.append({"id": doc["id"], "file": target.name, "bytes": target.stat().st_size,
                             "sha256": sha256(target)})
            print(f"{status:10} {target.stat().st_size / 1024:9.1f} KB  {doc['id']}")
        except Exception as exc:
            failed.append(doc["id"])
            print(f"{'FAILED':10} {'':12}  {doc['id']}: {exc}")

    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    total = sum(item["bytes"] for item in manifest)
    print(f"{len(manifest)} files, {total / 1024 / 1024:.1f} MB, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
