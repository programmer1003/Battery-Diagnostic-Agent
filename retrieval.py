"""Hybrid retrieval over the battery manual.

Pipeline for one query:
  1. Exact match: fault codes in the question (P3001, U0100, ...) pin the
     entries whose heading carries that code.
  2. Recall: dense (Chroma) and sparse (BM25 with jieba) search, k each, run on
     the recall query (usually the LLM rewrite) and on the original question.
  3. Rerank: a cross-encoder scores every candidate against the original
     question, since the rewrite may drop qualifiers the user cared about.
  4. Evidence gate: when nothing is pinned and the best rerank score is below
     min_score, the result is "no evidence" instead of the least-bad chunks.

Every chunk carries metadata parsed from the manual: entry_id, fault code,
risk level and section.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
from time import perf_counter
from dataclasses import dataclass, field
from typing import Callable

from langchain_core.documents import Document

FAULT_CODE = re.compile(r"(?<![A-Za-z0-9])([PBCU][0-9][0-9A-F]{3})(?![A-Za-z0-9])", re.IGNORECASE)
HEADING = re.compile(r"^\s*\u3010\s*([^\u3011\n]+?)\s*\u3011\s*(.*)$", re.MULTILINE)
SECTION = re.compile(r"^\s*(\u7b2c[\u4e00-\u9fff]{1,3}\u90e8\u5206\s*[\uff1a:].*)$", re.MULTILINE)
RISK = re.compile(r"\u98ce\u9669\u8bc4\u4f30\s*[\uff1a:]\s*(\u6781\u9ad8|\u9ad8|\u4e2d|\u4f4e)\u98ce\u9669")
RISK_LEVELS = {"\u6781\u9ad8": "critical", "\u9ad8": "high", "\u4e2d": "medium", "\u4f4e": "low"}
REWRITE_PROMPT = (
    "\u4f60\u662f\u4e00\u4e2a\u4e13\u95e8\u63d0\u53d6\u7535\u6c60\u641c\u7d22\u5173\u952e\u8bcd\u7684 AI\u3002\u8bf7\u63d0\u53d6\u6838\u5fc3\u6545\u969c\u7279\u5f81\u751f\u6210\u4e00\u4e2a\u6781\u5176\u7cbe\u7b80\u7684\u641c\u7d22\u5f15\u64ce\u68c0\u7d22\u8bcd\u3002\n"
    "\u539f\u95ee\u9898\uff1a{query}\n"
    "\u8981\u6c42\uff1a\u53ea\u8f93\u51fa\u68c0\u7d22\u8bcd\uff0c\u7edd\u5bf9\u4e0d\u8981\u5305\u542b\u5176\u4ed6\u6807\u70b9\u7b26\u53f7\u6216\u5ba2\u5957\u8bdd\u3002"
)
PUNCTUATION = re.compile(r"^[\W_]+$")

# Terms jieba would otherwise split into pieces. Kept as whole tokens so BM25
# can match "\u9ad8\u538b\u4e92\u9501" as one term instead of "\u9ad8\u538b" + "\u4e92\u9501".
DOMAIN_TERMS = (
    "\u9ad8\u538b\u4e92\u9501", "\u4e92\u9501\u56de\u8def", "\u7edd\u7f18\u7535\u963b", "\u7edd\u7f18\u76d1\u6d4b", "\u9884\u5145", "\u9884\u5145\u7535\u963b", "\u9884\u5145\u7ee7\u7535\u5668",
    "\u4e3b\u6b63\u7ee7\u7535\u5668", "\u4e3b\u8d1f\u7ee7\u7535\u5668", "\u7ee7\u7535\u5668\u7c98\u8fde", "\u83ca\u82b1\u94fe", "\u6cc4\u538b\u9600", "\u70ed\u5931\u63a7",
    "\u7535\u82af", "\u538b\u5dee", "\u6e29\u5dee", "\u5355\u4f53", "\u8fc7\u538b", "\u6b20\u538b", "\u81ea\u653e\u7535", "\u5747\u8861", "\u91c7\u6837\u7ebf",
    "\u7535\u6d41\u4f20\u611f\u5668", "\u6e29\u5ea6\u4f20\u611f\u5668", "\u51b7\u5374\u6c34\u6cf5", "\u52a0\u70ed\u819c", "\u6db2\u51b7",
    "\u5feb\u5145", "\u6162\u5145", "\u5145\u7535\u53e3", "\u5145\u7535\u6869", "\u8f66\u8f7d\u5145\u7535\u673a", "\u63e1\u624b",
    "\u7ef4\u4fee\u5f00\u5173", "\u7194\u65ad\u5668", "\u7edd\u7f18\u624b\u5957", "\u9a8c\u7535", "\u653e\u7535", "\u6c34\u6dfb", "\u78b0\u649e",
    "\u78f7\u9178\u94c1\u9502", "\u4e09\u5143\u9502", "\u6790\u9502", "\u4e0a\u7535", "\u4e0b\u9ad8\u538b", "\u9650\u529f\u7387", "\u7eed\u822a",
)

_tokenizer = None


def _jieba():
    global _tokenizer
    if _tokenizer is None:
        import jieba

        jieba.setLogLevel(logging.WARNING)
        tokenizer = jieba.Tokenizer()
        for term in DOMAIN_TERMS:
            tokenizer.add_word(term, freq=200000)
        _tokenizer = tokenizer
    return _tokenizer


def tokenize_zh(text: str) -> list[str]:
    """jieba tokens, lower-cased, with whitespace and punctuation dropped."""
    return [tok.lower() for tok in _jieba().lcut(text) if tok.strip() and not PUNCTUATION.match(tok)]


def tokenize_whitespace(text: str) -> list[str]:
    """LangChain's BM25 default. Kept only to measure the old behaviour."""
    return text.split()


def find_codes(text: str) -> list[str]:
    seen = []
    for code in FAULT_CODE.findall(text or ""):
        code = code.upper()
        if code not in seen:
            seen.append(code)
    return seen


def build_documents(chunks: list[str]) -> list[Document]:
    """Attach entry metadata to chunks that are in manual order.

    A section heading ("\u7b2c\u4e8c\u90e8\u5206\uff1a...") sits at the end of the previous entry's
    text, so it is removed from that chunk and applies to the chunks after it.
    """
    docs = []
    section = ""
    for index, chunk in enumerate(chunks):
        next_section = ""
        for match in SECTION.finditer(chunk):
            next_section = match.group(1).strip()
        content = SECTION.sub("", chunk).strip()
        heading = HEADING.search(content)
        if heading and content[: heading.start()].strip() == "":
            entry_id = heading.group(1).strip()
            # PDF extraction can glue the first bullet onto the heading line.
            title = heading.group(2).split("- ")[0].strip()
        else:
            entry_id, title = "preface", ""
        code = entry_id.upper() if FAULT_CODE.fullmatch(entry_id) else ""
        risk = RISK.search(content)
        if content:
            docs.append(
                Document(
                    page_content=content,
                    metadata={
                        "chunk_id": index,
                        "entry_id": entry_id,
                        "title": title,
                        "code": code,
                        "risk_level": RISK_LEVELS[risk.group(1)] if risk else "",
                        "section": section,
                    },
                )
            )
        if next_section:
            section = next_section
    return docs


def content_hash(docs: list[Document], embedding_name: str) -> str:
    digest = hashlib.sha256(embedding_name.encode("utf-8"))
    for doc in docs:
        digest.update(b"\x00")
        digest.update(doc.page_content.encode("utf-8"))
    return digest.hexdigest()[:16]


def build_vectorstore(docs: list[Document], embeddings, embedding_name: str, persist_dir: str | None = None):
    """Return a Chroma store for docs, reusing a persisted one with the same content hash.

    The collection name is derived from the chunk text and the embedding model,
    so a rebuilt session or a second process reads the stored vectors instead of
    re-embedding the manual.
    """
    from langchain_community.vectorstores import Chroma

    name = f"kb_{content_hash(docs, embedding_name)}"
    kwargs = {"collection_name": name, "embedding_function": embeddings, "collection_metadata": {"hnsw:space": "cosine"}}
    if persist_dir:
        os.makedirs(persist_dir, exist_ok=True)
        kwargs["persist_directory"] = persist_dir
    store = Chroma(**kwargs)
    if store._collection.count() == len(docs):
        return store, name, True
    if store._collection.count():
        store.delete_collection()
        store = Chroma(**kwargs)
    store.add_documents(docs, ids=[f"{name}_{doc.metadata['chunk_id']}" for doc in docs])
    return store, name, False


@dataclass
class RetrievalResult:
    query: str
    recall_queries: list[str]
    docs: list[Document]
    scores: list[float]
    top_score: float | None
    no_evidence: bool
    pinned_codes: list[str] = field(default_factory=list)
    missing_codes: list[str] = field(default_factory=list)
    candidates: int = 0
    metrics: dict = field(default_factory=dict, compare=False)

    def entry_ids(self) -> list[str]:
        return [doc.metadata.get("entry_id", "") for doc in self.docs]

    def to_text(self) -> str:
        """Tool output for the agent: labelled evidence or an explicit no-evidence notice."""
        notes = []
        if self.missing_codes:
            notes.append(f"\u77e5\u8bc6\u5e93\u4e2d\u6ca1\u6709\u6545\u969c\u7801 {', '.join(self.missing_codes)} \u7684\u6761\u76ee\u3002")
        if self.no_evidence:
            score = "\u65e0" if self.top_score is None else f"{self.top_score:.3f}"
            notes.append(
                f"\u672a\u68c0\u7d22\u5230\u76f8\u5173\u8bc1\u636e\uff08\u6700\u9ad8\u76f8\u5173\u5ea6 {score}\uff09\u3002"
                "\u624b\u518c\u672a\u8986\u76d6\u8be5\u95ee\u9898\uff0c\u8bf7\u5982\u5b9e\u544a\u77e5\u7528\u6237\u65e0\u6cd5\u4f9d\u636e\u624b\u518c\u56de\u7b54\uff0c\u4e0d\u8981\u7f16\u9020\u6b65\u9aa4\u6216\u53c2\u6570\u3002"
            )
            return "\n".join(notes)
        blocks = []
        for doc, score in zip(self.docs, self.scores):
            meta = doc.metadata
            label = [f"\u6765\u6e90: {meta.get('entry_id', '')}"]
            if meta.get("section"):
                label.append(meta["section"])
            if meta.get("risk_level"):
                label.append(f"\u98ce\u9669: {meta['risk_level']}")
            label.append(f"\u76f8\u5173\u5ea6: {score:.3f}")
            blocks.append(f"[{' | '.join(label)}]\n{doc.page_content}")
        return "\n\n".join(notes + blocks)


class HybridRetriever:
    def __init__(
        self,
        docs: list[Document],
        vectorstore=None,
        reranker=None,
        tokenizer: Callable[[str], list[str]] = tokenize_zh,
        k: int | None = None,
        top_k: int | None = None,
        min_score: float | None = None,
        code_match: bool = True,
        rerank_on: str = "original",
    ):
        from langchain_community.retrievers import BM25Retriever

        self.docs = docs
        self.k = k or int(os.getenv("RETRIEVAL_K", "5"))
        self.top_k = top_k or int(os.getenv("RETRIEVAL_TOP_K", "3"))
        self.min_score = float(os.getenv("RERANK_MIN_SCORE", "0")) if min_score is None else min_score
        self.code_match = code_match
        self.rerank_on = rerank_on
        self.reranker = reranker
        self.vectorstore = vectorstore
        self.bm25 = BM25Retriever.from_documents(docs, preprocess_func=tokenizer, k=self.k)
        self.by_code: dict[str, list[Document]] = {}
        self.by_entry: dict[str, list[Document]] = {}
        for doc in docs:
            if doc.metadata.get("code"):
                self.by_code.setdefault(doc.metadata["code"], []).append(doc)
            self.by_entry.setdefault(doc.metadata.get("entry_id", ""), []).append(doc)

    def entry(self, entry_id: str) -> list[Document]:
        return self.by_entry.get(entry_id, [])

    def _recall(self, query: str, metrics: dict) -> list[Document]:
        found = []
        if self.vectorstore is not None:
            started = perf_counter()
            found += self.vectorstore.similarity_search(query, k=self.k)
            metrics['dense_recall_ms'] += (perf_counter() - started) * 1000
            metrics['dense_count'] += len(found)
        started = perf_counter()
        sparse = self.bm25.invoke(query)
        metrics['bm25_recall_ms'] += (perf_counter() - started) * 1000
        metrics['bm25_count'] += len(sparse)
        found += sparse
        return found

    def retrieve(self, query: str, recall_query: str | None = None,
                 pin_entries: list[str] | None = None, rerank_query: str | None = None) -> RetrievalResult:
        """pin_entries: entry ids found by other evidence (e.g. the Data Analyst).
        rerank_query: overrides what the reranker and the evidence gate score against,
        e.g. a follow-up question resolved with the conversation history."""
        # 每次检索独立计时，不在共享的 Retriever 实例上缓存本轮统计。
        started = perf_counter()
        recall_queries = [q for q in dict.fromkeys([recall_query or "", query]) if q.strip()]
        metrics = dict(dense_recall_ms=0., bm25_recall_ms=0., rerank_ms=0., dense_count=0,
                       bm25_count=0, rerank_count=0, rewritten=len(recall_queries) > 1)

        pinned, missing = [], []
        # Only codes the user typed are pinned; a rewrite could invent one.
        codes = find_codes(query) if self.code_match else []
        for code in codes:
            if code in self.by_code:
                pinned += self.by_code[code]
            else:
                missing.append(code)
        code_pinned = len(pinned)
        for entry_id in pin_entries or []:
            pinned += [doc for doc in self.entry(entry_id) if doc not in pinned]
        # Entries from other evidence are added on top of top_k so they never push out
        # the best-ranked manual chunks for the question itself.
        extra_pins = len(pinned) - code_pinned

        metrics.update(code_match_ms=(perf_counter() - started)*1000, has_code=bool(codes), code_hit=bool(code_pinned))
        recalled = [d for q in recall_queries for d in self._recall(q, metrics)]
        merge_started = perf_counter()
        candidates, seen = [], set()
        for doc in pinned + recalled:
            key = doc.metadata.get("chunk_id", doc.page_content)
            if key not in seen:
                seen.add(key)
                candidates.append(doc)
        gate_started = perf_counter()
        metrics['merge_ms'] = (gate_started - merge_started) * 1000

        def finish(result):
            now = perf_counter()
            metrics.update(candidate_count=len(candidates), returned_count=len(result.docs),
                           no_evidence=result.no_evidence, top_score=result.top_score,
                           evidence_gate_ms=(now-gate_started)*1000, retrieval_total_ms=(now-started)*1000)
            result.metrics = {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()}
            return result

        if not candidates:
            return finish(RetrievalResult(query, recall_queries, [], [], None, True, [], missing, 0))

        if self.reranker is None:
            scored = [(doc, 1.0) for doc in candidates]
        else:
            rerank_started = perf_counter()
            if rerank_query is None:
                rerank_query = query if self.rerank_on == "original" else recall_queries[0]
            scores = self.reranker.predict([[rerank_query, doc.page_content] for doc in candidates])
            scored = sorted(zip(candidates, (float(s) for s in scores)), key=lambda pair: pair[1], reverse=True)
            metrics.update(rerank_ms=(perf_counter()-rerank_started)*1000, rerank_count=len(candidates))

        gate_started = perf_counter()
        top_score = scored[0][1]
        pinned_keys = {doc.metadata.get("chunk_id") for doc in pinned}
        if not pinned and top_score < self.min_score:
            return finish(RetrievalResult(query, recall_queries, [], [], top_score, True, [], missing, len(candidates)))

        # The gate decides whether there is any evidence at all. Once the best chunk
        # clears it, supporting chunks fill up to top_k in rerank order: a case study
        # often scores lower than its fault entry but is still useful. Pinned entries
        # always survive.
        keep = [pair for pair in scored if pair[0].metadata.get("chunk_id") in pinned_keys]
        for pair in scored:
            if len(keep) >= max(self.top_k, code_pinned) + extra_pins:
                break
            if pair[0].metadata.get("chunk_id") not in pinned_keys:
                keep.append(pair)
        keep.sort(key=lambda pair: pair[1], reverse=True)
        return finish(RetrievalResult(
            query,
            recall_queries,
            [doc for doc, _ in keep],
            [score for _, score in keep],
            top_score,
            False,
            [c for c in codes if c not in missing],
            missing,
            len(candidates),
        ))

    def invoke(self, query: str) -> list[Document]:
        return self.retrieve(query).docs
