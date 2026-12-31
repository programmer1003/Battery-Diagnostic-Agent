"""Retrieval pipeline tests. No model is loaded: the reranker is a stub and
dense search is off, so these check the deterministic logic only."""

import ast
import unittest
from pathlib import Path

from chunking import split_by_entry
from retrieval import HybridRetriever, RetrievalResult, build_documents, find_codes, tokenize_zh

ROOT = Path(__file__).parents[1]
SOURCE = (ROOT / "api_main.py").read_text(encoding="utf-8")
FULL = (ROOT / "Battery_RAG" / "battery_manual_full.txt").read_text(encoding="utf-8")
DOCS = build_documents(split_by_entry(FULL, max_chars=800))


class KeywordReranker:
    """Scores a chunk by the share of question tokens it contains."""

    def predict(self, pairs):
        scores = []
        for query, text in pairs:
            tokens = set(tokenize_zh(query))
            scores.append(sum(tok in text.lower() for tok in tokens) / max(len(tokens), 1))
        return scores


def retriever(**kwargs):
    return HybridRetriever(DOCS, vectorstore=None, reranker=KeywordReranker(), k=5, top_k=3, **kwargs)


class MetadataTests(unittest.TestCase):
    def test_entries_carry_code_risk_and_section(self):
        by_entry = {d.metadata["entry_id"]: d.metadata for d in DOCS}
        self.assertEqual(by_entry["P3001"]["code"], "P3001")
        self.assertEqual(by_entry["P3001"]["risk_level"], "high")
        self.assertTrue(by_entry["P3001"]["section"].startswith("\u7b2c\u4e00\u90e8\u5206"))
        self.assertEqual(by_entry["P3A07"]["risk_level"], "critical")
        self.assertTrue(by_entry["U0100"]["section"].startswith("\u7b2c\u56db\u90e8\u5206"))
        self.assertEqual(by_entry["S03"]["code"], "")
        self.assertEqual(DOCS[0].metadata["entry_id"], "preface")

    def test_section_heading_is_moved_out_of_the_previous_entry(self):
        last_in_part_one = next(d for d in DOCS if d.metadata["entry_id"] == "P3007")
        self.assertNotIn("\u7b2c\u4e8c\u90e8\u5206", last_in_part_one.page_content)

    def test_find_codes(self):
        self.assertEqual(find_codes("\u4f34\u968f p3001 \u548cU0100\uff0cP3A11"), ["P3001", "U0100", "P3A11"])
        self.assertEqual(find_codes("88Hz 100V SOC"), [])


class TokenizerTests(unittest.TestCase):
    def test_domain_terms_stay_whole(self):
        tokens = tokenize_zh("\u9ad8\u538b\u4e92\u9501\u6545\u969c\uff0c\u83ca\u82b1\u94fe\u901a\u4fe1\u5f02\u5e38")
        self.assertIn("\u9ad8\u538b\u4e92\u9501", tokens)
        self.assertIn("\u83ca\u82b1\u94fe", tokens)
        self.assertNotIn("\uff0c", tokens)

    def test_chinese_bm25_finds_entry_without_spaces(self):
        result = retriever(min_score=0).retrieve("\u7edd\u7f18\u7535\u963b\u8fc7\u4f4e\u600e\u4e48\u5904\u7406")
        self.assertIn("P3002", result.entry_ids())


class CodeMatchTests(unittest.TestCase):
    def test_fault_code_pins_its_entry(self):
        result = retriever(min_score=0.99).retrieve("U0100 \u662f\u4ec0\u4e48")
        self.assertFalse(result.no_evidence)
        self.assertIn("U0100", result.entry_ids())
        self.assertEqual(result.pinned_codes, ["U0100"])

    def test_all_requested_codes_are_returned(self):
        result = retriever(min_score=0).retrieve("P3001\u3001P3003\u3001U0100 \u98ce\u9669\u7b49\u7ea7")
        self.assertTrue({"P3001", "P3003", "U0100"} <= set(result.entry_ids()))

    def test_unknown_code_is_reported(self):
        result = retriever(min_score=0.99).retrieve("\u6545\u969c\u7801 P3999 \u662f\u4ec0\u4e48\u610f\u601d")
        self.assertEqual(result.missing_codes, ["P3999"])
        self.assertTrue(result.no_evidence)
        self.assertIn("P3999", result.to_text())

    def test_codes_in_the_rewrite_are_not_pinned(self):
        result = retriever(min_score=0).retrieve("\u5145\u7535\u53e3\u53d1\u70ed", recall_query="P3001 \u5145\u7535\u53e3")
        self.assertEqual(result.pinned_codes, [])


class EvidenceGateTests(unittest.TestCase):
    def test_low_score_returns_no_evidence(self):
        result = retriever(min_score=0.99).retrieve("\u6c22\u71c3\u6599\u7535\u5806\u819c\u7535\u6781\u8001\u5316")
        self.assertTrue(result.no_evidence)
        self.assertEqual(result.docs, [])
        self.assertIn("\u672a\u68c0\u7d22\u5230\u76f8\u5173\u8bc1\u636e", result.to_text())

    def test_evidence_text_is_labelled_with_source(self):
        result = retriever(min_score=0).retrieve("\u7edd\u7f18\u7535\u963b\u8fc7\u4f4e")
        self.assertIn("\u6765\u6e90: P3002", result.to_text())

    def test_rerank_uses_original_question(self):
        seen = []

        class Recording(KeywordReranker):
            def predict(self, pairs):
                seen.extend(query for query, _ in pairs)
                return super().predict(pairs)

        r = HybridRetriever(DOCS, reranker=Recording(), k=5, top_k=3, min_score=0)
        r.retrieve("\u6d17\u8f66\u540e\u8f66\u5f00\u4e0d\u4e86", recall_query="\u7edd\u7f18\u7535\u963b \u6d17\u8f66")
        self.assertEqual(set(seen), {"\u6d17\u8f66\u540e\u8f66\u5f00\u4e0d\u4e86"})


class VectorStoreReuseTests(unittest.TestCase):
    def test_same_content_reuses_persisted_collection(self):
        import tempfile

        from langchain_core.embeddings import DeterministicFakeEmbedding

        from retrieval import build_vectorstore

        docs = DOCS[:5]
        embeddings = DeterministicFakeEmbedding(size=16)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            _, first_name, first_reused = build_vectorstore(docs, embeddings, "fake", folder)
            store, second_name, second_reused = build_vectorstore(docs, embeddings, "fake", folder)
            _, other_name, _ = build_vectorstore(DOCS[:4], embeddings, "fake", folder)
            self.assertEqual(first_name, second_name)
            self.assertFalse(first_reused)
            self.assertTrue(second_reused)
            self.assertNotEqual(first_name, other_name)
            hit = store.similarity_search(docs[2].page_content, k=1)[0]
            self.assertEqual(hit.metadata["entry_id"], docs[2].metadata["entry_id"])


class ApiWiringTests(unittest.TestCase):
    def test_api_uses_shared_retriever_module(self):
        self.assertIn("from retrieval import", SOURCE)
        self.assertIn("HybridRetriever(docs, vectorstore=store, reranker=services.reranker)", SOURCE)
        self.assertNotIn("BM25Retriever.from_texts", SOURCE)

    def test_diagnose_returns_agent_and_probe_contexts(self):
        self.assertIn('"contexts": turn_contexts(state)', SOURCE)
        self.assertIn('"probe_contexts": probe_contexts', SOURCE)
        # Verify behaviour instead of requiring a one-line chained expression.
        from unittest.mock import Mock, patch
        import api_main as api
        from observability.request_context import Run, current

        workflow = Mock()
        workflow.get_state.return_value.values = {'messages': ['prior'], 'final_answer': 'ok'}
        workflow.stream.return_value = []
        workflow.retriever.retrieve.return_value = retriever().retrieve('P3001')
        run = Run('/diagnose')
        token = current.set(run)
        try:
            with patch.object(api, 'held_conversation_lock'), patch.object(api, 'persist_conversation'), \
                    patch.object(api, 'ENABLE_EVAL_PROBE', True):
                result = api.run_diagnosis(workflow, 's', 'c', 'P3001', include_probe=True)
                regular = api.run_diagnosis(workflow, 's', 'c', 'P3001')
        finally:
            current.reset(token)
        workflow.retriever.retrieve.assert_called_once_with('P3001')
        self.assertEqual(result['probe_contexts'], [d.page_content for d in workflow.retriever.retrieve.return_value.docs])
        self.assertEqual(regular['probe_contexts'], [])
        self.assertEqual(len(run.spans), 1)
        self.assertTrue(run.spans[0]['attributes']['probe'])

    def test_api_is_syntax_valid(self):
        ast.parse(SOURCE)


if __name__ == "__main__":
    unittest.main()
