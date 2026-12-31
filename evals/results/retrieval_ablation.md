# Retrieval ablation (single-agent graph)

Same code, same 40-question golden set, same 45-entry demo manual, same LLM (deepseek-chat).
Only `EMBEDDING_MODEL` and `CHUNK_STRATEGY` change between runs. Ragas judge: deepseek-chat.

| metric | A: MiniLM + 300/50 | B: bge-m3 + 300/50 | C: bge-m3 + per-entry | D: C + RAG round 2 |
|---|---|---|---|---|
| Context Recall | 0.426 | 0.773 | 0.947 | **0.974** |
| Faithfulness | 0.402 | 0.602 | 0.657 | **0.784** |
| fault-code hit (agent evidence) | 0.600 | 0.833 | 0.933 | **0.967** |
| fault-code hit (single raw-query retrieval) | 0.567 | 0.733 | 0.900 | **0.967** |
| refusal rate (2 unanswerable questions) | 0.5 | 0.5 | 0.5 | **1.0** |
| avg graph latency (s) | 11.58 | 8.47 | 8.42 | **6.80** |
| p50 graph latency (s) | 9.59 | 6.78 | 7.48 | **6.51** |
| avg tokens / question | 4425 | 4462 | 3226 | **2945** |
| avg reviewer retries | 0.15 | 0.18 | 0.05 | 0 |
| build_agent (s, CPU) | 5.9 | 43.5 | 45.9 | 0.8 (vectors reused) |

Chunks: A/B 54 recursive chunks, C/D 46 entry chunks.
Raw results: `kb45_minilm_recursive.*`, `kb45_bgem3_recursive.*`, `kb45_bgem3_entry.*`, `kb45_bgem3_entry_rag2.*`.

Notes
- Context Recall and Faithfulness are judged on the tool outputs the agent actually read in that turn.
- Unanswerable questions are excluded from Recall/Faithfulness and counted only in the refusal rate.
- `data_analysis` (1 question) scores 0 recall in all runs: TF-GDC returns only a reconstruction error,
  so the agent cannot map it to a specific fault. To be addressed by the Data Analyst agent in phase 2.
- 40 questions over one demo manual; treat differences of a few points as noise.

## Run D: what changed (RAG round 2, `retrieval.py`)

1. BM25 tokenizes Chinese with jieba plus a battery term list (高压互锁, 绝缘电阻, 预充, 菊花链, 泄压阀, ...).
   Before, LangChain's BM25 split on spaces, so Chinese text was a few huge tokens.
2. Recall runs on both the LLM rewrite and the original question; the cross-encoder reranks against the original question.
3. Evidence gate: if the best rerank score is below `RERANK_MIN_SCORE` (0.7) and no fault code was matched,
   the tool returns an explicit "no relevant evidence" message instead of the least-bad chunks.
   The agent and reviewer prompts now say a refusal is the correct answer in that case.
4. Chunk metadata (entry id, fault code, risk level, section). A fault code typed by the user pins its entry;
   an unknown code (P3999) is reported as missing. Tool output is labelled with source entry, risk and score.
5. Chroma is persisted under `CHROMA_PERSIST_DIR` and reused by a hash of chunk text plus embedding model,
   so `build_agent` drops from about 46 s to 0.8 s when the manual has not changed.

Run D used the in-memory checkpointer: `PostgresSaver` rejected the SQLAlchemy-style
`postgresql+psycopg://` URL and fell back. Fixed afterwards (`psycopg_conninfo`); single-turn eval metrics do not depend on it.
The run process died during Ragas scoring at 18/38; scoring resumed from the checkpoint with `--rescore`.

## Retrieval-only eval (`evals/retrieval_eval.py`, no agent)

37 answerable questions with `gold_entries` labels (data_analysis excluded), plus 12 no-evidence questions:
the 2 unanswerable golden questions and 10 out-of-scope questions in `evals/retrieval_negatives.jsonl`
(used only here, to calibrate the gate). Rewrites are cached so every config sees the same rewrite.

| config | change | hit@3 | recall@3 | MRR | false refusal | no-evidence refusal (12) |
|---|---|---|---|---|---|---|
| R0 | old pipeline: whitespace BM25, rewrite-only recall and rerank | 1.0 | 0.982 | 1.0 | 0 | 0 |
| R1 | + jieba BM25 | 1.0 | 0.982 | 1.0 | 0 | 0 |
| R2 | + recall on rewrite and question, rerank on question | 1.0 | 0.968 | 1.0 | 0 | 0 |
| R3 | + score gate 0.7 | 1.0 | 0.968 | 1.0 | 0 | 0.917 |
| R4 | + fault-code exact match | 1.0 | 0.977 | 1.0 | 0 | 0.917 |

BM25 alone (no dense search, no rerank), 37 answerable questions:

| tokenizer | query | hit@1 | hit@5 |
|---|---|---|---|
| whitespace (old) | question | 0.135 | 0.189 |
| whitespace (old) | rewrite | 0.081 | 0.162 |
| jieba + domain terms | question | 0.892 | 1.0 |
| jieba + domain terms | rewrite | 0.892 | 1.0 |

Reading these numbers honestly
- With bge-m3 and the reranker, top-3 hit was already 1.0 on this set, so jieba barely moves the full
  pipeline; it matters for the sparse branch (BM25 hit@5 0.19 to 1.0) and for robustness when dense search misses.
- The main end-to-end gains in D come from the evidence gate (refusal 0.5 to 1.0) and from labelled,
  shorter evidence (Faithfulness 0.657 to 0.784, tokens 3226 to 2945).
- Gate calibration: lowest answerable top score 0.635 (data_analysis, excluded) then 0.857; out-of-scope
  scores were 0.001 to 0.63, one outlier at 0.93 (battery recycling qualification, which the reranker
  matches to the S01 personnel-qualification entry). 0.7 sits in the gap.
- Small demo set (45 entries, 40 questions). Differences of a few points are noise.
