# Multi-agent vs single-agent (Run E vs Run D)

Same 40-question golden set, same 45-entry demo manual, same retrieval stack
(bge-m3 per-entry chunks, jieba BM25, BGE-Reranker, 0.7 evidence gate), same LLM
and Ragas judge (deepseek-chat). Run E is the first run with every dependency
real: `/health` reported Redis, PostgreSQL and the PostgresSaver checkpointer ok.

| metric | D: single agent | E: multi-agent |
|---|---|---|
| Context Recall | 0.974 | **1.000** |
| Faithfulness | 0.784 | **0.955** |
| fault-code hit (agent evidence) | 0.967 | **1.000** |
| fault-code hit (single raw-query retrieval) | 0.967 | 0.967 |
| refusal rate (2 unanswerable) | 1.0 | 1.0 |
| data_analysis recall (1 question) | 0 | **1.0** |
| avg graph latency (s) | 6.80 | 6.95 |
| p50 graph latency (s) | 6.51 | 6.61 |
| avg tokens / question | 2945 | 3433 |
| questions with a reviewer retry | 0 | 4 / 40 |
| checkpointer | in-memory (run D) | PostgresSaver |

Agent time per question (avg): planner 0.95 s, retrieval 3.1 s, diagnosis 2.25 s,
reviewer 0.59 s; data analyst and safety are rule-based and take milliseconds.

## Where the gains come from

- Faithfulness: the Diagnosis Agent only sees a structured evidence bundle
  (data report, labelled manual entries, required safety entries) and must cite
  an entry id per claim. The Reviewer rejects invented fault codes and missing
  citations by rule before the LLM review.
- data_analysis: the Data Analyst maps the CSV to manual entries
  (P3102 under-voltage, P3201 over-temperature, suspected thermal runaway) and
  those entries are pinned into retrieval. The old tool only returned one MSE.
- Cost: about +490 tokens per question (+17%) for the planner and reviewer
  JSON calls, latency +0.15 s on average; the planner replaces the separate
  query-rewrite call.

## Fixes found during this run

A first attempt (answers recorded, Ragas stopped by an API balance error) had
agent code hit 0.733. The planner turned on data analysis for 15 of 40 symptom
questions because a CSV was attached, and the three pinned data entries pushed
the question's own entry out of top_k. Two fixes before Run E:
1. Data analysis is decided by rule: only when the question refers to the
   uploaded data. Run E: 1 of 40 questions.
2. Data-pinned entries are added on top of top_k instead of replacing it.

## Caveats

- Self-built demo manual (45 entries) and 40 questions; a few points of
  difference are noise. Recall 1.0 means the benchmark is saturated on this
  manual, not that retrieval is perfect.
- The judge is the same model family as the generator.
- Only one data question; the Data Analyst is measured separately in
  `data_analyst_eval.md` (9/9 scenarios mapped).

Raw results: `kb45_bgem3_entry_rag2.*` (D), `kb45_multi_agent.*` (E).