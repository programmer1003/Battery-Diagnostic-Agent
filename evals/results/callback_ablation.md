# Agent callbacks: on vs off (dev, 13 questions)

Dataset `evals/callback_dev.jsonl`. 10 compound questions where a probe with the real
retriever (bge-m3 + BGE-Reranker, planner-style query) showed the first retrieval misses
at least one gold entry, plus 3 compound controls whose first retrieval already covers
everything. Same DeepSeek generator, same index; only `ENABLE_AGENT_CALLBACKS` differs.
One run each. Ragas not scored: the Qwen judge endpoint was unreachable during the run.

| metric (10 compound) | callbacks off | callbacks on |
|---|---|---|
| all gold entries reached Diagnosis | 1/10 | 6/10 |
| gold entries cited in the answer (mean) | 0.683 | 0.900 |
| questions with a supplementary retrieval | 0 | 5 |
| review rejections per question | 1.3 | 0.5 |
| tokens per question | 8092 | 6668 |
| graph latency p50 | 10.06 s | 8.69 s |

| metric (3 controls) | off | on |
|---|---|---|
| all gold reached / cited | 3/3, 1.0 | 3/3, 1.0 |
| supplementary retrievals | 0 | 0 |
| tokens / p50 | 3801 / 5.19 s | 3857 / 5.50 s |

Reading:
- Without callbacks the Reviewer still notices the missing part and rejects, but the retry
  only rewrites the draft on the same evidence, so rejections pile up (1.3 per question).
  With callbacks the rejection fetches the missing entry instead; fewer retries is why
  tokens and latency went down.
- All 5 supplementary retrievals were requested by the Reviewer. The Diagnosis Agent never
  used its own evidence request, so that path is untested on the real model.
- 4 compound questions stayed incomplete: the Reviewer passed a draft that answered the
  missing sub-question from a cross-reference or not at all (t02, t03, t05) or it was already
  answered via "see P3205" in the retrieved entry (c04).
- "Cited" counts gold entry ids in the answer text, a rough proxy without a judge.
- Small sample, one run, self-written questions; treat as a direction, not a benchmark.