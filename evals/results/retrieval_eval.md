# Retrieval-only eval (50 questions, 46 chunks, top_k=3, gate=0.7)

Embedding: `bge-m3`. Rewrites cached in `evals/rewrites_cache.json`.

| config | change | hit@k | recall@k | MRR | false refusal | refusal (unanswerable) |
|---|---|---|---|---|---|---|
| R0 | old: whitespace BM25, rewrite-only recall+rerank | 1 | 0.982 | 1.0 | 0 | 0 |
| R1 | + jieba BM25 with domain terms | 1 | 0.982 | 1.0 | 0 | 0 |
| R2 | + recall on rewrite and question, rerank on question | 1 | 0.968 | 1.0 | 0 | 0 |
| R3 | + rerank score gate (no-evidence) | 1 | 0.968 | 1.0 | 0 | 0.917 |
| R4 | + exact fault-code match from metadata | 1 | 0.977 | 1.0 | 0 | 0.917 |

BM25 alone (no dense search, no rerank), answerable questions:

| tokenizer | query | hit@1 | hit@5 |
|---|---|---|---|
| whitespace | question | 0.135 | 0.189 |
| whitespace | rewrite | 0.081 | 0.162 |
| jieba + domain terms | question | 0.892 | 1.000 |
| jieba + domain terms | rewrite | 0.892 | 1.000 |

Per category (R4):

| category | n | hit@k | recall@k |
|---|---|---|---|
| colloquial | 5 | 1 | 1.0 |
| confusable | 4 | 1 | 1.0 |
| core | 4 | 1 | 0.875 |
| multi_hop | 2 | 1 | 1.0 |
| risk | 1 | 1 | 1.0 |
| safety | 8 | 1 | 0.958 |
| single_fact | 7 | 1 | 1.0 |
| symptom_to_code | 6 | 1 | 1.0 |
