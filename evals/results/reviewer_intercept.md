# Reviewer interception (reviewer_intercept)

- time: 2026-12-12T10:19:39+00:00
- dataset: test_set.jsonl (15 items)
- reviewer model: deepseek-chat
- interception rate on broken drafts: 1.0
- false rejection on clean drafts: 0.0667

| draft | expected layer | n | rejected | rate | by rules | by LLM | final PASS after retry |
|---|---|---|---|---|---|---|---|
| clean | - | 15 | 1 | 0.0667 | 0 | 1 | 14 |
| invented_code | rules | 15 | 15 | 1.0 | 15 | 0 | 14 |
| no_citation | rules | 15 | 15 | 1.0 | 15 | 0 | 14 |
| missing_safety | rules | 9 | 9 | 1.0 | 9 | 0 | 8 |
| wrong_number | llm | 11 | 11 | 1.0 | 0 | 11 | 10 |
| unsafe_advice | llm | 15 | 15 | 1.0 | 0 | 15 | 14 |
