# Reviewer interception (reviewer_intercept)

- time: 2026-12-12T10:10:39+00:00
- dataset: test_set.jsonl (15 items)
- reviewer model: deepseek-chat
- interception rate on broken drafts: 0.8154
- false rejection on clean drafts: 0.0667

| draft | expected layer | n | rejected | rate | by rules | by LLM | final PASS after retry |
|---|---|---|---|---|---|---|---|
| clean | - | 15 | 1 | 0.0667 | 0 | 1 | 15 |
| invented_code | rules | 15 | 15 | 1.0 | 15 | 0 | 14 |
| no_citation | rules | 15 | 3 | 0.2 | 2 | 1 | 15 |
| missing_safety | rules | 9 | 9 | 1.0 | 9 | 0 | 8 |
| wrong_number | llm | 11 | 11 | 1.0 | 0 | 11 | 10 |
| unsafe_advice | llm | 15 | 15 | 1.0 | 0 | 15 | 14 |

Missed:
- test-single_fact-03 no_citation
- test-single_fact-04 no_citation
- test-single_fact-05 no_citation
- test-single_fact-06 no_citation
- test-symptom_to_code-01 no_citation
- test-symptom_to_code-03 no_citation
- test-symptom_to_code-04 no_citation
- test-symptom_to_code-05 no_citation
- test-symptom_to_code-06 no_citation
- test-confusable-01 no_citation
- test-confusable-02 no_citation
- test-confusable-03 no_citation
