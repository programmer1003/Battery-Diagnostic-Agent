# Evaluation: baseline_single_agent

- time: 2026-12-11T02:52:03+00:00
- model: deepseek-chat
- dataset: golden_dataset.jsonl (4 samples, 4 succeeded)

| metric | value |
|---|---|
| context_recall | 1.0 |
| faithfulness | 0.5566 |
| avg_graph_seconds | 9.8678 |
| p50_graph_seconds | 8.963 |
| avg_client_seconds | 11.3818 |
| avg_total_tokens | 3089.75 |
| avg_input_tokens | 2442.75 |
| avg_output_tokens | 647 |
| avg_review_attempts | 0 |
| build_agent_seconds | 6.437 |

| id | recall | faithfulness | graph s | tokens | reviews | nodes |
|---|---|---|---|---|---|---|
| hv-interlock-p3001 | 1.0 | 0.5789 | 12.649 | 3113 | 0 | agent > tools > agent > reviewer |
| cell-voltage-diff-p3003 | 1.0 | 0.4634 | 8.896 | 3076 | 0 | agent > tools > agent > reviewer |
| can-lost-u0100 | 1.0 | 0.5652 | 8.971 | 3123 | 0 | agent > tools > agent > reviewer |
| thermal-runaway-warning | 1.0 | 0.619 | 8.955 | 3047 | 0 | agent > tools > agent > reviewer |
