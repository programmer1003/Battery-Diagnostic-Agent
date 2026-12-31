# Evaluation: baseline_single_agent_v2

- time: 2026-12-11T03:26:07+00:00
- model: deepseek-chat
- dataset: golden_dataset.jsonl (12 samples, 12 succeeded)

| metric | value |
|---|---|
| context_recall | 0.8833 |
| faithfulness | 0.5306 |
| avg_graph_seconds | 7.2709 |
| p50_graph_seconds | 6.47 |
| avg_client_seconds | 8.5479 |
| avg_total_tokens | 3605.5833 |
| avg_input_tokens | 2864.75 |
| avg_output_tokens | 740.8333 |
| avg_review_attempts | 0.0833 |
| build_agent_seconds | 2.099 |

| id | recall | faithfulness | graph s | tokens | reviews | nodes |
|---|---|---|---|---|---|---|
| hv-interlock-p3001 | 1.0 | 0.4348 | 10.062 | 3079 | 0 | agent > tools > agent > reviewer |
| cell-voltage-diff-p3003 | 1.0 | 0.6226 | 7.15 | 3062 | 0 | agent > tools > agent > reviewer |
| can-lost-u0100 | 0.6 | 0.2571 | 7.311 | 3124 | 0 | agent > tools > agent > reviewer |
| thermal-runaway-warning | 1.0 | 0.4792 | 6.513 | 2805 | 0 | agent > tools > agent > reviewer |
| hvil-resistance-spec | 1.0 | 0.9474 | 4.563 | 2156 | 0 | agent > tools > agent > reviewer |
| ready-light-off | 1.0 | 0.6167 | 6.426 | 3193 | 0 | agent > tools > agent > reviewer |
| p3003-risk | 1.0 | 0.413 | 5.507 | 2767 | 0 | agent > tools > agent > reviewer |
| can-voltage-spec | 1.0 | 0.4375 | 4.505 | 2185 | 0 | agent > tools > agent > reviewer |
| safety-ppe | 1.0 | 0.6533 | 17.074 | 11227 | 1 | agent > tools > agent > reviewer > agent > tools > agent > reviewer |
| thermal-runaway-no-open | 1.0 | 0.475 | 5.53 | 2553 | 0 | agent > tools > agent > reviewer |
| high-risk-compare | 0.6667 | 0.6087 | 5.356 | 3595 | 0 | agent > tools > agent > reviewer |
| data-anomaly-check | 0.3333 | 0.4222 | 7.254 | 3521 | 0 | agent > tools > agent > tools > agent > reviewer |
