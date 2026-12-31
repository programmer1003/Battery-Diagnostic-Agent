# Evaluation: kb45_multi_agent_qwenjudge

- time: 2026-12-11T14:46:23+00:00
- model: deepseek-chat
- judge: qwen:qwen-plus
- dataset: golden_dataset.jsonl (40 samples, 40 succeeded)
- embedding: D:\project\soft\models\bge-m3 / chunking: entry
- cost basis: 2.0 / 3.0 CNY per 1M input / output tokens (cache-miss price, upper bound)

| metric | value |
|---|---|
| context_recall | 1.0 |
| faithfulness | 0.944 |
| code_hit_rate | 1.0 |
| probe_code_hit_rate | 0.9667 |
| avg_search_calls | 1.8684 |
| refusal_rate | 1.0 |
| avg_graph_seconds | 6.9481 |
| p50_graph_seconds | 6.612 |
| avg_client_seconds | 9.2202 |
| avg_total_tokens | 3433.275 |
| avg_input_tokens | 2929.15 |
| avg_output_tokens | 504.125 |
| avg_review_attempts | 0.1 |
| build_agent_seconds | 1.324 |
| entry_precision | 0.443 |
| entry_recall | 1.0 |
| false_refusal_rate | 0.0 |
| error_rate | 0.0 |
| p95_graph_seconds | 8.692 |
| p99_graph_seconds | 12.152 |
| p50_client_seconds | 8.796 |
| p95_client_seconds | 11.942 |
| p99_client_seconds | 15.661 |
| avg_cost_cny | 0.00737 |

| category | n | recall | faithfulness | code hit |
|---|---|---|---|---|
| colloquial | 5 | 1.0 | 0.8825 | 1.0 |
| confusable | 4 | 1.0 | 0.9427 | 1.0 |
| data_analysis | 1 | 1.0 | None | 1.0 |
| multi_hop | 2 | 1.0 | 0.9904 | 1.0 |
| original | 4 | 1.0 | 0.9885 | 1.0 |
| risk | 1 | 1.0 | 0.9355 | 1.0 |
| safety | 8 | 1.0 | 0.9778 | 1.0 |
| single_fact | 7 | 1.0 | 0.9647 | 1.0 |
| symptom_to_code | 6 | 1.0 | 0.883 | 1.0 |
| unanswerable | 2 | None | None | None |

| id | category | recall | faithfulness | code hit | graph s | tokens | reviews | nodes |
|---|---|---|---|---|---|---|---|---|
| hv-interlock-p3001 | original | 1.0 | 1.0 | True | 8.197 | 3556 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| cell-voltage-diff-p3003 | original | 1.0 | 0.9722 | True | 6.453 | 3420 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| can-lost-u0100 | original | 1.0 | 1.0 | True | 7.648 | 3386 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| thermal-runaway-warning | original | 1.0 | 0.9818 | None | 5.683 | 3398 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| hvil-resistance-spec | single_fact | 1.0 | 1.0 | None | 7.044 | 4366 | 1 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > diagnosis > reviewer > finalize |
| ready-light-off | symptom_to_code | 1.0 | 0.9286 | True | 7.426 | 3671 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| p3003-risk | risk | 1.0 | 0.9355 | True | 5.629 | 3248 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| can-voltage-spec | single_fact | 1.0 | 0.9167 | None | 8.453 | 4535 | 1 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > diagnosis > reviewer > finalize |
| safety-ppe | safety | 1.0 | 1.0 | None | 7.585 | 3373 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| thermal-runaway-no-open | safety | 1.0 | 1.0 | None | 5.59 | 2716 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| high-risk-compare | multi_hop | 1.0 | 1.0 | True | 7.343 | 3141 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| data-anomaly-check | data_analysis | 1.0 | None | True | 11.388 | 6144 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| hvil-pwm-vs-break | confusable | 1.0 | 1.0 | True | 8.194 | 4111 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| insulation-threshold | single_fact | 1.0 | 1.0 | None | 6.477 | 3064 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| car-wash-no-start | colloquial | 1.0 | 0.5593 | True | 12.152 | 7195 | 1 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > diagnosis > reviewer > finalize |
| precharge-flash | colloquial | 1.0 | 0.8889 | True | 6.517 | 3526 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| relay-welded-safety | safety | 1.0 | 1.0 | True | 6.635 | 3599 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| msd-fuse | symptom_to_code | 1.0 | 0.9841 | True | 8.692 | 4036 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| overvoltage-limits | single_fact | 1.0 | 0.9474 | True | 5.666 | 4261 | 1 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > diagnosis > reviewer > finalize |
| deep-discharge | safety | 1.0 | 0.9608 | True | 6.99 | 3382 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| soc-jump-lfp | symptom_to_code | 1.0 | 1.0 | True | 6.71 | 3449 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| self-discharge-case | colloquial | 1.0 | 1.0 | True | 8.435 | 2948 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| sense-wire-vs-diff | confusable | 1.0 | 0.9394 | True | 6.373 | 3527 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| pack-voltage-plausibility | single_fact | 1.0 | 1.0 | True | 6.421 | 3341 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| overtemp-vs-runaway | confusable | 1.0 | 0.9778 | True | 5.795 | 3137 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| winter-range | colloquial | 1.0 | 0.9643 | True | 5.269 | 2776 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| temp-diff-limit | single_fact | 1.0 | 1.0 | True | 5.152 | 2451 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| ntc-minus40 | symptom_to_code | 1.0 | 0.7895 | True | 6.234 | 2682 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| vent-valve | safety | 1.0 | 0.9565 | True | 7.618 | 3358 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| daisy-chain-vs-can | confusable | 1.0 | 0.8537 | True | 7.458 | 3445 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| ac-only-fail | symptom_to_code | 1.0 | 0.7879 | True | 5.278 | 2832 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| dc-handshake | colloquial | 1.0 | 1.0 | True | 6.133 | 3176 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| cp-cc-values | single_fact | 1.0 | 0.8889 | None | 6.436 | 3224 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| inlet-burn | safety | 1.0 | 1.0 | True | 6.395 | 3113 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| current-zero-drift | symptom_to_code | 1.0 | 0.8077 | True | 6.648 | 2880 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| crash-check | multi_hop | 1.0 | 0.9808 | True | 6.091 | 3763 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| hv-isolation-steps | safety | 1.0 | 1.0 | None | 6.904 | 3454 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| flood-car | safety | 1.0 | 0.9048 | True | 6.697 | 3748 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| unanswerable-hydrogen | unanswerable | None | None | True | 6.59 | 1066 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| unanswerable-code | unanswerable | None | None | True | 5.523 | 833 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
