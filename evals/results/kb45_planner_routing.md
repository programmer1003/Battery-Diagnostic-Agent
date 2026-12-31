# Evaluation: kb45_planner_routing

- time: 2026-12-13T04:59:04+00:00
- model: deepseek-chat
- judge: qwen:qwen-plus
- dataset: golden_dataset.jsonl (40 samples, 40 succeeded)
- embedding: D:\project\soft\models\bge-m3 / chunking: entry
- cost basis: 2.0 / 3.0 CNY per 1M input / output tokens (cache-miss price, upper bound)

| metric | value |
|---|---|
| context_recall | 1.0 |
| faithfulness | 0.954 |
| code_hit_rate | 1.0 |
| probe_code_hit_rate | 0.9667 |
| avg_search_calls | 1.8421 |
| refusal_rate | 1.0 |
| avg_graph_seconds | 6.1548 |
| p50_graph_seconds | 5.87 |
| avg_client_seconds | 8.2513 |
| avg_total_tokens | 3711.85 |
| avg_input_tokens | 3176.825 |
| avg_output_tokens | 535.025 |
| avg_review_attempts | 0.125 |
| evidence_request_rate | 0.025 |
| all_gold_seen_rate | 1.0 |
| gold_answered | 1.0 |
| build_agent_seconds | 0.983 |
| entry_precision | 0.443 |
| entry_recall | 1.0 |
| false_refusal_rate | 0.0 |
| error_rate | 0.0 |
| p95_graph_seconds | 8.413 |
| p99_graph_seconds | 10.632 |
| p50_client_seconds | 7.828 |
| p95_client_seconds | 11.216 |
| p99_client_seconds | 12.566 |
| avg_cost_cny | 0.00796 |

| category | n | recall | faithfulness | code hit |
|---|---|---|---|---|
| colloquial | 5 | 1.0 | 0.9673 | 1.0 |
| confusable | 4 | 1.0 | 0.9472 | 1.0 |
| data_analysis | 1 | 1.0 | None | 1.0 |
| multi_hop | 2 | 1.0 | 0.9828 | 1.0 |
| original | 4 | 1.0 | 0.9876 | 1.0 |
| risk | 1 | 1.0 | 0.8333 | 1.0 |
| safety | 8 | 1.0 | 0.9651 | 1.0 |
| single_fact | 7 | 1.0 | 0.9771 | 1.0 |
| symptom_to_code | 6 | 1.0 | 0.8936 | 1.0 |
| unanswerable | 2 | None | None | None |

| id | category | recall | faithfulness | code hit | graph s | tokens | reviews | nodes |
|---|---|---|---|---|---|---|---|---|
| hv-interlock-p3001 | original | 1.0 | 1.0 | True | 5.634 | 3964 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| cell-voltage-diff-p3003 | original | 1.0 | 0.9773 | True | 4.465 | 3783 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| can-lost-u0100 | original | 1.0 | 0.973 | True | 5.034 | 3526 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| thermal-runaway-warning | original | 1.0 | 1.0 | None | 4.859 | 3621 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| hvil-resistance-spec | single_fact | 1.0 | 1.0 | None | 5.4 | 3386 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| ready-light-off | symptom_to_code | 1.0 | 0.9375 | True | 7.398 | 3940 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| p3003-risk | risk | 1.0 | 0.8333 | True | 4.642 | 3515 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| can-voltage-spec | single_fact | 1.0 | 0.84 | None | 6.404 | 4740 | 1 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > diagnosis > reviewer > finalize |
| safety-ppe | safety | 1.0 | 1.0 | None | 6.731 | 3649 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| thermal-runaway-no-open | safety | 1.0 | 0.963 | None | 4.608 | 3088 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| high-risk-compare | multi_hop | 1.0 | 0.9655 | True | 5.233 | 3348 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| data-anomaly-check | data_analysis | 1.0 | None | True | 7.178 | 6285 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| hvil-pwm-vs-break | confusable | 1.0 | 1.0 | True | 10.632 | 9455 | 3 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > diagnosis > reviewer > diagnosis > reviewer > finalize |
| insulation-threshold | single_fact | 1.0 | 1.0 | None | 5.868 | 3240 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| car-wash-no-start | colloquial | 1.0 | 0.8986 | True | 8.413 | 3780 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| precharge-flash | colloquial | 1.0 | 0.9762 | True | 5.968 | 3717 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| relay-welded-safety | safety | 1.0 | 0.9048 | True | 5.648 | 3834 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| msd-fuse | symptom_to_code | 1.0 | 1.0 | True | 7.749 | 4022 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| overvoltage-limits | single_fact | 1.0 | 1.0 | True | 5.873 | 4838 | 1 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > diagnosis > reviewer > finalize |
| deep-discharge | safety | 1.0 | 1.0 | True | 6.815 | 3683 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| soc-jump-lfp | symptom_to_code | 1.0 | 0.9688 | True | 6.405 | 3853 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| self-discharge-case | colloquial | 1.0 | 1.0 | True | 5.913 | 3090 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| sense-wire-vs-diff | confusable | 1.0 | 1.0 | True | 5.49 | 3798 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| pack-voltage-plausibility | single_fact | 1.0 | 1.0 | True | 4.695 | 3608 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| overtemp-vs-runaway | confusable | 1.0 | 0.9 | True | 5.779 | 3212 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| winter-range | colloquial | 1.0 | 1.0 | True | 5.539 | 3165 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| temp-diff-limit | single_fact | 1.0 | 1.0 | True | 6.226 | 2712 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| ntc-minus40 | symptom_to_code | 1.0 | 0.8095 | True | 6.572 | 2977 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| vent-valve | safety | 1.0 | 0.9434 | True | 7.481 | 3800 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| daisy-chain-vs-can | confusable | 1.0 | 0.8889 | True | 5.37 | 3652 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| ac-only-fail | symptom_to_code | 1.0 | 0.8056 | True | 5.169 | 3148 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| dc-handshake | colloquial | 1.0 | 0.9615 | True | 5.638 | 3081 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| cp-cc-values | single_fact | 1.0 | 1.0 | None | 7.007 | 3841 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| inlet-burn | safety | 1.0 | 0.973 | True | 5.555 | 3415 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| current-zero-drift | symptom_to_code | 1.0 | 0.84 | True | 5.608 | 3198 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| crash-check | multi_hop | 1.0 | 1.0 | True | 5.921 | 4006 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| hv-isolation-steps | safety | 1.0 | 1.0 | None | 6.189 | 3628 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| flood-car | safety | 1.0 | 0.9365 | True | 7.126 | 4081 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| unanswerable-hydrogen | unanswerable | None | None | True | 9.017 | 1795 | 0 | planner > data_analyst > retrieval > safety > diagnosis > retrieval > safety > diagnosis > reviewer > finalize |
| unanswerable-code | unanswerable | None | None | True | 4.941 | 1000 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
