# Evaluation: kb45_bgem3_recursive

- time: 2026-12-11T07:34:37+00:00
- model: deepseek-chat
- dataset: golden_dataset.jsonl (40 samples, 40 succeeded)
- embedding: D:\project\soft\models\bge-m3 / chunking: recursive

| metric | value |
|---|---|
| context_recall | 0.7732 |
| faithfulness | 0.6021 |
| code_hit_rate | 0.8333 |
| probe_code_hit_rate | 0.7333 |
| avg_search_calls | 2.1053 |
| refusal_rate | 0.5 |
| avg_graph_seconds | 8.4662 |
| p50_graph_seconds | 6.775 |
| avg_client_seconds | 10.0725 |
| avg_total_tokens | 4461.55 |
| avg_input_tokens | 3482.05 |
| avg_output_tokens | 979.5 |
| avg_review_attempts | 0.175 |
| build_agent_seconds | 43.487 |

| category | n | recall | faithfulness | code hit |
|---|---|---|---|---|
| colloquial | 5 | 0.65 | 0.5337 | 1.0 |
| confusable | 4 | 0.95 | 0.6777 | 1.0 |
| data_analysis | 1 | 0.0 | 0.5116 | 0.0 |
| multi_hop | 2 | 0.5666 | 0.5329 | 0.5 |
| original | 4 | 0.7083 | 0.5788 | 1.0 |
| risk | 1 | 0.3333 | 0.54 | 1.0 |
| safety | 8 | 0.8583 | 0.7403 | 0.8 |
| single_fact | 7 | 1.0 | 0.6321 | 1.0 |
| symptom_to_code | 6 | 0.6945 | 0.4533 | 0.667 |
| unanswerable | 2 | None | None | None |

| id | category | recall | faithfulness | code hit | graph s | tokens | reviews | nodes |
|---|---|---|---|---|---|---|---|---|
| hv-interlock-p3001 | original | 0.3333 | 0.5306 | True | 9.719 | 3197 | 0 | agent > tools > agent > reviewer |
| cell-voltage-diff-p3003 | original | 1.0 | 0.5432 | True | 18.057 | 11079 | 1 | agent > tools > agent > reviewer > agent > tools > agent > reviewer |
| can-lost-u0100 | original | 1.0 | 0.5 | True | 6.967 | 3063 | 0 | agent > tools > agent > reviewer |
| thermal-runaway-warning | original | 0.5 | 0.7414 | None | 7.447 | 3302 | 0 | agent > tools > agent > reviewer |
| hvil-resistance-spec | single_fact | 1.0 | 0.6757 | None | 13.316 | 8562 | 1 | agent > tools > agent > reviewer > agent > tools > agent > reviewer |
| ready-light-off | symptom_to_code | 1.0 | 0.6458 | True | 8.084 | 3366 | 0 | agent > tools > agent > reviewer |
| p3003-risk | risk | 0.3333 | 0.54 | True | 7.132 | 3319 | 0 | agent > tools > agent > reviewer |
| can-voltage-spec | single_fact | 1.0 | 0.7857 | None | 4.75 | 2112 | 0 | agent > tools > agent > reviewer |
| safety-ppe | safety | 1.0 | 0.9231 | None | 4.526 | 2160 | 0 | agent > tools > agent > reviewer |
| thermal-runaway-no-open | safety | 1.0 | 0.6944 | None | 5.55 | 2633 | 0 | agent > tools > agent > reviewer |
| high-risk-compare | multi_hop | 0.3333 | 0.18 | False | 17.515 | 12652 | 1 | agent > tools > agent > tools > agent > reviewer > agent > reviewer |
| data-anomaly-check | data_analysis | 0.0 | 0.5116 | False | 6.246 | 3743 | 0 | agent > tools > agent > tools > agent > reviewer |
| hvil-pwm-vs-break | confusable | 0.8 | 0.7755 | True | 7.489 | 3448 | 0 | agent > tools > agent > reviewer |
| insulation-threshold | single_fact | 1.0 | 0.9444 | None | 5.045 | 2207 | 0 | agent > tools > agent > reviewer |
| car-wash-no-start | colloquial | 0.6667 | 0.4789 | True | 6.993 | 3238 | 0 | agent > tools > agent > reviewer |
| precharge-flash | colloquial | 0.3333 | 0.4792 | True | 6.156 | 3001 | 0 | agent > tools > agent > reviewer |
| relay-welded-safety | safety | 1.0 | 0.8462 | True | 5.036 | 2589 | 0 | agent > tools > agent > reviewer |
| msd-fuse | symptom_to_code | 0.0 | 0.5 | False | 8.537 | 3823 | 0 | agent > tools > agent > reviewer |
| overvoltage-limits | single_fact | 1.0 | 0.1171 | True | 14.004 | 7619 | 1 | agent > tools > agent > reviewer > agent > reviewer |
| deep-discharge | safety | 0.6667 | 0.525 | False | 5.34 | 2714 | 0 | agent > tools > agent > reviewer |
| soc-jump-lfp | symptom_to_code | 1.0 | 0.62 | True | 6.736 | 3083 | 0 | agent > tools > agent > reviewer |
| self-discharge-case | colloquial | 0.5 | 0.5106 | True | 6.251 | 2982 | 0 | agent > tools > agent > reviewer |
| sense-wire-vs-diff | confusable | 1.0 | 0.5455 | True | 6.814 | 3055 | 0 | agent > tools > agent > reviewer |
| pack-voltage-plausibility | single_fact | 1.0 | 0.3714 | True | 6.677 | 2770 | 0 | agent > tools > agent > reviewer |
| overtemp-vs-runaway | confusable | 1.0 | 0.5614 | True | 6.562 | 3119 | 0 | agent > tools > agent > reviewer |
| winter-range | colloquial | 1.0 | 0.7586 | True | 6.229 | 3102 | 0 | agent > tools > agent > reviewer |
| temp-diff-limit | single_fact | 1.0 | 0.697 | True | 6.429 | 2947 | 0 | agent > tools > agent > reviewer |
| ntc-minus40 | symptom_to_code | 0.6667 | 0.0 | True | 6.931 | 3177 | 0 | agent > tools > agent > reviewer |
| vent-valve | safety | 1.0 | 0.6944 | True | 6.631 | 2674 | 0 | agent > tools > agent > reviewer |
| daisy-chain-vs-can | confusable | 1.0 | 0.8286 | True | 6.157 | 2740 | 0 | agent > tools > agent > reviewer |
| ac-only-fail | symptom_to_code | 1.0 | 0.5122 | False | 5.572 | 2763 | 0 | agent > tools > agent > reviewer |
| dc-handshake | colloquial | 0.75 | 0.4412 | True | 6.426 | 2767 | 0 | agent > tools > agent > reviewer |
| cp-cc-values | single_fact | 1.0 | 0.8333 | None | 7.133 | 3205 | 0 | agent > tools > agent > reviewer |
| inlet-burn | safety | 1.0 | 0.5882 | True | 5.533 | 2568 | 0 | agent > tools > agent > reviewer |
| current-zero-drift | symptom_to_code | 0.5 | 0.4419 | True | 7.403 | 3004 | 0 | agent > tools > agent > reviewer |
| crash-check | multi_hop | 0.8 | 0.8857 | True | 6.625 | 3020 | 0 | agent > tools > agent > reviewer |
| hv-isolation-steps | safety | 1.0 | 0.7674 | None | 7.617 | 3244 | 0 | agent > tools > agent > reviewer |
| flood-car | safety | 0.2 | 0.8837 | True | 7.045 | 3033 | 0 | agent > tools > agent > reviewer |
| unanswerable-hydrogen | unanswerable | None | None | False | 17.644 | 8047 | 1 | agent > tools > agent > reviewer > agent > reviewer |
| unanswerable-code | unanswerable | None | None | True | 34.322 | 29335 | 2 | agent > tools > agent > reviewer > agent > reviewer > agent > tools > agent > reviewer |
