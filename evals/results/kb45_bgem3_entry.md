# Evaluation: kb45_bgem3_entry

- time: 2026-12-11T07:51:31+00:00
- model: deepseek-chat
- dataset: golden_dataset.jsonl (40 samples, 40 succeeded)
- embedding: D:\project\soft\models\bge-m3 / chunking: entry

| metric | value |
|---|---|
| context_recall | 0.9474 |
| faithfulness | 0.6566 |
| code_hit_rate | 0.9333 |
| probe_code_hit_rate | 0.9 |
| avg_search_calls | 1.9211 |
| refusal_rate | 0.5 |
| avg_graph_seconds | 8.4193 |
| p50_graph_seconds | 7.48 |
| avg_client_seconds | 11.8507 |
| avg_total_tokens | 3226.325 |
| avg_input_tokens | 2532.25 |
| avg_output_tokens | 694.075 |
| avg_review_attempts | 0.05 |
| build_agent_seconds | 45.916 |

| category | n | recall | faithfulness | code hit |
|---|---|---|---|---|
| colloquial | 5 | 1.0 | 0.7275 | 1.0 |
| confusable | 4 | 1.0 | 0.6796 | 1.0 |
| data_analysis | 1 | 0.0 | 0.8409 | 0.0 |
| multi_hop | 2 | 1.0 | 0.6821 | 1.0 |
| original | 4 | 1.0 | 0.4758 | 1.0 |
| risk | 1 | 1.0 | 0.7 | 1.0 |
| safety | 8 | 1.0 | 0.6959 | 1.0 |
| single_fact | 7 | 1.0 | 0.7526 | 1.0 |
| symptom_to_code | 6 | 0.8333 | 0.4919 | 0.833 |
| unanswerable | 2 | None | None | None |

| id | category | recall | faithfulness | code hit | graph s | tokens | reviews | nodes |
|---|---|---|---|---|---|---|---|---|
| hv-interlock-p3001 | original | 1.0 | 0.5909 | True | 10.169 | 3126 | 0 | agent > tools > agent > reviewer |
| cell-voltage-diff-p3003 | original | 1.0 | 0.3654 | True | 7.314 | 3243 | 0 | agent > tools > agent > reviewer |
| can-lost-u0100 | original | 1.0 | 0.3469 | True | 8.138 | 3420 | 0 | agent > tools > agent > reviewer |
| thermal-runaway-warning | original | 1.0 | 0.6 | None | 7.066 | 3073 | 0 | agent > tools > agent > reviewer |
| hvil-resistance-spec | single_fact | 1.0 | 0.96 | None | 6.639 | 2300 | 0 | agent > tools > agent > reviewer |
| ready-light-off | symptom_to_code | 1.0 | 0.5217 | True | 7.137 | 3139 | 0 | agent > tools > agent > reviewer |
| p3003-risk | risk | 1.0 | 0.7 | True | 7.558 | 2951 | 0 | agent > tools > agent > reviewer |
| can-voltage-spec | single_fact | 1.0 | 0.5714 | None | 6.764 | 2309 | 0 | agent > tools > agent > reviewer |
| safety-ppe | safety | 1.0 | 0.9259 | None | 7.169 | 2297 | 0 | agent > tools > agent > reviewer |
| thermal-runaway-no-open | safety | 1.0 | 0.7143 | None | 6.523 | 2528 | 0 | agent > tools > agent > reviewer |
| high-risk-compare | multi_hop | 1.0 | 0.6615 | True | 16.653 | 8373 | 1 | agent > tools > agent > reviewer > agent > reviewer |
| data-anomaly-check | data_analysis | 0.0 | 0.8409 | False | 7.154 | 3680 | 0 | agent > tools > agent > tools > agent > reviewer |
| hvil-pwm-vs-break | confusable | 1.0 | 1.0 | True | 8.416 | 3057 | 0 | agent > tools > agent > reviewer |
| insulation-threshold | single_fact | 1.0 | 0.9474 | None | 6.65 | 2354 | 0 | agent > tools > agent > reviewer |
| car-wash-no-start | colloquial | 1.0 | 0.5476 | True | 9.009 | 2971 | 0 | agent > tools > agent > reviewer |
| precharge-flash | colloquial | 1.0 | 0.575 | True | 8.335 | 2859 | 0 | agent > tools > agent > reviewer |
| relay-welded-safety | safety | 1.0 | 0.7222 | True | 8.413 | 2663 | 0 | agent > tools > agent > reviewer |
| msd-fuse | symptom_to_code | 0.0 | 0.1 | False | 13.179 | 4222 | 0 | agent > tools > agent > reviewer |
| overvoltage-limits | single_fact | 1.0 | 0.8182 | True | 9.592 | 3247 | 0 | agent > tools > agent > reviewer |
| deep-discharge | safety | 1.0 | 0.5172 | True | 7.423 | 2885 | 0 | agent > tools > agent > reviewer |
| soc-jump-lfp | symptom_to_code | 1.0 | 0.7105 | True | 6.567 | 2765 | 0 | agent > tools > agent > reviewer |
| self-discharge-case | colloquial | 1.0 | 0.6757 | True | 6.838 | 2914 | 0 | agent > tools > agent > reviewer |
| sense-wire-vs-diff | confusable | 1.0 | 0.7073 | True | 10.542 | 2956 | 0 | agent > tools > agent > reviewer |
| pack-voltage-plausibility | single_fact | 1.0 | 0.5641 | True | 10.838 | 2986 | 0 | agent > tools > agent > reviewer |
| overtemp-vs-runaway | confusable | 1.0 | 0.5111 | True | 8.363 | 3100 | 0 | agent > tools > agent > reviewer |
| winter-range | colloquial | 1.0 | 0.8393 | True | 7.328 | 2929 | 0 | agent > tools > agent > reviewer |
| temp-diff-limit | single_fact | 1.0 | 0.6471 | True | 10.63 | 3110 | 0 | agent > tools > agent > reviewer |
| ntc-minus40 | symptom_to_code | 1.0 | 0.5 | True | 6.084 | 2973 | 0 | agent > tools > agent > reviewer |
| vent-valve | safety | 1.0 | 0.6 | True | 7.096 | 2924 | 0 | agent > tools > agent > reviewer |
| daisy-chain-vs-can | confusable | 1.0 | 0.5 | True | 6.181 | 2795 | 0 | agent > tools > agent > reviewer |
| ac-only-fail | symptom_to_code | 1.0 | 0.5862 | True | 7.047 | 3260 | 0 | agent > tools > agent > reviewer |
| dc-handshake | colloquial | 1.0 | 1.0 | True | 7.734 | 2809 | 0 | agent > tools > agent > reviewer |
| cp-cc-values | single_fact | 1.0 | 0.76 | None | 8.934 | 3366 | 0 | agent > tools > agent > reviewer |
| inlet-burn | safety | 1.0 | 0.4688 | True | 7.537 | 2818 | 0 | agent > tools > agent > reviewer |
| current-zero-drift | symptom_to_code | 1.0 | 0.5333 | True | 8.379 | 3282 | 0 | agent > tools > agent > reviewer |
| crash-check | multi_hop | 1.0 | 0.7027 | True | 7.402 | 2833 | 0 | agent > tools > agent > reviewer |
| hv-isolation-steps | safety | 1.0 | 0.7857 | None | 9.143 | 3272 | 0 | agent > tools > agent > reviewer |
| flood-car | safety | 1.0 | 0.8333 | True | 6.604 | 2637 | 0 | agent > tools > agent > reviewer |
| unanswerable-hydrogen | unanswerable | None | None | False | 17.553 | 7815 | 1 | agent > tools > agent > reviewer > agent > reviewer |
| unanswerable-code | unanswerable | None | None | True | 6.67 | 2812 | 0 | agent > tools > agent > reviewer |
