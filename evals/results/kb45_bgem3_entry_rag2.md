# Evaluation: kb45_bgem3_entry_rag2

- time: 2026-12-11T12:37:03+00:00
- model: deepseek-chat
- dataset: golden_dataset.jsonl (40 samples, 40 succeeded)
- embedding: D:\project\soft\models\bge-m3 / chunking: entry

| metric | value |
|---|---|
| context_recall | 0.9737 |
| faithfulness | 0.7841 |
| code_hit_rate | 0.9667 |
| probe_code_hit_rate | 0.9667 |
| avg_search_calls | 1.8684 |
| refusal_rate | 1.0 |
| avg_graph_seconds | 6.7951 |
| p50_graph_seconds | 6.508 |
| avg_client_seconds | 9.7106 |
| avg_total_tokens | 2944.85 |
| avg_input_tokens | 2451.55 |
| avg_output_tokens | 493.3 |
| avg_review_attempts | 0 |
| build_agent_seconds | 0.8 |

| category | n | recall | faithfulness | code hit |
|---|---|---|---|---|
| colloquial | 5 | 1.0 | 0.8371 | 1.0 |
| confusable | 4 | 1.0 | 0.7735 | 1.0 |
| data_analysis | 1 | 0.0 | 0.5333 | 0.0 |
| multi_hop | 2 | 1.0 | 0.9323 | 1.0 |
| original | 4 | 1.0 | 0.6826 | 1.0 |
| risk | 1 | 1.0 | 0.5833 | 1.0 |
| safety | 8 | 1.0 | 0.7924 | 1.0 |
| single_fact | 7 | 1.0 | 0.8747 | 1.0 |
| symptom_to_code | 6 | 1.0 | 0.7236 | 1.0 |
| unanswerable | 2 | None | None | None |

| id | category | recall | faithfulness | code hit | graph s | tokens | reviews | nodes |
|---|---|---|---|---|---|---|---|---|
| hv-interlock-p3001 | original | 1.0 | 0.5833 | True | 6.495 | 3007 | 0 | agent > tools > agent > reviewer |
| cell-voltage-diff-p3003 | original | 1.0 | 0.6471 | True | 7.028 | 3174 | 0 | agent > tools > agent > reviewer |
| can-lost-u0100 | original | 1.0 | 0.75 | True | 7.529 | 3480 | 0 | agent > tools > agent > reviewer |
| thermal-runaway-warning | original | 1.0 | 0.75 | None | 5.653 | 2886 | 0 | agent > tools > agent > reviewer |
| hvil-resistance-spec | single_fact | 1.0 | 0.9167 | None | 6.471 | 2449 | 0 | agent > tools > agent > reviewer |
| ready-light-off | symptom_to_code | 1.0 | 0.6724 | True | 6.564 | 3370 | 0 | agent > tools > agent > reviewer |
| p3003-risk | risk | 1.0 | 0.5833 | True | 6.325 | 3452 | 0 | agent > tools > agent > reviewer |
| can-voltage-spec | single_fact | 1.0 | 0.8182 | None | 5.388 | 2340 | 0 | agent > tools > agent > reviewer |
| safety-ppe | safety | 1.0 | 1.0 | None | 5.084 | 2362 | 0 | agent > tools > agent > reviewer |
| thermal-runaway-no-open | safety | 1.0 | 0.7619 | None | 6.185 | 2774 | 0 | agent > tools > agent > reviewer |
| high-risk-compare | multi_hop | 1.0 | 0.9583 | True | 11.458 | 4164 | 0 | agent > tools > agent > reviewer |
| data-anomaly-check | data_analysis | 0.0 | 0.5333 | False | 6.416 | 2511 | 0 | agent > tools > agent > tools > agent > reviewer |
| hvil-pwm-vs-break | confusable | 1.0 | 0.975 | True | 6.539 | 3077 | 0 | agent > tools > agent > reviewer |
| insulation-threshold | single_fact | 1.0 | 1.0 | None | 6.52 | 2327 | 0 | agent > tools > agent > reviewer |
| car-wash-no-start | colloquial | 1.0 | 0.907 | True | 8.283 | 3232 | 0 | agent > tools > agent > reviewer |
| precharge-flash | colloquial | 1.0 | 0.8837 | True | 6.218 | 3008 | 0 | agent > tools > agent > reviewer |
| relay-welded-safety | safety | 1.0 | 0.8889 | True | 5.948 | 2569 | 0 | agent > tools > agent > reviewer |
| msd-fuse | symptom_to_code | 1.0 | 0.6452 | True | 7.68 | 3019 | 0 | agent > tools > agent > reviewer |
| overvoltage-limits | single_fact | 1.0 | 0.8462 | True | 5.888 | 2460 | 0 | agent > tools > agent > reviewer |
| deep-discharge | safety | 1.0 | 0.8182 | True | 6.954 | 2902 | 0 | agent > tools > agent > reviewer |
| soc-jump-lfp | symptom_to_code | 1.0 | 0.9 | True | 7.333 | 2878 | 0 | agent > tools > agent > reviewer |
| self-discharge-case | colloquial | 1.0 | 1.0 | True | 6.235 | 3048 | 0 | agent > tools > agent > reviewer |
| sense-wire-vs-diff | confusable | 1.0 | 0.7273 | True | 5.225 | 3057 | 0 | agent > tools > agent > reviewer |
| pack-voltage-plausibility | single_fact | 1.0 | 0.7143 | True | 5.948 | 2884 | 0 | agent > tools > agent > reviewer |
| overtemp-vs-runaway | confusable | 1.0 | 0.725 | True | 6.648 | 2865 | 0 | agent > tools > agent > reviewer |
| winter-range | colloquial | 1.0 | 0.6207 | True | 6.6 | 3127 | 0 | agent > tools > agent > reviewer |
| temp-diff-limit | single_fact | 1.0 | 0.9524 | True | 7.477 | 3193 | 0 | agent > tools > agent > reviewer |
| ntc-minus40 | symptom_to_code | 1.0 | 0.7308 | True | 6.149 | 2761 | 0 | agent > tools > agent > reviewer |
| vent-valve | safety | 1.0 | 0.7105 | True | 7.429 | 2867 | 0 | agent > tools > agent > reviewer |
| daisy-chain-vs-can | confusable | 1.0 | 0.6667 | True | 7.433 | 3592 | 0 | agent > tools > agent > reviewer |
| ac-only-fail | symptom_to_code | 1.0 | 0.8529 | True | 6.04 | 3323 | 0 | agent > tools > agent > reviewer |
| dc-handshake | colloquial | 1.0 | 0.7742 | True | 8.145 | 3623 | 0 | agent > tools > agent > reviewer |
| cp-cc-values | single_fact | 1.0 | 0.875 | None | 9.229 | 3556 | 0 | agent > tools > agent > reviewer |
| inlet-burn | safety | 1.0 | 0.5714 | True | 5.537 | 2809 | 0 | agent > tools > agent > reviewer |
| current-zero-drift | symptom_to_code | 1.0 | 0.5405 | True | 7.364 | 3411 | 0 | agent > tools > agent > reviewer |
| crash-check | multi_hop | 1.0 | 0.9062 | True | 8.616 | 3264 | 0 | agent > tools > agent > reviewer |
| hv-isolation-steps | safety | 1.0 | 1.0 | None | 5.014 | 2306 | 0 | agent > tools > agent > reviewer |
| flood-car | safety | 1.0 | 0.5882 | True | 9.509 | 3644 | 0 | agent > tools > agent > reviewer |
| unanswerable-hydrogen | unanswerable | None | None | True | 5.325 | 1517 | 0 | agent > tools > agent > reviewer |
| unanswerable-code | unanswerable | None | None | True | 5.922 | 1506 | 0 | agent > tools > agent > reviewer |
