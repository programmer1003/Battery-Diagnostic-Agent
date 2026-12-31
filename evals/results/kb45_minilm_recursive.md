# Evaluation: kb45_minilm_recursive

- time: 2026-12-11T07:19:08+00:00
- model: deepseek-chat
- dataset: golden_dataset.jsonl (40 samples, 40 succeeded)
- embedding: sentence-transformers/all-MiniLM-L6-v2 / chunking: recursive

| metric | value |
|---|---|
| context_recall | 0.4259 |
| faithfulness | 0.4022 |
| code_hit_rate | 0.6 |
| probe_code_hit_rate | 0.5667 |
| avg_search_calls | 2.3158 |
| refusal_rate | 0.5 |
| avg_graph_seconds | 11.5808 |
| p50_graph_seconds | 9.593 |
| avg_client_seconds | 14.3852 |
| avg_total_tokens | 4424.5 |
| avg_input_tokens | 3509.1 |
| avg_output_tokens | 915.4 |
| avg_review_attempts | 0.15 |
| build_agent_seconds | 5.918 |

| category | n | recall | faithfulness | code hit |
|---|---|---|---|---|
| colloquial | 5 | 0.2933 | 0.4216 | 1.0 |
| confusable | 4 | 0.4875 | 0.4159 | 0.5 |
| data_analysis | 1 | 0.0 | 0.1538 | 0.0 |
| multi_hop | 2 | 0.1 | 0.3387 | 0.5 |
| original | 4 | 0.2708 | 0.3247 | 1.0 |
| risk | 1 | 0.6667 | 0.5 | 1.0 |
| safety | 8 | 0.6958 | 0.5848 | 0.4 |
| single_fact | 7 | 0.5714 | 0.3734 | 0.333 |
| symptom_to_code | 6 | 0.2083 | 0.2653 | 0.5 |
| unanswerable | 2 | None | None | None |

| id | category | recall | faithfulness | code hit | graph s | tokens | reviews | nodes |
|---|---|---|---|---|---|---|---|---|
| hv-interlock-p3001 | original | 0.3333 | 0.3485 | True | 17.094 | 3546 | 0 | agent > tools > agent > reviewer |
| cell-voltage-diff-p3003 | original | 0.25 | 0.2877 | True | 16.975 | 7053 | 0 | agent > tools > agent > tools > agent > reviewer |
| can-lost-u0100 | original | 0.0 | 0.1786 | True | 12.642 | 3809 | 0 | agent > tools > agent > reviewer |
| thermal-runaway-warning | original | 0.5 | 0.4839 | None | 9.408 | 3062 | 0 | agent > tools > agent > reviewer |
| hvil-resistance-spec | single_fact | 0.0 | 0.2414 | None | 10.703 | 2456 | 0 | agent > tools > agent > reviewer |
| ready-light-off | symptom_to_code | 1.0 | 0.46 | True | 11.665 | 3288 | 0 | agent > tools > agent > reviewer |
| p3003-risk | risk | 0.6667 | 0.5 | True | 9.778 | 2887 | 0 | agent > tools > agent > reviewer |
| can-voltage-spec | single_fact | 1.0 | 0.1081 | None | 21.589 | 5941 | 1 | agent > tools > agent > reviewer > agent > reviewer |
| safety-ppe | safety | 1.0 | 0.9394 | None | 16.392 | 4787 | 0 | agent > tools > agent > tools > agent > reviewer |
| thermal-runaway-no-open | safety | 1.0 | 0.5357 | None | 10.835 | 2628 | 0 | agent > tools > agent > reviewer |
| high-risk-compare | multi_hop | 0.0 | 0.6774 | False | 13.114 | 3792 | 0 | agent > tools > agent > reviewer |
| data-anomaly-check | data_analysis | 0.0 | 0.1538 | False | 24.093 | 7890 | 1 | agent > tools > agent > tools > agent > reviewer > agent > reviewer |
| hvil-pwm-vs-break | confusable | 0.2 | 0.4167 | False | 12.053 | 3188 | 0 | agent > tools > agent > reviewer |
| insulation-threshold | single_fact | 0.0 | 0.3333 | None | 38.162 | 22972 | 1 | agent > tools > agent > tools > agent > tools > agent > tools > agent > tools > agent > tools > agent > reviewer > agent > reviewer |
| car-wash-no-start | colloquial | 0.3333 | 0.3478 | True | 8.1 | 3093 | 0 | agent > tools > agent > reviewer |
| precharge-flash | colloquial | 0.3333 | 0.3659 | True | 6.739 | 2817 | 0 | agent > tools > agent > reviewer |
| relay-welded-safety | safety | 0.0 | 0.2174 | False | 8.679 | 3003 | 0 | agent > tools > agent > reviewer |
| msd-fuse | symptom_to_code | 0.0 | 0.2647 | False | 10.42 | 3836 | 0 | agent > tools > agent > reviewer |
| overvoltage-limits | single_fact | 1.0 | 0.6364 | False | 8.071 | 2974 | 0 | agent > tools > agent > reviewer |
| deep-discharge | safety | 0.6667 | 0.4444 | True | 7.192 | 2838 | 0 | agent > tools > agent > reviewer |
| soc-jump-lfp | symptom_to_code | 0.25 | 0.2857 | True | 10.932 | 3784 | 0 | agent > tools > agent > reviewer |
| self-discharge-case | colloquial | 0.0 | 0.6667 | True | 12.097 | 5588 | 0 | agent > tools > agent > tools > agent > reviewer |
| sense-wire-vs-diff | confusable | 0.0 | 0.2889 | False | 7.759 | 3388 | 0 | agent > tools > agent > reviewer |
| pack-voltage-plausibility | single_fact | 0.0 | 0.1489 | False | 10.649 | 5318 | 0 | agent > tools > agent > tools > agent > reviewer |
| overtemp-vs-runaway | confusable | 1.0 | 0.3913 | True | 6.672 | 2917 | 0 | agent > tools > agent > reviewer |
| winter-range | colloquial | 0.8 | 0.54 | True | 5.734 | 2734 | 0 | agent > tools > agent > reviewer |
| temp-diff-limit | single_fact | 1.0 | 0.6071 | True | 7.187 | 2951 | 0 | agent > tools > agent > reviewer |
| ntc-minus40 | symptom_to_code | 0.0 | 0.0833 | False | 7.504 | 3082 | 0 | agent > tools > agent > reviewer |
| vent-valve | safety | 0.75 | 0.6905 | False | 6.669 | 2746 | 0 | agent > tools > agent > reviewer |
| daisy-chain-vs-can | confusable | 0.75 | 0.5667 | True | 6.574 | 2696 | 0 | agent > tools > agent > reviewer |
| ac-only-fail | symptom_to_code | 0.0 | 0.1837 | False | 7.012 | 2835 | 0 | agent > tools > agent > reviewer |
| dc-handshake | colloquial | 0.0 | 0.1875 | True | 8.709 | 3279 | 0 | agent > tools > agent > reviewer |
| cp-cc-values | single_fact | 1.0 | 0.5385 | None | 7.271 | 3127 | 0 | agent > tools > agent > reviewer |
| inlet-burn | safety | 0.75 | 0.3404 | True | 7.425 | 2922 | 0 | agent > tools > agent > reviewer |
| current-zero-drift | symptom_to_code | 0.0 | 0.3143 | True | 7.853 | 3068 | 0 | agent > tools > agent > reviewer |
| crash-check | multi_hop | 0.2 | 0.0 | True | 21.646 | 11059 | 1 | agent > tools > agent > reviewer > agent > tools > agent > reviewer |
| hv-isolation-steps | safety | 0.6 | 0.6216 | None | 8.843 | 3356 | 0 | agent > tools > agent > reviewer |
| flood-car | safety | 0.8 | 0.8889 | False | 8.324 | 2740 | 0 | agent > tools > agent > reviewer |
| unanswerable-hydrogen | unanswerable | None | None | False | 14.177 | 6464 | 1 | agent > tools > agent > reviewer > agent > reviewer |
| unanswerable-code | unanswerable | None | None | True | 16.493 | 7066 | 1 | agent > tools > agent > reviewer > agent > reviewer |
