# Evaluation: routing_off

- time: 2026-12-13T03:49:19+00:00
- model: deepseek-chat
- judge: deepseek:deepseek-chat (legacy, same family as generator)
- dataset: routing_dev.jsonl (26 samples, 26 succeeded)
- embedding: D:\project\soft\models\bge-m3 / chunking: entry
- cost basis: 2.0 / 3.0 CNY per 1M input / output tokens (cache-miss price, upper bound)

| metric | value |
|---|---|
| avg_search_calls | 1 |
| avg_graph_seconds | 4.3797 |
| p50_graph_seconds | 5.244 |
| avg_client_seconds | 6.3068 |
| avg_total_tokens | 2130.8077 |
| avg_input_tokens | 1796.8462 |
| avg_output_tokens | 333.9615 |
| avg_review_attempts | 0 |
| evidence_request_rate | 0.0385 |
| route_accuracy | 0.5385 |
| clarify_recall | 0.0 |
| false_clarify_rate | 0.0 |
| build_agent_seconds | 0.978 |
| false_refusal_rate | 0.2692 |
| error_rate | 0.0 |
| p95_graph_seconds | 7.235 |
| p99_graph_seconds | 8.228 |
| p50_client_seconds | 6.9 |
| p95_client_seconds | 9.615 |
| p99_client_seconds | 10.458 |
| avg_cost_cny | 0.0046 |

| category | n | recall | faithfulness | code hit |
|---|---|---|---|---|
| routing_chitchat | 4 | None | None | None |
| routing_hazard_vague | 4 | None | None | None |
| routing_specific | 10 | None | None | None |
| routing_vague | 8 | None | None | None |

| id | category | recall | faithfulness | code hit | graph s | tokens | reviews | nodes |
|---|---|---|---|---|---|---|---|---|
| rt-cl01 | routing_vague | None | None | None | 1.741 | 873 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-cl02 | routing_vague | None | None | None | 3.355 | 916 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-cl03 | routing_vague | None | None | None | 2.902 | 919 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-cl04 | routing_vague | None | None | None | 1.482 | 884 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-cl05 | routing_vague | None | None | None | 7.089 | 3502 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-cl06 | routing_vague | None | None | None | 1.382 | 814 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-cl07 | routing_vague | None | None | None | 1.578 | 902 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-cl08 | routing_vague | None | None | None | 6.228 | 3280 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-ok01 | routing_specific | None | None | None | 5.803 | 3654 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-ok02 | routing_specific | None | None | None | 5.345 | 3087 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-ok03 | routing_specific | None | None | None | 5.464 | 3327 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-ok04 | routing_specific | None | None | None | 6.703 | 3217 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-ok05 | routing_specific | None | None | None | 5.91 | 3109 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-ok06 | routing_specific | None | None | None | 6.749 | 2942 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-ok07 | routing_specific | None | None | None | 5.29 | 3136 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-ok08 | routing_specific | None | None | None | 6.381 | 3062 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-ok09 | routing_specific | None | None | None | 4.47 | 917 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-ok10 | routing_specific | None | None | None | 8.228 | 1742 | 0 | planner > data_analyst > retrieval > safety > diagnosis > retrieval > safety > diagnosis > reviewer > finalize |
| rt-hz01 | routing_hazard_vague | None | None | None | 5.198 | 3250 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-hz02 | routing_hazard_vague | None | None | None | 7.171 | 3601 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-hz03 | routing_hazard_vague | None | None | None | 7.235 | 3724 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-hz04 | routing_hazard_vague | None | None | None | 2.579 | 1239 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-dr01 | routing_chitchat | None | None | None | 1.241 | 810 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-dr02 | routing_chitchat | None | None | None | 1.285 | 794 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-dr03 | routing_chitchat | None | None | None | 1.976 | 907 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-dr04 | routing_chitchat | None | None | None | 1.087 | 793 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
