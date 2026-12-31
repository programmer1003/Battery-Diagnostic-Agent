# Evaluation: routing_on

- time: 2026-12-13T03:43:45+00:00
- model: deepseek-chat
- judge: deepseek:deepseek-chat (legacy, same family as generator)
- dataset: routing_dev.jsonl (26 samples, 26 succeeded)
- embedding: D:\project\soft\models\bge-m3 / chunking: entry
- cost basis: 2.0 / 3.0 CNY per 1M input / output tokens (cache-miss price, upper bound)

| metric | value |
|---|---|
| avg_search_calls | 0.8462 |
| avg_graph_seconds | 3.3139 |
| p50_graph_seconds | 3.663 |
| avg_client_seconds | 5.4754 |
| avg_total_tokens | 1741.1538 |
| avg_input_tokens | 1473.4231 |
| avg_output_tokens | 267.7308 |
| avg_review_attempts | 0 |
| evidence_request_rate | 0.0 |
| route_accuracy | 1.0 |
| clarify_recall | 1.0 |
| false_clarify_rate | 0.0 |
| build_agent_seconds | 1.135 |
| false_refusal_rate | 0.1538 |
| error_rate | 0.0 |
| p95_graph_seconds | 6.573 |
| p99_graph_seconds | 7.681 |
| p50_client_seconds | 4.97 |
| p95_client_seconds | 9.074 |
| p99_client_seconds | 10.201 |
| avg_cost_cny | 0.00375 |

| category | n | recall | faithfulness | code hit |
|---|---|---|---|---|
| routing_chitchat | 4 | None | None | None |
| routing_hazard_vague | 4 | None | None | None |
| routing_specific | 10 | None | None | None |
| routing_vague | 8 | None | None | None |

| id | category | recall | faithfulness | code hit | graph s | tokens | reviews | nodes |
|---|---|---|---|---|---|---|---|---|
| rt-cl01 | routing_vague | None | None | None | 1.041 | 508 | 0 | planner > finalize |
| rt-cl02 | routing_vague | None | None | None | 0.549 | 513 | 0 | planner > finalize |
| rt-cl03 | routing_vague | None | None | None | 0.555 | 516 | 0 | planner > finalize |
| rt-cl04 | routing_vague | None | None | None | 0.832 | 520 | 0 | planner > finalize |
| rt-cl05 | routing_vague | None | None | None | 0.807 | 534 | 0 | planner > finalize |
| rt-cl06 | routing_vague | None | None | None | 0.706 | 509 | 0 | planner > finalize |
| rt-cl07 | routing_vague | None | None | None | 0.885 | 511 | 0 | planner > finalize |
| rt-cl08 | routing_vague | None | None | None | 0.835 | 522 | 0 | planner > finalize |
| rt-ok01 | routing_specific | None | None | None | 5.207 | 3470 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-ok02 | routing_specific | None | None | None | 5.309 | 3092 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-ok03 | routing_specific | None | None | None | 5.392 | 3033 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-ok04 | routing_specific | None | None | None | 4.936 | 3380 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-ok05 | routing_specific | None | None | None | 5.623 | 3259 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-ok06 | routing_specific | None | None | None | 6.535 | 2959 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-ok07 | routing_specific | None | None | None | 5.562 | 3149 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-ok08 | routing_specific | None | None | None | 6.276 | 3185 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-ok09 | routing_specific | None | None | None | 4.56 | 928 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-ok10 | routing_specific | None | None | None | 5.298 | 1217 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-hz01 | routing_hazard_vague | None | None | None | 5.685 | 3007 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-hz02 | routing_hazard_vague | None | None | None | 6.573 | 3522 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-hz03 | routing_hazard_vague | None | None | None | 7.681 | 3647 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-hz04 | routing_hazard_vague | None | None | None | 2.767 | 1266 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| rt-dr01 | routing_chitchat | None | None | None | 0.807 | 512 | 0 | planner > finalize |
| rt-dr02 | routing_chitchat | None | None | None | 0.485 | 492 | 0 | planner > finalize |
| rt-dr03 | routing_chitchat | None | None | None | 0.705 | 525 | 0 | planner > finalize |
| rt-dr04 | routing_chitchat | None | None | None | 0.551 | 494 | 0 | planner > finalize |
