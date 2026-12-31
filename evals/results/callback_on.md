# Evaluation: callback_on

- time: 2026-12-12T17:16:35+00:00
- model: deepseek-chat
- judge: deepseek:deepseek-chat (legacy, same family as generator)
- dataset: callback_dev.jsonl (13 samples, 13 succeeded)
- embedding: D:\project\soft\models\bge-m3 / chunking: entry
- cost basis: 2.0 / 3.0 CNY per 1M input / output tokens (cache-miss price, upper bound)

| metric | value |
|---|---|
| code_hit_rate | 0.8462 |
| probe_code_hit_rate | 0.3846 |
| avg_search_calls | 2 |
| avg_graph_seconds | 7.5676 |
| p50_graph_seconds | 6.71 |
| avg_client_seconds | 8.8221 |
| avg_total_tokens | 6019 |
| avg_input_tokens | 5029 |
| avg_output_tokens | 990 |
| avg_review_attempts | 0.3846 |
| evidence_request_rate | 0.3846 |
| all_gold_seen_rate | 0.6923 |
| gold_answered | 0.9231 |
| build_agent_seconds | 1.072 |
| entry_precision | 0.5513 |
| entry_recall | 0.8846 |
| false_refusal_rate | 0.2308 |
| error_rate | 0.0 |
| p95_graph_seconds | 11.032 |
| p99_graph_seconds | 11.032 |
| p50_client_seconds | 7.514 |
| p95_client_seconds | 12.707 |
| p99_client_seconds | 12.707 |
| avg_cost_cny | 0.01303 |

| category | n | recall | faithfulness | code hit |
|---|---|---|---|---|
| compound | 10 | None | None | 0.8 |
| compound_control | 3 | None | None | 1.0 |

| id | category | recall | faithfulness | code hit | graph s | tokens | reviews | nodes |
|---|---|---|---|---|---|---|---|---|
| cb-c04 | compound | None | None | True | 4.595 | 3569 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| cb-c07 | compound | None | None | True | 10.531 | 9511 | 1 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > retrieval > safety > diagnosis > reviewer > finalize |
| cb-t01 | compound | None | None | True | 10.325 | 10602 | 1 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > retrieval > safety > diagnosis > reviewer > finalize |
| cb-t02 | compound | None | None | True | 5.525 | 3608 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| cb-t03 | compound | None | None | False | 6.71 | 4246 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| cb-t05 | compound | None | None | False | 6.215 | 3632 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| cb-t06 | compound | None | None | True | 11.032 | 10060 | 1 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > retrieval > safety > diagnosis > reviewer > finalize |
| cb-s04 | compound | None | None | True | 7.888 | 3680 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| cb-s07 | compound | None | None | True | 9.877 | 8639 | 1 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > retrieval > safety > diagnosis > reviewer > finalize |
| cb-s09 | compound | None | None | True | 9.484 | 9128 | 1 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > retrieval > safety > diagnosis > reviewer > finalize |
| cb-ctrl-c01 | compound_control | None | None | True | 5.852 | 4127 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| cb-ctrl-c06 | compound_control | None | None | True | 4.841 | 3660 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| cb-ctrl-c08 | compound_control | None | None | True | 5.504 | 3785 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
