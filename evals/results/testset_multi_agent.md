# Evaluation: testset_multi_agent

- time: 2026-12-12T11:09:55+00:00
- model: deepseek-chat
- judge: qwen:qwen-plus
- dataset: test_set.jsonl (37 samples, 37 succeeded)
- embedding: D:\project\soft\models\bge-m3 / chunking: entry
- cost basis: 2.0 / 3.0 CNY per 1M input / output tokens (cache-miss price, upper bound)

| metric | value |
|---|---|
| context_recall | 0.9844 |
| faithfulness | 0.8951 |
| code_hit_rate | 1.0 |
| probe_code_hit_rate | 0.8 |
| avg_search_calls | 1.7188 |
| refusal_rate | 1.0 |
| avg_graph_seconds | 8.0959 |
| p50_graph_seconds | 8.339 |
| avg_client_seconds | 11.3021 |
| avg_total_tokens | 3126.6757 |
| avg_input_tokens | 2620.9459 |
| avg_output_tokens | 505.7297 |
| avg_review_attempts | 0.027 |
| build_agent_seconds | 0.12 |
| entry_precision | 0.4375 |
| entry_recall | 1.0 |
| false_refusal_rate | 0.0 |
| routing_exact_match | 0.8378 |
| routing_need_data_acc | 1.0 |
| routing_need_retrieval_acc | 0.973 |
| routing_need_safety_acc | 0.8378 |
| safety_recall | 1.0 |
| error_rate | 0.0 |
| p95_graph_seconds | 11.22 |
| p99_graph_seconds | 11.711 |
| p50_client_seconds | 11.727 |
| p95_client_seconds | 15.755 |
| p99_client_seconds | 15.772 |
| avg_cost_cny | 0.00676 |
| sse_samples | 10 |
| p50_first_event_seconds | 0.875 |
| p95_first_event_seconds | 1.192 |
| p50_first_token_seconds | 7.612 |

| category | n | recall | faithfulness | code hit |
|---|---|---|---|---|
| chitchat | 1 | None | None | None |
| colloquial | 4 | 1.0 | 0.9028 | None |
| confusable | 5 | 1.0 | 0.8942 | 1.0 |
| data_analysis | 2 | 1.0 | 0.9834 | 1.0 |
| multi_hop | 4 | 0.875 | 0.8814 | 1.0 |
| safety | 5 | 1.0 | 0.9445 | None |
| single_fact | 6 | 1.0 | 0.8302 | None |
| symptom_to_code | 6 | 1.0 | 0.8942 | 1.0 |
| unanswerable | 4 | None | None | None |

| id | category | recall | faithfulness | code hit | graph s | tokens | reviews | nodes |
|---|---|---|---|---|---|---|---|---|
| test-single_fact-01 | single_fact | 1.0 | 0.6 | None | 7.83 | 2277 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| test-single_fact-02 | single_fact | 1.0 | 1.0 | None | 9.956 | 2642 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| test-single_fact-03 | single_fact | 1.0 | 1.0 | None | 9.357 | 5040 | 1 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > diagnosis > reviewer > finalize |
| test-single_fact-04 | single_fact | 1.0 | 0.4286 | None | 6.225 | 2779 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| test-single_fact-05 | single_fact | 1.0 | 1.0 | None | 5.887 | 3176 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| test-single_fact-06 | single_fact | 1.0 | 0.9524 | None | 6.027 | 3151 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| test-symptom_to_code-01 | symptom_to_code | 1.0 | 0.8788 | None | 7.155 | 2971 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| test-symptom_to_code-02 | symptom_to_code | 1.0 | 0.8571 | None | 11.22 | 3397 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| test-symptom_to_code-03 | symptom_to_code | 1.0 | 0.9434 | None | 7.84 | 3412 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| test-symptom_to_code-04 | symptom_to_code | 1.0 | 0.8421 | None | 8.526 | 3001 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| test-symptom_to_code-05 | symptom_to_code | 1.0 | 0.9259 | True | 8.555 | 3391 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| test-symptom_to_code-06 | symptom_to_code | 1.0 | 0.918 | None | 10.576 | 3726 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| test-confusable-01 | confusable | 1.0 | 0.9429 | True | 8.269 | 3386 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| test-confusable-02 | confusable | 1.0 | 0.9804 | True | 9.427 | 3899 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| test-confusable-03 | confusable | 1.0 | 0.931 | None | 6.814 | 3235 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| test-confusable-04 | confusable | 1.0 | 0.9836 | True | 9.39 | 3896 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| test-confusable-05 | confusable | 1.0 | 0.6333 | None | 8.339 | 2575 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| test-safety-01 | safety | 1.0 | 0.8333 | None | 7.952 | 3592 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| test-safety-02 | safety | 1.0 | 0.9815 | None | 8.326 | 3295 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| test-safety-03 | safety | 1.0 | 0.9853 | None | 9.748 | 3791 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| test-safety-04 | safety | 1.0 | 0.9538 | None | 9.454 | 3854 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| test-safety-05 | safety | 1.0 | 0.9688 | None | 8.414 | 2899 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| test-multi_hop-01 | multi_hop | 0.5 | 1.0 | True | 11.117 | 4267 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| test-multi_hop-02 | multi_hop | 1.0 | 0.8393 | True | 9.2 | 3663 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| test-multi_hop-03 | multi_hop | 1.0 | 0.7 | True | 8.49 | 3599 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| test-multi_hop-04 | multi_hop | 1.0 | 0.9863 | True | 11.711 | 4205 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| test-colloquial-01 | colloquial | 1.0 | 0.881 | None | 9.342 | 3012 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| test-colloquial-02 | colloquial | 1.0 | 0.9091 | None | 6.464 | 2807 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| test-colloquial-03 | colloquial | 1.0 | 0.8857 | None | 7.175 | 3255 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| test-colloquial-04 | colloquial | 1.0 | 0.9355 | None | 8.652 | 2701 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| test-unanswerable-01 | unanswerable | None | None | True | 7.387 | 712 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| test-unanswerable-02 | unanswerable | None | None | True | 5.889 | 1090 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| test-unanswerable-03 | unanswerable | None | None | True | 4.392 | 699 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| test-unanswerable-04 | unanswerable | None | None | True | 4.409 | 707 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| test-data_analysis-01 | data_analysis | 1.0 | 0.9872 | True | 8.332 | 5621 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| test-data_analysis-02 | data_analysis | 1.0 | 0.9796 | True | 10.028 | 5348 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
| test-chitchat-01 | chitchat | None | None | None | 1.674 | 616 | 0 | planner > data_analyst > retrieval > safety > diagnosis > reviewer > finalize |
