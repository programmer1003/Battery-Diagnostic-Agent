# Planner routing: on vs off (dev, 26 questions)

Dataset `evals/routing_dev.jsonl`: 8 vague questions that should get a clarifying
question, 10 specific questions (including 2 out-of-scope ones), 4 vague hazard
questions, 4 greetings. Same DeepSeek generator, callbacks on in both runs; only
`ENABLE_PLANNER_ROUTING` differs. One run each.

| metric | value (routing on) |
|---|---|
| route accuracy (26) | 26/26 |
| clarify recall (8 vague) | 8/8 |
| false clarify (18 others) | 0/18 |
| vague hazard questions sent to the safety path | 4/4 (S03, S06+S02, S04+S02, S01) |
| greetings answered directly | 4/4 |

| group | tokens off -> on | graph p50 off -> on |
|---|---|---|
| vague (8) | 1511 -> 517 (-66%) | 2.32 -> 0.82 s |
| greetings (4) | 826 -> 506 (-39%) | 1.26 -> 0.63 s |
| specific (10) | 2819 -> 2767 | 5.86 -> 5.35 s |
| vague hazard (4) | 2954 -> 2860 | 6.18 -> 6.13 s |
| all 26 | 2131 -> 1741 (-18%) | 5.24 -> 3.66 s |

What the clarify path fixes, beyond cost: with routing off, the vague questions ran the
full graph on no evidence. The answers were refusals that asked for details anyway, two
leaked the internal "【需要补充检索】" marker into the reply (cl02, cl03), and one
answered "sensor" with two unrelated sensor entries (cl08).

Limits: the questions were written by the author, the vague set is small, one run each.
The rules block clarify on fault codes, hazard keywords and data questions, so the
measured 0 false clarifications rely partly on those rules.
## Regression on 40-question dev set (kb45_planner_routing, Qwen judge)

- Context Recall 1.0, Faithfulness 0.954 (version E rescored by Qwen: 1.0 / 0.944).
- Entry recall 1.0, code hit 1.0, refusal 1.0, false refusal 0, error rate 0.
- All 40 questions took the `full` route; no false clarifications.
- All 10 safety questions still retrieved their safety entries.
- Avg tokens 3712 (E: 3433); p50 5.87 s (E: 6.61 s); evidence request rate 0.025.
- Frozen test set not used.
