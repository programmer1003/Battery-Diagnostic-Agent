"""Multi-agent graph behaviour with scripted LLMs.

The retriever is real (BM25 over the demo manual, keyword reranker, no vectors);
only the two LLMs are replaced, so routing, pinning, safety rules, the review
loop and per-turn resets are all exercised end to end through LangGraph.
"""

import json
import unittest
from pathlib import Path

import pandas as pd
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from agents import MAX_EVIDENCE_REQUESTS, MAX_REVIEW_RETRIES, build_diagnosis_graph, turn_contexts
from chunking import split_by_entry
from retrieval import HybridRetriever, build_documents, tokenize_zh

ROOT = Path(__file__).parents[1]
DOCS = build_documents(split_by_entry(
    (ROOT / "Battery_RAG" / "battery_manual_full.txt").read_text(encoding="utf-8"), max_chars=800))
FAULT_CSV = ROOT / "evals" / "fixtures" / "fault_battery.csv"


class KeywordReranker:
    def predict(self, pairs):
        out = []
        for query, text in pairs:
            tokens = set(tokenize_zh(query))
            out.append(sum(tok in text.lower() for tok in tokens) / max(len(tokens), 1))
        return out


class ScriptedLLM:
    """Returns queued replies (str or callable(messages) -> str) and records prompts."""

    def __init__(self, replies=None, default=""):
        self.replies = list(replies or [])
        self.default = default
        self.prompts = []

    def invoke(self, messages):
        self.prompts.append("\n".join(str(m.content) for m in messages))
        reply = self.replies.pop(0) if self.replies else self.default
        content = reply(messages) if callable(reply) else reply
        return AIMessage(content=content, usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15})


def plan(**kw):
    base = {"need_data": False, "need_retrieval": True, "need_safety": False, "search_query": "", "reason": "test",
            "clarify": "", "reply": ""}
    base.update(kw)
    return json.dumps(base, ensure_ascii=False)


PASS = json.dumps({"verdict": "PASS", "issues": []})


def build(json_replies, draft_replies, data=None, checkpointer=None):
    retriever = HybridRetriever(DOCS, vectorstore=None, reranker=KeywordReranker(), k=5, top_k=3, min_score=0.3)
    json_llm, llm = ScriptedLLM(json_replies, default=PASS), ScriptedLLM(draft_replies)
    graph = build_diagnosis_graph(
        retriever=retriever, llm=llm, json_llm=json_llm,
        load_data=lambda _sid: (data, {}) if data is not None else (None, {}),
        has_data=lambda _sid: data is not None,
        model=None, checkpointer=checkpointer or InMemorySaver(),
    )
    return graph, llm, json_llm


def run(graph, query, thread="t1"):
    config = {"configurable": {"thread_id": thread, "session_id": "s1"}, "recursion_limit": 40}
    graph.invoke({"query": query, "messages": [HumanMessage(content=query)]}, config)
    return graph.get_state(config).values


def nodes(state):
    return [step["agent"] for step in state["trace"]]


class PlannerTests(unittest.TestCase):
    def test_fault_code_forces_retrieval_even_if_planner_says_no(self):
        graph, _, _ = build([plan(need_retrieval=False)], ["P3001 高压互锁故障（来源：P3001），按 S02 断电验电（来源：S02）"])
        state = run(graph, "P3001 是什么故障")
        self.assertTrue(state["plan"]["need_retrieval"])
        self.assertIn("fault code in question", state["plan"]["overrides"])
        self.assertIn("P3001", [e["entry_id"] for e in state["retrieval_result"]["entries"]])

    def test_data_request_without_upload_skips_analyst(self):
        graph, _, _ = build([plan(need_data=True, need_retrieval=False)], ["你好"])
        state = run(graph, "分析我上传的数据")
        self.assertFalse(state["plan"]["need_data"])
        self.assertEqual(state["data_evidence"]["status"], "skipped")

    def test_unparseable_plan_falls_back_to_retrieval_rules(self):
        graph, _, _ = build(["not json"], ["手册未覆盖该问题，无法依据手册回答"])
        state = run(graph, "电池包绝缘电阻低怎么办")
        self.assertEqual(state["plan"]["source"], "rules")
        self.assertTrue(state["plan"]["need_retrieval"])


@unittest.skipUnless(FAULT_CSV.exists(), "run evals/make_fixtures.py to create the fault CSV")
class DataToRetrievalTests(unittest.TestCase):
    def test_data_entries_are_pinned_and_raise_safety(self):
        frame = pd.read_csv(FAULT_CSV)
        draft = "疑似热失控（来源：数据分析）。按 S03 立即切断高压（来源：S03），参考 P3102、P3201（来源：P3201）。"
        graph, _, _ = build([plan(need_data=True)], [draft], data=frame)
        state = run(graph, "分析我上传的数据是否异常")
        found = state["data_evidence"]["candidate_entries"]
        self.assertEqual(set(found), {"P3102", "P3201", "热失控预警"})
        retrieved = [e["entry_id"] for e in state["retrieval_result"]["entries"]]
        for entry in found:
            self.assertIn(entry, retrieved)
        self.assertEqual(state["safety_report"]["risk_level"], "critical")
        self.assertIn("S03", state["safety_report"]["required_entries"])
        contexts = turn_contexts(state)
        self.assertTrue(any("数据分析报告" in c for c in contexts))


    def test_symptom_question_does_not_analyse_attached_data(self):
        frame = pd.read_csv(FAULT_CSV)
        graph, _, _ = build([plan(need_data=True, search_query="温度传感器 -40")],
                            ["NTC 故障（来源：P3204）"], data=frame)
        state = run(graph, "BMS 里有个测温点一直显示零下 40 度，这是怎么回事")
        self.assertFalse(state["plan"]["need_data"])
        self.assertIn("question does not refer to uploaded data", state["plan"]["overrides"])
        self.assertIn("P3204", [e["entry_id"] for e in state["retrieval_result"]["entries"]])

    def test_data_pins_do_not_push_out_question_entries(self):
        frame = pd.read_csv(FAULT_CSV)
        graph, _, _ = build([plan(need_data=True, search_query="P3001 高压互锁")],
                            ["稿（来源：P3001）S03（来源：S03）"], data=frame)
        state = run(graph, "结合我上传的数据看看 P3001 高压互锁故障")
        retrieved = [e["entry_id"] for e in state["retrieval_result"]["entries"]]
        self.assertIn("P3001", retrieved)
        for entry in ("P3102", "P3201", "热失控预警"):
            self.assertIn(entry, retrieved)


class SafetyTests(unittest.TestCase):
    def test_smoke_keyword_requires_s03(self):
        graph, _, _ = build([plan(need_safety=True, search_query="冒烟")], ["按 S03 处置（来源：S03）"])
        state = run(graph, "电池包冒烟了怎么办")
        self.assertEqual(state["safety_report"]["risk_level"], "critical")
        self.assertIn("S03", state["safety_report"]["required_entries"])

    def test_finalize_prepends_missing_safety_entries(self):
        # Every draft omits S03, so all retries fail and finalize must add it.
        graph, _, _ = build([plan(need_safety=True, search_query="冒烟")], ["先拆开电池包检查"] * 5)
        state = run(graph, "电池包冒烟了怎么办")
        self.assertTrue(state["final_answer"].startswith("【强制安全措施（来源：S03）】"))
        self.assertEqual(state["trace"][-1]["safety_prepended"], ["S03"])


class ReviewLoopTests(unittest.TestCase):
    def test_reject_then_pass(self):
        reject = json.dumps({"verdict": "REJECT", "issues": ["缺少维修步骤"]}, ensure_ascii=False)
        graph, llm, _ = build([plan(), reject, PASS], ["初稿（来源：P3001），按 S02 断电验电（来源：S02）", "修改稿（来源：P3001），按 S02 断电验电（来源：S02）"])
        state = run(graph, "P3001 怎么维修")
        self.assertEqual(nodes(state).count("diagnosis"), 2)
        self.assertEqual(state["review_attempts"], 1)
        self.assertEqual(state["final_answer"], "修改稿（来源：P3001），按 S02 断电验电（来源：S02）")
        self.assertIn("缺少维修步骤", llm.prompts[1])

    def test_retries_are_capped(self):
        reject = json.dumps({"verdict": "REJECT", "issues": ["不合格"]}, ensure_ascii=False)
        graph, _, _ = build([plan()] + [reject] * 10, ["稿（来源：P3001），按 S02 断电验电（来源：S02）"] * 10)
        state = run(graph, "P3001 怎么维修")
        self.assertEqual(nodes(state).count("diagnosis"), MAX_REVIEW_RETRIES + 1)
        self.assertEqual(nodes(state)[-1], "finalize")

    def test_invented_code_is_rejected_by_rules(self):
        graph, _, json_llm = build([plan()], ["参考 P9999（来源：P3001），按 S02 断电验电（来源：S02）", "已修正（来源：P3001），按 S02 断电验电（来源：S02）"])
        state = run(graph, "P3001 怎么维修")
        first_review = [s for s in state["trace"] if s["agent"] == "reviewer"][0]
        self.assertEqual(first_review["stage"], "rules")
        self.assertIn("P9999", first_review["issues"][0])
        self.assertEqual(state["final_answer"], "已修正（来源：P3001），按 S02 断电验电（来源：S02）")

    def test_code_in_prose_is_not_a_citation(self):
        graph, _, json_llm = build([plan()], ["P3001 需检查 MSD，按 S02 断电验电",
                                              "P3001 需检查 MSD（来源：P3001），按 S02 断电验电（来源：S02）"])
        state = run(graph, "P3001 怎么维修")
        first = [s for s in state["trace"] if s["agent"] == "reviewer"][0]
        self.assertEqual((first["verdict"], first["stage"]), ("REJECT", "rules"))
        self.assertEqual(state["review_attempts"], 1)

    def test_no_evidence_requires_refusal(self):
        graph, _, _ = build([plan(search_query="量子曲率引擎跃迁")],
                            ["建议检查线束", "手册未覆盖该问题，无法依据手册回答"])
        state = run(graph, "量子曲率引擎跃迁")
        self.assertTrue(state["retrieval_result"]["no_evidence"])
        self.assertIn("未覆盖", state["final_answer"])
        self.assertEqual(state["review_attempts"], 1)


QUESTION = "P3001 高压互锁故障怎么处理"


class CallbackRoutingTests(unittest.TestCase):
    """Agents calling each other back: Diagnosis asks Retrieval, Reviewer routes a rejection."""

    def test_diagnosis_requests_evidence_then_answers(self):
        graph, llm, _ = build([plan(search_query="P3001 高压互锁")],
                              ["【需要补充检索】绝缘电阻",
                               "P3001 检查互锁（来源：P3001），绝缘检查（来源：P3002），按 S02 断电验电（来源：S02）"])
        state = run(graph, QUESTION)
        first = [s for s in state["trace"] if s["agent"] == "retrieval"][0]
        self.assertNotIn("P3002", first["entries"])
        self.assertEqual(nodes(state), ["planner", "data_analyst", "retrieval", "safety", "diagnosis",
                                        "retrieval", "safety", "diagnosis", "reviewer", "finalize"])
        extra = [s for s in state["trace"] if s["agent"] == "retrieval"][1]
        self.assertEqual((extra["supplementary"], extra["requested_by"]), (True, "diagnosis"))
        self.assertIn("P3002", extra["entries"])
        self.assertIn("P3002", [e["entry_id"] for e in state["retrieval_result"]["entries"]])
        self.assertIn("P3001", [e["entry_id"] for e in state["retrieval_result"]["entries"]])
        self.assertIn("补充检索：绝缘电阻", llm.prompts[1])
        self.assertEqual(state["evidence_requests"], 1)
        self.assertEqual(state["review_attempts"], 0)

    def test_second_request_is_not_offered(self):
        graph, llm, _ = build([plan(search_query="P3001 高压互锁")],
                              ["【需要补充检索】绝缘电阻", "【需要补充检索】再查一次",
                               "稿（来源：P3001），按 S02 断电验电（来源：S02）"])
        state = run(graph, QUESTION)
        self.assertEqual(nodes(state).count("retrieval"), 1 + MAX_EVIDENCE_REQUESTS)
        self.assertNotIn("【补充检索】如果", llm.prompts[1])
        first_review = [s for s in state["trace"] if s["agent"] == "reviewer"][0]
        self.assertEqual((first_review["verdict"], first_review["stage"]), ("REJECT", "rules"))
        self.assertIn("不能再申请补充检索", first_review["issues"][0])
        self.assertEqual(state["final_answer"], "稿（来源：P3001），按 S02 断电验电（来源：S02）")

    def test_reviewer_routes_missing_evidence_to_retrieval(self):
        reject = json.dumps({"verdict": "REJECT", "issues": ["证据没有绝缘电阻阈值"],
                             "missing_evidence": "绝缘电阻"}, ensure_ascii=False)
        graph, llm, _ = build([plan(search_query="P3001 高压互锁"), reject, PASS],
                              ["稿一（来源：P3001），按 S02 断电验电（来源：S02）",
                               "稿二（来源：P3001、P3002），按 S02 断电验电（来源：S02）"])
        state = run(graph, QUESTION)
        self.assertEqual(nodes(state), ["planner", "data_analyst", "retrieval", "safety", "diagnosis", "reviewer",
                                        "retrieval", "safety", "diagnosis", "reviewer", "finalize"])
        review = [s for s in state["trace"] if s["agent"] == "reviewer"][0]
        self.assertEqual(review["route"], "retrieval")
        extra = [s for s in state["trace"] if s["agent"] == "retrieval"][1]
        self.assertEqual(extra["requested_by"], "reviewer")
        self.assertIn("P3002", [e["entry_id"] for e in state["retrieval_result"]["entries"]])
        self.assertIn("证据没有绝缘电阻阈值", llm.prompts[1])
        self.assertIn("补充检索：绝缘电阻", llm.prompts[1])
        self.assertEqual(state["review_attempts"], 1)
        self.assertTrue(state["final_answer"].startswith("稿二"))

    def test_request_marker_never_reaches_user(self):
        graph, _, _ = build([plan(search_query="P3001 高压互锁")],
                            ["【需要补充检索】绝缘电阻"] + ["稿（来源：P3001），按 S02 断电验电（来源：S02）\n【需要补充检索】再查"] * 3)
        state = run(graph, QUESTION)
        self.assertNotIn("需要补充检索", state["final_answer"])
        self.assertIn("稿（来源：P3001）", state["final_answer"])

    def test_reviewer_routes_to_diagnosis_once_budget_is_spent(self):
        reject = json.dumps({"verdict": "REJECT", "issues": ["缺证据"], "missing_evidence": "绝缘电阻"},
                            ensure_ascii=False)
        graph, _, _ = build([plan(search_query="P3001 高压互锁")] + [reject] * 5,
                            ["稿（来源：P3001），按 S02 断电验电（来源：S02）"] * 5)
        state = run(graph, "P3001 怎么维修")
        routes = [s["route"] for s in state["trace"] if s["agent"] == "reviewer"]
        self.assertEqual(routes, ["retrieval", "diagnosis", "finalize"])
        self.assertEqual(nodes(state).count("diagnosis"), MAX_REVIEW_RETRIES + 1)
        self.assertEqual(state["evidence_requests"], MAX_EVIDENCE_REQUESTS)

    def test_chitchat_is_not_offered_a_request(self):
        graph, llm, _ = build([plan(need_retrieval=False)], ["不客气"])
        state = run(graph, "谢谢")
        self.assertNotIn("【补充检索】如果", llm.prompts[0])
        self.assertEqual(nodes(state), ["planner", "data_analyst", "retrieval", "safety", "diagnosis",
                                        "reviewer", "finalize"])

    def test_request_after_no_evidence_drops_refusal_notice(self):
        graph, llm, _ = build([plan(search_query="量子曲率引擎跃迁")],
                              ["【需要补充检索】MSD 熔断器", "MSD 检查（来源：P3007）"])
        state = run(graph, "量子曲率引擎跃迁时 MSD 熔断器怎么查")
        self.assertFalse(state["retrieval_result"]["no_evidence"])
        self.assertNotIn("未检索到相关证据", state["retrieval_result"]["evidence_text"])
        self.assertIn("P3007", state["retrieval_result"]["evidence_text"])


class PlannerRoutingTests(unittest.TestCase):
    def test_greeting_takes_direct_path(self):
        graph, llm, _ = build([plan(need_retrieval=False, reply="你好，我是电池诊断助手。")], [])
        state = run(graph, "你好")
        self.assertEqual(nodes(state), ["planner", "finalize"])
        self.assertEqual(state["plan"]["route"], "direct")
        self.assertEqual(state["plan"]["complexity"], "simple")
        self.assertEqual(state["final_answer"], "你好，我是电池诊断助手。")
        self.assertEqual(llm.prompts, [])

    def test_battery_question_never_direct(self):
        graph, llm, _ = build([plan(need_retrieval=False, reply="正常现象")], ["低温限流（来源：P3202）"])
        state = run(graph, "冬天充电慢正常吗")
        self.assertEqual(state["plan"]["route"], "full")
        self.assertTrue(state["plan"]["need_retrieval"])
        self.assertIn("battery question cannot take the direct path", state["plan"]["overrides"])
        self.assertIn("retrieval", [s["agent"] for s in state["trace"] if not s.get("skipped")])
        self.assertNotEqual(state["final_answer"], "正常现象")

    def test_vague_question_is_clarified(self):
        graph, llm, _ = build([plan(clarify="请问仪表上显示的是哪个故障码，或者具体有什么现象？")], [])
        state = run(graph, "车坏了怎么办")
        self.assertEqual(nodes(state), ["planner", "finalize"])
        self.assertEqual(state["plan"]["route"], "clarify")
        self.assertIn("故障码", state["final_answer"])
        self.assertEqual(llm.prompts, [])

    def test_hazard_is_never_clarified(self):
        graph, _, _ = build([plan(need_safety=True, search_query="冒烟", clarify="请问具体哪里冒烟？")],
                            ["按 S03 处置（来源：S03）"])
        state = run(graph, "车冒烟了怎么办")
        self.assertEqual(state["plan"]["route"], "full")
        self.assertIn("clarify blocked: hazard, fault code or data question", state["plan"]["overrides"])
        self.assertIn("S03", state["safety_report"]["required_entries"])

    def test_fault_code_is_never_clarified(self):
        graph, _, _ = build([plan(search_query="P3001", clarify="请问是什么车型？")],
                            ["P3001（来源：P3001），按 S02 断电验电（来源：S02）"])
        state = run(graph, "P3001 怎么办")
        self.assertEqual(state["plan"]["route"], "full")

    def test_data_question_without_upload_asks_for_csv(self):
        graph, llm, _ = build([plan(need_data=True, need_retrieval=False)], [])
        state = run(graph, "分析我上传的数据")
        self.assertEqual(state["plan"]["route"], "clarify")
        self.assertIn("CSV", state["final_answer"])
        self.assertEqual(llm.prompts, [])

    def test_compound_question_gets_larger_budget(self):
        graph, _, _ = build([plan(search_query="P3001 高压互锁")], ["稿（来源：P3001），按 S02 断电验电（来源：S02）"])
        state = run(graph, "P3001 怎么查？另外 MSD 熔断器怎么判断？")
        self.assertEqual(state["plan"]["complexity"], "complex")
        self.assertEqual(state["plan"]["evidence_budget"], MAX_EVIDENCE_REQUESTS + 1)

    def test_single_question_is_standard(self):
        graph, _, _ = build([plan(search_query="P3001")], ["稿（来源：P3001），按 S02 断电验电（来源：S02）"])
        state = run(graph, "P3001 怎么维修")
        self.assertEqual(state["plan"]["complexity"], "standard")
        self.assertEqual(state["plan"]["evidence_budget"], MAX_EVIDENCE_REQUESTS)

    def test_routing_off_runs_full_path(self):
        retriever = HybridRetriever(DOCS, vectorstore=None, reranker=KeywordReranker(), k=5, top_k=3, min_score=0.3)
        json_llm = ScriptedLLM([plan(need_retrieval=False, reply="你好")], default=PASS)
        llm = ScriptedLLM(["你好"])
        graph = build_diagnosis_graph(retriever=retriever, llm=llm, json_llm=json_llm,
                                      load_data=lambda _sid: (None, {}), has_data=lambda _sid: False,
                                      checkpointer=InMemorySaver(), planner_routing=False)
        state = run(graph, "你好")
        self.assertEqual(state["plan"]["route"], "full")
        self.assertEqual(len(llm.prompts), 1)

    def test_clarify_then_answer_keeps_history(self):
        graph, _, _ = build([plan(clarify="请问是哪个故障码？"), plan(search_query="P3001 高压互锁")],
                            ["P3001（来源：P3001），按 S02 断电验电（来源：S02）"])
        first = run(graph, "车报了个故障码", thread="cl")
        self.assertEqual(first["plan"]["route"], "clarify")
        second = run(graph, "P3001", thread="cl")
        self.assertEqual(second["plan"]["route"], "full")
        self.assertEqual(len(second["messages"]), 4)
        self.assertIn("P3001", [e["entry_id"] for e in second["retrieval_result"]["entries"]])


class TurnIsolationTests(unittest.TestCase):
    def test_second_turn_resets_per_turn_state(self):
        reject = json.dumps({"verdict": "REJECT", "issues": ["x"]})
        graph, _, _ = build([plan(), reject, PASS, plan(need_retrieval=False), ],
                            ["稿一（来源：P3001），按 S02 断电验电（来源：S02）", "稿二（来源：P3001），按 S02 断电验电（来源：S02）", "不客气"])
        first = run(graph, "P3001 怎么维修", thread="iso")
        self.assertEqual(first["review_attempts"], 1)
        second = run(graph, "谢谢", thread="iso")
        self.assertEqual(second["review_attempts"], 0)
        self.assertEqual(second["evidence_requests"], 0)
        self.assertTrue(second["retrieval_result"]["skipped"])
        self.assertEqual(nodes(second)[0], "planner")
        self.assertNotIn("稿二", "".join(turn_contexts(second)))
        # Conversation history keeps both turns: 2 questions and 2 answers.
        self.assertEqual(len(second["messages"]), 4)

    def test_follow_up_is_reranked_on_resolved_query(self):
        graph, _, _ = build([plan(search_query="P3001 高压互锁"), PASS,
                             plan(search_query="P3001 高压互锁 维修步骤"), PASS],
                            ["稿（来源：P3001），按 S02 断电验电（来源：S02）"] * 2)
        run(graph, "P3001 是什么", thread="fu")
        second = run(graph, "那第一步怎么做", thread="fu")
        self.assertFalse(second["retrieval_result"]["no_evidence"])
        self.assertIn("P3001", [e["entry_id"] for e in second["retrieval_result"]["entries"]])
        self.assertTrue([s for s in second["trace"] if s["agent"] == "retrieval"][0]["follow_up"])


if __name__ == "__main__":
    unittest.main()