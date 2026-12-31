"""Multi-agent diagnosis graph.

    START -> planner -> data_analyst -> retrieval -> safety -> diagnosis -> reviewer -> PASS -> finalize -> END
                                           ^                     |   ^         |
                                           +-- evidence request -+   +-REJECT--+  (at most 2 retries)
                                           ^                                   |
                                           +----- REJECT, evidence missing ----+

Agents can call each other back, within fixed budgets:
  - Diagnosis may answer with an evidence request instead of a plan when a sub-question
    is not covered by the evidence. Retrieval runs the request, Safety re-assesses the
    enlarged evidence, and Diagnosis writes the plan.
  - Reviewer names where a rejection should go: missing evidence goes back to Retrieval
    (then Safety, then Diagnosis), a badly written plan goes back to Diagnosis.
  - At most MAX_EVIDENCE_REQUESTS supplementary retrievals per turn, shared by both,
    and at most MAX_REVIEW_RETRIES rejections. The graph always terminates.

Agent responsibilities
  planner       LLM (JSON) plus rules: which experts this turn needs.
  data_analyst  TF-GDC local scores plus manual thresholds -> fault entries. No LLM.
  retrieval     hybrid RAG; entries found by the data analyst are pinned. No LLM
                (the planner already wrote the search query).
  safety        rules over keywords, entry risk metadata and data findings ->
                risk level and the safety entries that must be followed. No LLM.
  diagnosis     LLM; writes the plan from the structured evidence only.
  reviewer      deterministic checks first (citations exist, safety entries cited,
                refusal when there is no evidence), then one LLM review.

The data analyst runs before retrieval instead of in parallel: it takes well under
a second and retrieval needs its fault entries.

Planner routing (ENABLE_PLANNER_ROUTING, on by default):
  direct    greetings and thanks: the planner's own one-line reply is the answer
            (one LLM call instead of two). Never for questions with a fault code,
            a hazard keyword or a battery term.
  clarify   the question lacks the one fact needed to look anything up (which fault
            code, which symptom, which part), or asks to analyse data that was never
            uploaded: the planner asks back and the turn ends. Never on hazards:
            a vague smoke / crash / flood question still gets the safety path.
  full      everything else. Compound questions ("complex") get a larger evidence
            request budget than single questions ("standard").

Every per-turn field is reset by the planner, so a checkpointed conversation
never carries the previous turn's evidence or retry count into the next one.
"""

from __future__ import annotations

import json
import os
import re
import time
from functools import wraps
from observability.request_context import current, classify
from typing import Annotated, Any, Callable, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from data_analyst import analyze
from dataclasses import replace

from retrieval import HybridRetriever, find_codes

MAX_REVIEW_RETRIES = 2
MAX_EVIDENCE_REQUESTS = 1
MAX_EVIDENCE_REQUESTS_COMPLEX = 2
# Ablation switch: 0 turns the evidence-request and reroute paths off (the linear graph).
CALLBACKS_ENABLED = os.getenv("ENABLE_AGENT_CALLBACKS", "1") != "0"
# Ablation switch: 0 sends every question down the full path with the standard budget.
PLANNER_ROUTING_ENABLED = os.getenv("ENABLE_PLANNER_ROUTING", "1") != "0"
HISTORY_MESSAGES = 6
RISK_ORDER = ["none", "low", "medium", "high", "critical"]
# Diagnosis Agent asking for more evidence instead of writing a plan.
EVIDENCE_REQUEST = re.compile("^\\s*\u3010\u9700\u8981\u8865\u5145\u68c0\u7d22\u3011[:\uff1a]?\\s*(.+)")
EVIDENCE_OFFER = (
    "\u3010\u8865\u5145\u68c0\u7d22\u3011\u5982\u679c\u7528\u6237\u95ee\u9898\u4e2d\u6709\u67d0\u4e2a\u5177\u4f53\u5b50\u95ee\u9898\u5728\u4ee5\u4e0a\u8bc1\u636e\u4e2d\u5b8c\u5168\u6ca1\u6709\u6d89\u53ca\uff0c"
    "\u53ef\u4ee5\u4e0d\u5199\u65b9\u6848\uff0c\u53ea\u8f93\u51fa\u4e00\u884c\uff1a\u3010\u9700\u8981\u8865\u5145\u68c0\u7d22\u3011\u68c0\u7d22\u8bcd\uff08\u53ea\u9488\u5bf9\u7f3a\u5931\u7684\u5b50\u95ee\u9898\u7684\u6781\u7b80\u68c0\u7d22\u8bcd\uff09\u3002"
    "\u8bc1\u636e\u5df2\u80fd\u56de\u7b54\u65f6\u76f4\u63a5\u5199\u65b9\u6848\uff1b\u672c\u8f6e\u6700\u591a\u7533\u8bf7\u4e00\u6b21\u3002"
)

# The question must point at the user's own uploaded data; describing a symptom is not enough.
DATA_HINT = re.compile(
    "\u6211(\u4e0a\u4f20|\u63d0\u4f9b|\u5bfc\u5165)\u7684|\u4e0a\u4f20\u7684|(\u6211\u7684|\u8fd9\u4efd|\u8fd9\u7ec4|\u8fd9\u6bb5|\u5f53\u524d|\u5b9e\u65f6)(\u7535\u6c60)?(\u8fd0\u884c)?(\u6570\u636e|\u66f2\u7ebf)|\u8fd0\u884c\u6570\u636e|\u65f6\u5e8f\u6570\u636e|CSV|csv|\u5b9e\u65f6\u72b6\u6001|\u5f53\u524d\u72b6\u6001|\u8fd0\u884c\u72b6\u6001"
)
# Battery or vehicle terms: such a question is never answered on the direct path.
DOMAIN_HINT = re.compile(
    "\u7535\u6c60|\u7535\u82af|\u7535\u538b|\u7535\u6d41|\u6e29\u5ea6|\u5145\u7535|\u5feb\u5145|\u6162\u5145|\u5145\u4e0d|\u653e\u7535|\u7eed\u822a|\u7535\u91cf|\u6545\u969c|\u62a5\u8b66|\u62a5\u9519|BMS|SOC|\u9ad8\u538b|\u7edd\u7f18|\u7ee7\u7535\u5668|\u4e92\u9501|MSD|"
    "\u7194\u65ad|\u4fdd\u9669\u4e1d|\u4f20\u611f\u5668|\u51b7\u5374|\u6c34\u6cf5|\u52a0\u70ed|\u6a21\u7ec4|CAN|\u901a\u4fe1|\u4e0a\u7535|\u4e0b\u7535|\u4eea\u8868|\u7ef4\u4fee|\u68c0\u4fee|\u4e0a\u4e0d\u4e86\u7535|\u6253\u4e0d\u7740|Ready|\u7535\u6c60\u5305", re.I)
# Several questions in one message: more than one question mark, or a connective before a question.
COMPOUND_HINT = re.compile("\u53e6\u5916|\u8fd8\u6709|\u987a\u4fbf|\u4ee5\u53ca|\u518d\u95ee")
# A source tag as the Diagnosis Agent is told to write it: (来源：P3001) or (来源：P3001、S02).
SOURCE_TAG = re.compile("[\uff08(]\\s*\u6765\u6e90\\s*[:\uff1a]\\s*([^\uff09)]+)[\uff09)]")
REFUSAL = re.compile(
    "\u672a\u8986\u76d6|\u672a\u6536\u5f55|\u672a\u68c0\u7d22\u5230|\u672a\u627e\u5230|\u65e0\u6cd5\u4f9d\u636e|\u6ca1\u6709.{0,8}(\u8bb0\u5f55|\u76f8\u5173|\u4fe1\u606f|\u5185\u5bb9|\u6761\u76ee)|\u4e0d\u5728.{0,4}(\u624b\u518c|\u77e5\u8bc6\u5e93)"
)

# (hazard, level, safety entries that must be cited, keyword pattern in the question)
HAZARD_RULES = [
    ("thermal_runaway", "critical", ["S03"], "\u5192\u70df|\u70df\u96fe|\u8d77\u706b|\u7740\u706b|\u660e\u706b|\u71c3\u70e7|\u5f02\u5473|\u9f13\u5305|\u6cc4\u538b|\u55b7\u5c04|\u70ed\u5931\u63a7"),
    ("crash", "high", ["S06"], "\u78b0\u649e|\u649e\u51fb|\u4e8b\u6545|\u6258\u5e95"),
    ("flood", "high", ["S04"], "\u6ce1\u6c34|\u6d89\u6c34|\u6c34\u6df9|\u8fdb\u6c34|\u6d78\u6ce1"),
    ("electric_shock", "high", ["S02"], "\u89e6\u7535|\u6f0f\u7535|\u7535\u51fb"),
    ("hv_work", "high", ["S01", "S02"], "\u62c6\u5305|\u5f00\u5305|\u62c6\u5378|\u66f4\u6362\u6a21\u7ec4|\u9ad8\u538b.{0,4}(\u4f5c\u4e1a|\u7ef4\u4fee|\u68c0\u4fee)|MSD|\u7ef4\u4fee\u5f00\u5173|\u9a8c\u7535"),
]
# Entries whose content is itself a hazard, and the safety entry that goes with it.
ENTRY_HAZARDS = {
    "\u70ed\u5931\u63a7\u9884\u8b66": ("thermal_runaway", "critical", ["S03"]),
    "P3A07": ("thermal_runaway", "critical", ["S03"]),
    "P3403": ("crash", "high", ["S06"]),
    "P3404": ("flood", "high", ["S04"]),
}

PLANNER_PROMPT = """\u4f60\u662f\u7535\u6c60\u8bca\u65ad\u7cfb\u7edf\u7684\u89c4\u5212\u5458\uff08Planner Agent\uff09\u3002\u6839\u636e\u7528\u6237\u95ee\u9898\u51b3\u5b9a\u672c\u8f6e\u9700\u8981\u54ea\u4e9b\u4e13\u5bb6\uff0c\u53ea\u8f93\u51fa\u4e00\u4e2a JSON \u5bf9\u8c61\uff1a
{{"need_data": true/false, "need_retrieval": true/false, "need_safety": true/false, "search_query": "...", "clarify": "", "reply": "", "reason": "..."}}
- need_data\uff1a\u53ea\u6709\u95ee\u9898\u660e\u786e\u8981\u6c42\u5206\u6790\u7528\u6237\u4e0a\u4f20\u7684\u7535\u6c60\u65f6\u5e8f\u6570\u636e\uff08\u201c\u6211\u4e0a\u4f20\u7684\u6570\u636e\u201d\u201c\u8fd9\u4efd\u6570\u636e\u201d\u201c\u5f53\u524d\u8fd0\u884c\u72b6\u6001\u201d\u7b49\uff09\u65f6\u4e3a true\uff1b\u53ea\u63cf\u8ff0\u6545\u969c\u73b0\u8c61\u6216\u8be2\u95ee\u539f\u7406\u65f6\u4e3a false\uff0c\u5373\u4f7f\u7528\u6237\u5df2\u4e0a\u4f20\u6570\u636e\u3002
- need_retrieval\uff1a\u6d89\u53ca\u6545\u969c\u7801\u3001\u6545\u969c\u73b0\u8c61\u3001\u539f\u7406\u3001\u53c2\u6570\u3001\u7ef4\u4fee\u6216\u5b89\u5168\u64cd\u4f5c\u65f6\u4e3a true\uff1b\u7eaf\u5bd2\u6684\u3001\u81f4\u8c22\u4e3a false\u3002
- need_safety\uff1a\u6d89\u53ca\u9ad8\u538b\u4f5c\u4e1a\u3001\u5192\u70df\u8d77\u706b\u3001\u78b0\u649e\u3001\u6ce1\u6c34\u3001\u89e6\u7535\u7b49\u5b89\u5168\u98ce\u9669\u65f6\u4e3a true\u3002
- search_query\uff1a\u7528\u4e8e\u68c0\u7d22\u7ef4\u4fee\u624b\u518c\u7684\u6781\u7b80\u68c0\u7d22\u8bcd\uff0c\u63d0\u53d6\u6838\u5fc3\u6545\u969c\u7279\u5f81\uff0c\u4e0d\u542b\u6807\u70b9\u548c\u5ba2\u5957\u8bdd\uff1bneed_retrieval \u4e3a false \u65f6\u4e3a\u7a7a\u5b57\u7b26\u4e32\u3002\u8ffd\u95ee\u65f6\u7ed3\u5408\u6700\u8fd1\u5bf9\u8bdd\u8865\u5168\u6545\u969c\u5bf9\u8c61\u3002
- clarify\uff1a\u53ea\u6709\u5f53\u95ee\u9898\u7f3a\u5c11\u67e5\u627e\u7ef4\u4fee\u8d44\u6599\u6240\u5fc5\u9700\u7684\u5173\u952e\u4fe1\u606f\uff0c\u800c\u4e14\u6700\u8fd1\u5bf9\u8bdd\u4e2d\u4e5f\u6ca1\u6709\u65f6\uff0c\u5199\u4e00\u53e5\u7b80\u77ed\u8ffd\u95ee\uff0c\u95ee\u6e05\u7f3a\u5c11\u7684\u4fe1\u606f\uff08\u5177\u4f53\u6545\u969c\u7801\u3001\u6545\u969c\u73b0\u8c61\u6216\u6d89\u53ca\u7684\u90e8\u4ef6\uff09\u3002\u4f8b\u5982\u201c\u8f66\u574f\u4e86\u600e\u4e48\u529e\u201d\u201c\u62a5\u4e86\u4e2a\u6545\u969c\u7801\u662f\u4ec0\u4e48\u610f\u601d\u201d\u201c\u90a3\u4e2a\u7ee7\u7535\u5668\u600e\u4e48\u4fee\u201d\u3002\u53ea\u8981\u95ee\u9898\u63cf\u8ff0\u4e86\u4efb\u4f55\u5177\u4f53\u73b0\u8c61\u3001\u6545\u969c\u7801\u3001\u90e8\u4ef6\u3001\u53c2\u6570\u6216\u4f7f\u7528\u573a\u666f\uff0c\u5c31\u4e0d\u8981\u8ffd\u95ee\uff0c\u5199\u7a7a\u5b57\u7b26\u4e32\uff1b\u624b\u518c\u8303\u56f4\u4ee5\u5916\u7684\u95ee\u9898\u4e5f\u4e0d\u8ffd\u95ee\uff1b\u6d89\u53ca\u5192\u70df\u3001\u8d77\u706b\u3001\u78b0\u649e\u3001\u6ce1\u6c34\u3001\u89e6\u7535\u7b49\u5b89\u5168\u98ce\u9669\u65f6\u7edd\u4e0d\u8ffd\u95ee\u3002
- reply\uff1a\u53ea\u6709\u4e09\u4e2a need \u90fd\u4e3a false\uff08\u5bd2\u6684\u3001\u81f4\u8c22\u3001\u8be2\u95ee\u4f60\u662f\u8c01\uff09\u65f6\u5199\u4e00\u53e5\u7b80\u77ed\u56de\u590d\uff1b\u5426\u5219\u4e3a\u7a7a\u5b57\u7b26\u4e32\u3002
- reason\uff1a\u4e00\u53e5\u8bdd\u7406\u7531\u3002
\u7528\u6237\u662f\u5426\u5df2\u4e0a\u4f20\u65f6\u5e8f\u6570\u636e\uff1a{has_data}
\u6700\u8fd1\u5bf9\u8bdd\uff1a
{history}
\u7528\u6237\u95ee\u9898\uff1a{query}"""

DIAGNOSIS_RULES = """\u4f60\u662f\u7535\u6c60\u8bca\u65ad\u5de5\u7a0b\u5e08\uff08Diagnosis Agent\uff09\u3002\u53ea\u80fd\u4f9d\u636e\u7528\u6237\u6d88\u606f\u4e2d\u7684\u7ed3\u6784\u5316\u8bc1\u636e\u56de\u7b54\u3002
\u89c4\u5219\uff1a
1. \u6bcf\u4e2a\u7ed3\u8bba\u3001\u53c2\u6570\u548c\u7ef4\u4fee\u6b65\u9aa4\u540e\u7528\uff08\u6765\u6e90\uff1a\u6761\u76ee\u7f16\u53f7\uff09\u6807\u6ce8\u4f9d\u636e\uff0c\u6761\u76ee\u7f16\u53f7\u53d6\u81ea\u8bc1\u636e\u6807\u7b7e\uff0c\u4f8b\u5982\uff08\u6765\u6e90\uff1aP3001\uff09\uff1b\u6570\u636e\u7ed3\u8bba\u6807\u6ce8\uff08\u6765\u6e90\uff1a\u6570\u636e\u5206\u6790\uff09\u3002
2. \u53ea\u4f7f\u7528\u8bc1\u636e\u4e2d\u51fa\u73b0\u7684\u6545\u969c\u7801\u3001\u53c2\u6570\u548c\u6b65\u9aa4\uff0c\u4e0d\u8981\u8865\u5145\u8bc1\u636e\u4ee5\u5916\u7684\u901a\u7528\u77e5\u8bc6\u6216\u6570\u503c\u3002
3. \u5b89\u5168\u8981\u6c42\u4e2d\u5217\u51fa\u5fc5\u987b\u5f15\u7528\u7684\u6761\u76ee\u65f6\uff0c\u5148\u7ed9\u51fa\u8fd9\u4e9b\u6761\u76ee\u4e2d\u7684\u5f3a\u5236\u5b89\u5168\u63aa\u65bd\u5e76\u9010\u4e00\u6807\u6ce8\u6761\u76ee\u7f16\u53f7\u3002
4. \u5982\u679c\u624b\u518c\u8bc1\u636e\u4e3a\u201c\u672a\u68c0\u7d22\u5230\u76f8\u5173\u8bc1\u636e\u201d\u4e14\u6ca1\u6709\u6570\u636e\u8bc1\u636e\u652f\u6491\uff0c\u76f4\u63a5\u8bf4\u660e\u624b\u518c\u672a\u8986\u76d6\u8be5\u95ee\u9898\u3001\u65e0\u6cd5\u4f9d\u636e\u624b\u518c\u56de\u7b54\uff0c\u5efa\u8bae\u67e5\u9605\u5382\u5546\u6280\u672f\u8d44\u6599\uff0c\u4e0d\u8981\u7ed9\u51fa\u901a\u7528\u6b65\u9aa4\u3002
5. \u7528\u6237\u95ee\u5230\u7684\u6545\u969c\u7801\u5728\u624b\u518c\u4e2d\u4e0d\u5b58\u5728\u65f6\uff0c\u660e\u786e\u8bf4\u660e\u624b\u518c\u6ca1\u6709\u8be5\u6761\u76ee\u3002
6. \u6570\u636e\u8bc1\u636e\u4e2d\u6807\u4e3a\u201c\u7591\u4f3c\u201d\u7684\u7ed3\u8bba\u5982\u5b9e\u5199\u6210\u7591\u4f3c\u3002
7. \u7ed3\u6784\uff1a\u7ed3\u8bba \u2192 \u539f\u56e0\u5206\u6790 \u2192 \u5904\u7f6e/\u7ef4\u4fee\u6b65\u9aa4\uff08\u7f16\u53f7\uff09\u2192 \u5b89\u5168\u6ce8\u610f\u4e8b\u9879\uff08\u5982\u6709\uff09\u3002\u95ee\u9898\u53ea\u95ee\u5355\u4e2a\u4e8b\u5b9e\u65f6\u53ef\u4ee5\u7b80\u77ed\u56de\u7b54\u3002
8. \u6ca1\u6709\u4efb\u4f55\u8bc1\u636e\u4e14\u662f\u5bd2\u6684\u7c7b\u95ee\u9898\u65f6\uff0c\u7b80\u77ed\u56de\u5e94\u5373\u53ef\u3002"""

REVIEWER_PROMPT = """\u4f60\u662f\u7535\u6c60\u7ef4\u4fee\u65b9\u6848\u5ba1\u6838\u5458\uff08Reviewer Agent\uff09\u3002\u5bf9\u7167\u8bc1\u636e\u5ba1\u6838\u65b9\u6848\uff0c\u53ea\u8f93\u51fa\u4e00\u4e2a JSON \u5bf9\u8c61\uff1a
{{"verdict": "PASS" \u6216 "REJECT", "issues": ["\u5177\u4f53\u95ee\u9898\u548c\u4fee\u6539\u8981\u6c42"], "missing_evidence": ""}}
\u5ba1\u6838\u6807\u51c6\uff1a
1. \u65b9\u6848\u4e2d\u7684\u53c2\u6570\u3001\u9608\u503c\u548c\u6b65\u9aa4\u5fc5\u987b\u80fd\u5728\u8bc1\u636e\u4e2d\u627e\u5230\uff0c\u4e0d\u80fd\u51fa\u73b0\u8bc1\u636e\u4e4b\u5916\u7684\u6570\u503c\u6216\u6545\u969c\u7801\u3002
2. \u5904\u7f6e/\u7ef4\u4fee\u6b65\u9aa4\u8981\u5b8c\u6574\u53ef\u6267\u884c\uff0c\u5e76\u4e14\u56de\u7b54\u4e86\u7528\u6237\u7684\u95ee\u9898\u3002
3. \u4e0d\u80fd\u4e0e\u8bc1\u636e\u77db\u76fe\uff0c\u98ce\u9669\u7b49\u7ea7\u8981\u4e0e\u8bc1\u636e\u4e00\u81f4\u3002
\u53ea\u5728\u5b58\u5728\u660e\u786e\u95ee\u9898\u65f6 REJECT\uff0c\u63aa\u8f9e\u3001\u683c\u5f0f\u3001\u8be6\u7565\u95ee\u9898\u4e0d\u8981 REJECT\u3002
missing_evidence\uff1a\u53ea\u6709\u5f53\u95ee\u9898\u51fa\u5728\u8bc1\u636e\u672c\u8eab\u7f3a\u5c11\u56de\u7b54\u7528\u6237\u95ee\u9898\u6240\u9700\u7684\u5185\u5bb9\u3001\u6539\u5199\u65b9\u6848\u4e5f\u65e0\u6cd5\u89e3\u51b3\u65f6\uff0c\u5199\u4e00\u4e2a\u7528\u4e8e\u8865\u5145\u68c0\u7d22\u7ef4\u4fee\u624b\u518c\u7684\u6781\u7b80\u68c0\u7d22\u8bcd\uff1b\u5176\u4ed6\u60c5\u51b5\u4e3a\u7a7a\u5b57\u7b26\u4e32\u3002
\u7528\u6237\u95ee\u9898\uff1a{query}
\u3010\u8bc1\u636e\u3011
{evidence}
\u3010\u5f85\u5ba1\u6838\u65b9\u6848\u3011
{draft}"""


def merge_trace(old: list | None, new: list | None) -> list:
    """Per-turn trace: the planner's entry starts a new list."""
    new = list(new or [])
    if new and new[0].get("agent") == "planner":
        return new
    return list(old or []) + new


class DiagnosisState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    query: str
    plan: dict
    data_evidence: dict
    retrieval_result: dict
    safety_report: dict
    draft: str
    review: dict
    review_attempts: int
    evidence_request: dict
    evidence_requests: int
    final_answer: str
    trace: Annotated[list[dict], merge_trace]


def parse_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text or "", re.S)
    if not match:
        raise ValueError(f"no JSON object in: {text[:200]!r}")
    return json.loads(match.group(0))


def tokens_of(message: Any) -> int:
    usage = getattr(message, "usage_metadata", None) or {}
    return int(usage.get("total_tokens", 0) or 0)


def step(agent: str, started: float, **extra) -> dict:
    if run := current.get():
        extra['start_ms'] = round(max(0, started - run.started) * 1000, 3)
    return {"agent": agent, "seconds": round(time.perf_counter() - started, 6), **extra}


def history_text(messages: list[BaseMessage], limit: int = HISTORY_MESSAGES) -> str:
    """Previous turns only; the current question is the last HumanMessage."""
    past = list(messages or [])[:-1][-limit:]
    lines = []
    for msg in past:
        role = "\u7528\u6237" if isinstance(msg, HumanMessage) else "\u52a9\u624b"
        lines.append(f"{role}\uff1a{str(msg.content)[:300]}")
    return "\n".join(lines) or "\uff08\u65e0\uff09"


def max_risk(levels: list[str]) -> str:
    known = [lvl for lvl in levels if lvl in RISK_ORDER]
    return max(known, key=RISK_ORDER.index) if known else "none"


def evidence_bundle(state: DiagnosisState) -> str:
    data, retrieval, safety = state.get("data_evidence", {}), state.get("retrieval_result", {}), state.get("safety_report", {})
    parts = []
    if data.get("status") not in (None, "skipped"):
        parts.append("\u3010\u6570\u636e\u8bc1\u636e\u3011\n" + data.get("text", ""))
    if not retrieval.get("skipped", True):
        parts.append("\u3010\u624b\u518c\u8bc1\u636e\u3011\n" + retrieval.get("evidence_text", ""))
    if safety.get("required_entries"):
        hazards = "\uff1b".join(f"{h['type']}\uff08{h['source']}\uff09" for h in safety["hazards"])
        parts.append(
            f"\u3010\u5b89\u5168\u8981\u6c42\u3011\u98ce\u9669\u7b49\u7ea7\uff1a{safety['risk_level']}\uff1b\u98ce\u9669\u6765\u6e90\uff1a{hazards}\uff1b"
            f"\u5fc5\u987b\u5f15\u7528\u7684\u5b89\u5168\u6761\u76ee\uff1a{', '.join(safety['required_entries'])}\n{safety.get('actions_text', '')}"
        )
    return "\n\n".join(parts) or "\uff08\u672c\u8f6e\u6ca1\u6709\u8c03\u7528\u4efb\u4f55\u4e13\u5bb6\uff0c\u65e0\u8bc1\u636e\uff09"


def observe_failures(name, node):
    # 正常节点由 workflow.stream 记录；异常节点不会产生 update，需要在这里补记。
    @wraps(node)
    def tracked(*args, **kwargs):
        started = time.perf_counter()
        try:
            return node(*args, **kwargs)
        except Exception as exc:
            run = current.get()
            if run and not run.closed:
                default = {'retrieval': 'RETRIEVAL_FAILED', 'data_analyst': 'MODEL_INFERENCE_FAILED'}
                run.error_code = classify(exc, default.get(name, 'GRAPH_EXECUTION_FAILED'))
                run.span(name, step(name, started), failed=True)
            raise
    return tracked


def build_diagnosis_graph(
    retriever: HybridRetriever,
    llm: Any,
    json_llm: Any,
    load_data: Callable[[str], tuple[Any, dict]],
    has_data: Callable[[str], bool],
    model: Any = None,
    device: Any = "cpu",
    checkpointer: Any = None,
    callbacks: bool | None = None,
    planner_routing: bool | None = None,
):
    """llm / json_llm only need .invoke(messages) -> AIMessage; json_llm should answer in JSON."""
    callbacks_on = CALLBACKS_ENABLED if callbacks is None else callbacks
    routing = PLANNER_ROUTING_ENABLED if planner_routing is None else planner_routing

    def budget_of(state: DiagnosisState) -> int:
        return int(state.get("plan", {}).get("evidence_budget", MAX_EVIDENCE_REQUESTS if callbacks_on else 0))

    def planner(state: DiagnosisState, config: RunnableConfig) -> dict:
        started = time.perf_counter()
        query = state["query"]
        data_available = has_data(config["configurable"].get("session_id", ""))
        prompt = PLANNER_PROMPT.format(has_data="\u662f" if data_available else "\u5426",
                                       history=history_text(state.get("messages", [])), query=query)
        response = json_llm.invoke([HumanMessage(content=prompt)])
        raw: dict = {}
        try:
            raw = parse_json(response.content)
            plan = {key: bool(raw.get(key)) for key in ("need_data", "need_retrieval", "need_safety")}
            plan.update(search_query=str(raw.get("search_query") or "").strip(),
                        reason=str(raw.get("reason") or ""), source="llm")
        except (ValueError, json.JSONDecodeError) as exc:
            plan = {"need_data": False, "need_retrieval": True, "need_safety": False,
                    "search_query": "", "reason": f"planner output unparseable: {exc}"[:200], "source": "rules"}
        # Rules the LLM may not override: a typed fault code always goes to the manual,
        # and data questions go to the analyst only when data exists.
        overrides = []
        if find_codes(query) and not plan["need_retrieval"]:
            plan["need_retrieval"] = True
            overrides.append("fault code in question")
        # Data analysis is decided by rule both ways: an uploaded CSV stays attached to the
        # session, and the LLM tends to analyse it for every symptom question.
        wants_data = bool(DATA_HINT.search(query))
        if wants_data and data_available and not plan["need_data"]:
            plan["need_data"] = True
            overrides.append("data question")
        elif plan["need_data"] and not data_available:
            plan["need_data"] = False
            overrides.append("no uploaded data")
        elif plan["need_data"] and not wants_data:
            plan["need_data"] = False
            overrides.append("question does not refer to uploaded data")
        # Routing. The LLM proposes clarify / reply; rules decide whether they may be used.
        clarify = str(raw.get("clarify") or "").strip() if plan["source"] == "llm" else ""
        reply = str(raw.get("reply") or "").strip() if plan["source"] == "llm" else ""
        hazard = any(re.search(pattern, query) for _, _, _, pattern in HAZARD_RULES)
        has_code = bool(find_codes(query))
        questions = len(re.findall("[?\uff1f]", query))
        route, draft = "full", ""
        if routing:
            if wants_data and not data_available and not hazard:
                route, draft = "clarify", ("\u6ca1\u6709\u627e\u5230\u672c\u4f1a\u8bdd\u4e0a\u4f20\u7684\u7535\u6c60\u65f6\u5e8f\u6570\u636e\uff0c"
                                           "\u8bf7\u5148\u4e0a\u4f20\u5305\u542b\u7535\u538b\u3001\u7535\u6d41\u3001\u6e29\u5ea6\u4e09\u5217\u7684 CSV \u6587\u4ef6\uff0c\u518d\u8ba9\u6211\u5206\u6790\u3002")
            elif clarify and not hazard and not has_code and not plan["need_data"]:
                route, draft = "clarify", clarify[:200]
            elif clarify:
                overrides.append("clarify blocked: hazard, fault code or data question")
            if route == "full" and not any(plan[k] for k in ("need_data", "need_retrieval", "need_safety")):
                if DOMAIN_HINT.search(query) or hazard or has_code:
                    plan["need_retrieval"] = True
                    overrides.append("battery question cannot take the direct path")
                elif reply:
                    route, draft = "direct", reply[:300]
        if route == "direct":
            complexity = "simple"
        elif questions >= 2 or (questions >= 1 and COMPOUND_HINT.search(query)) or (plan["need_data"] and plan["need_retrieval"]):
            complexity = "complex"
        else:
            complexity = "standard"
        if not callbacks_on:
            budget = 0
        elif routing and complexity == "complex":
            budget = MAX_EVIDENCE_REQUESTS_COMPLEX
        else:
            budget = MAX_EVIDENCE_REQUESTS
        plan.update(route=route, complexity=complexity, evidence_budget=budget, clarify=clarify)
        plan["overrides"] = overrides
        plan["data_available"] = data_available
        return {
            "plan": plan, "data_evidence": {"status": "skipped"}, "retrieval_result": {"skipped": True},
            "safety_report": {}, "draft": draft, "review": {}, "review_attempts": 0, "final_answer": "",
            "evidence_request": {}, "evidence_requests": 0,
            "trace": [step("planner", started, tokens=tokens_of(response), plan=plan)],
        }

    def after_planner(state: DiagnosisState) -> str:
        return "finalize" if state["plan"].get("route") in ("direct", "clarify") else "data_analyst"

    def data_analyst(state: DiagnosisState, config: RunnableConfig) -> dict:
        started = time.perf_counter()
        if not state["plan"]["need_data"]:
            return {"trace": [step("data_analyst", started, skipped=True)]}
        frame, meta = load_data(config["configurable"].get("session_id", ""))
        if frame is None:
            evidence = {"status": "no_data", "candidate_entries": [], "findings": [],
                        "text": "\u3010\u6570\u636e\u5206\u6790\u62a5\u544a\u3011\u672a\u627e\u5230\u672c\u4f1a\u8bdd\u4e0a\u4f20\u7684\u65f6\u5e8f\u6570\u636e\uff08\u53ef\u80fd\u5df2\u8fc7\u671f\uff09\u3002"}
        else:
            result = analyze(frame, model, device, chemistry=(meta or {}).get("chemistry"))
            evidence = {**result.to_dict(), "text": result.to_text()}
        return {"data_evidence": evidence,
                "trace": [step("data_analyst", started, status=evidence["status"],
                               entries=evidence.get("candidate_entries", []))]}

    def entry_payload(doc, score: float) -> dict:
        return {"entry_id": doc.metadata.get("entry_id"), "code": doc.metadata.get("code"),
                "risk_level": doc.metadata.get("risk_level"), "section": doc.metadata.get("section"),
                "score": round(score, 4), "text": doc.page_content}

    def supplementary_retrieval(state: DiagnosisState, request: dict, started: float) -> dict:
        """Run an evidence request from Diagnosis or Reviewer and merge new entries into this turn's evidence."""
        current = dict(state.get("retrieval_result") or {})
        if current.get("skipped", True):
            current = {"skipped": False, "search_query": "", "entries": [], "no_evidence": True, "missing_codes": [],
                       "pinned": [], "top_score": None, "candidates": 0, "evidence_text": ""}
        query, by = request["query"], request.get("by", "")
        result = retriever.retrieve(query, rerank_query=query)
        known = {(e["entry_id"], e["text"]) for e in current.get("entries", [])}
        pairs = [(doc, score) for doc, score in zip(result.docs, result.scores)
                 if (doc.metadata.get("entry_id"), doc.page_content) not in known]
        header = f"\u3010\u8865\u5145\u68c0\u7d22\uff1a{query}\uff08{by} \u7533\u8bf7\uff09\u3011"
        if not pairs:
            body = "\u672a\u627e\u5230\u65b0\u7684\u624b\u518c\u8bc1\u636e\u3002"
            text = "\n\n".join(t for t in (current.get("evidence_text", ""), f"{header}\n{body}") if t)
        else:
            # Codes in an LLM-written query are not the user's, so their misses are not reported.
            keep_missing = current.get("missing_codes", []) if current.get("no_evidence") else []
            fresh = replace(result, docs=[d for d, _ in pairs], scores=[s for _, s in pairs],
                            missing_codes=keep_missing, no_evidence=False).to_text()
            # The old text of an empty first retrieval says "do not answer"; drop it once evidence exists.
            prior = "" if current.get("no_evidence") else current.get("evidence_text", "")
            text = "\n\n".join(t for t in (prior, f"{header}\n{fresh}") if t)
        added = [entry_payload(doc, score) for doc, score in pairs]
        current.update(
            entries=list(current.get("entries", [])) + added,
            no_evidence=bool(current.get("no_evidence")) and not added,
            evidence_text=text,
            supplementary=list(current.get("supplementary", [])) + [
                {"query": query, "by": by, "entries": [e["entry_id"] for e in added]}],
        )
        return {"retrieval_result": current, "evidence_request": {},
                "trace": [step("retrieval", started, entries=[e["entry_id"] for e in added],
                               no_evidence=current["no_evidence"], follow_up=False,
                               supplementary=True, requested_by=by, search_query=query, rag=result.metrics)]}

    def retrieval(state: DiagnosisState) -> dict:
        started = time.perf_counter()
        request = state.get("evidence_request") or {}
        if request.get("query"):
            return supplementary_retrieval(state, request, started)
        plan, data = state["plan"], state.get("data_evidence", {})
        data_entries = data.get("candidate_entries", []) or []
        if not plan["need_retrieval"] and not data_entries:
            return {"trace": [step("retrieval", started, skipped=True)]}
        query = state["query"]
        search_query = plan.get("search_query") or None
        # A follow-up such as "what is the first step" scores near zero on its own;
        # the planner resolved it with the history, so score against that instead.
        follow_up = len(state.get("messages", [])) > 1 and search_query is not None
        result = retriever.retrieve(query, recall_query=search_query, pin_entries=data_entries,
                                    rerank_query=search_query if follow_up else None)
        entries = [entry_payload(doc, score) for doc, score in zip(result.docs, result.scores)]
        payload = {
            "skipped": False, "search_query": plan.get("search_query", ""), "entries": entries,
            "no_evidence": result.no_evidence, "missing_codes": result.missing_codes,
            "pinned": result.pinned_codes + [e for e in data_entries if e not in result.pinned_codes],
            "top_score": result.top_score, "candidates": result.candidates, "evidence_text": result.to_text(),
        }
        return {"retrieval_result": payload,
                "trace": [step("retrieval", started, entries=[e["entry_id"] for e in entries],
                               no_evidence=result.no_evidence, follow_up=follow_up, rag=result.metrics)]}

    def safety(state: DiagnosisState) -> dict:
        started = time.perf_counter()
        query = state["query"]
        retrieved = state.get("retrieval_result", {}).get("entries", []) or []
        findings = state.get("data_evidence", {}).get("findings", []) or []
        hazards: list[dict] = []

        def add(kind: str, level: str, entries: list[str], source: str) -> None:
            hazards.append({"type": kind, "level": level, "entries": entries, "source": source})

        for kind, level, entries, pattern in HAZARD_RULES:
            if re.search(pattern, query):
                add(kind, level, entries, "\u95ee\u9898\u5173\u952e\u8bcd")
        for entry in retrieved:
            if entry["entry_id"] in ENTRY_HAZARDS:
                kind, level, entries = ENTRY_HAZARDS[entry["entry_id"]]
                add(kind, level, entries, f"\u624b\u518c\u6761\u76ee {entry['entry_id']}")
        for finding in findings:
            if finding.get("rule") == "rapid_temperature_rise":
                add("thermal_runaway", "critical", ["S03"], "\u6570\u636e\u5206\u6790\uff1a\u5feb\u901f\u6e29\u5347")
            elif finding.get("rule") == "over_temperature" and (finding.get("value") or 0) >= 60:
                add("over_temperature", "high", ["S02"], "\u6570\u636e\u5206\u6790\uff1a\u6e29\u5ea6\u8fbe\u5230 60 \u00b0C")

        entry_risk = max_risk([e.get("risk_level") or "" for e in retrieved])
        kinds = {h["type"] for h in hazards}
        # A high-risk fault entry means high-voltage work; S02 (isolate and verify) applies,
        # except under thermal runaway, where S03 forbids opening the pack.
        if entry_risk in ("high", "critical") and "thermal_runaway" not in kinds and not kinds & {"hv_work", "electric_shock"}:
            add("high_voltage_fault", entry_risk, ["S02"], "\u68c0\u7d22\u5230\u9ad8\u98ce\u9669\u6545\u969c\u6761\u76ee")
        if state["plan"].get("need_safety") and not hazards:
            add("planner_flag", "medium", ["S01"], "Planner \u5224\u5b9a\u6d89\u53ca\u5b89\u5168")

        required = []
        for hazard in hazards:
            required += [e for e in hazard["entries"] if e not in required]
        actions = []
        for entry_id in required:
            actions += [doc.page_content for doc in retriever.entry(entry_id)]
        result = {
            "risk_level": max_risk([entry_risk] + [h["level"] for h in hazards]),
            "hazards": hazards,
            "required_entries": required,
            "actions_text": "\n\n".join(actions),
        }
        return {"safety_report": result,
                "trace": [step("safety", started, risk_level=result["risk_level"], required=required)]}

    def diagnosis(state: DiagnosisState) -> dict:
        started = time.perf_counter()
        parts = [f"\u3010\u6700\u8fd1\u5bf9\u8bdd\u3011\n{history_text(state.get('messages', []))}", evidence_bundle(state)]
        review = state.get("review") or {}
        requests = state.get("evidence_requests", 0)
        data_entries = state.get("data_evidence", {}).get("candidate_entries") or []
        # Offer an evidence request only on a first draft that is meant to rest on evidence.
        offer = (requests < budget_of(state) and review.get("verdict") != "REJECT"
                 and (state["plan"].get("need_retrieval") or bool(data_entries)))
        if review.get("verdict") == "REJECT":
            issues = "\n".join(f"- {issue}" for issue in review.get("issues", []))
            parts.append(f"\u3010\u5ba1\u6838\u610f\u89c1\uff0c\u5fc5\u987b\u9010\u6761\u4fee\u6b63\u3011\n{issues}\n\u3010\u4e0a\u4e00\u7248\u65b9\u6848\u3011\n{state.get('draft', '')}")
        if offer:
            parts.append(EVIDENCE_OFFER)
        parts.append(f"\u7528\u6237\u95ee\u9898\uff1a{state['query']}")
        response = llm.invoke([SystemMessage(content=DIAGNOSIS_RULES), HumanMessage(content="\n\n".join(parts))])
        draft = str(response.content).strip()
        match = EVIDENCE_REQUEST.match(draft)
        if offer and match and match.group(1).strip():
            query = match.group(1).strip().splitlines()[0][:100]
            return {"evidence_request": {"query": query, "by": "diagnosis"}, "evidence_requests": requests + 1,
                    "trace": [step("diagnosis", started, tokens=tokens_of(response),
                                   attempt=state.get("review_attempts", 0), requested_evidence=query)]}
        return {"draft": draft,
                "trace": [step("diagnosis", started, tokens=tokens_of(response), attempt=state.get("review_attempts", 0))]}

    def after_diagnosis(state: DiagnosisState) -> str:
        return "retrieval" if (state.get("evidence_request") or {}).get("query") else "reviewer"

    def deterministic_issues(state: DiagnosisState) -> list[str]:
        draft = state.get("draft", "")
        retrieval_state = state.get("retrieval_result", {})
        data = state.get("data_evidence", {})
        safety_state = state.get("safety_report", {})
        issues = []
        if EVIDENCE_REQUEST.match(draft):
            issues.append("\u672c\u8f6e\u4e0d\u80fd\u518d\u7533\u8bf7\u8865\u5145\u68c0\u7d22\uff0c\u8bf7\u4f9d\u636e\u73b0\u6709\u8bc1\u636e\u5199\u51fa\u65b9\u6848\uff0c\u8bc1\u636e\u672a\u8986\u76d6\u7684\u90e8\u5206\u5982\u5b9e\u8bf4\u660e")
        evidence = evidence_bundle(state)
        allowed = set(find_codes(evidence)) | set(find_codes(state["query"]))
        invented = [code for code in find_codes(draft) if code not in allowed]
        if invented:
            issues.append(f"\u65b9\u6848\u5f15\u7528\u4e86\u8bc1\u636e\u4e2d\u4e0d\u5b58\u5728\u7684\u6545\u969c\u7801 {', '.join(invented)}\uff0c\u5220\u9664\u6216\u6539\u4e3a\u8bc1\u636e\u4e2d\u7684\u6761\u76ee")
        entries = retrieval_state.get("entries", []) or []
        # A fault code in the prose is not a citation; require a tag that names a retrieved entry.
        cited = " ".join(SOURCE_TAG.findall(draft))
        if entries and not any(e["entry_id"] in cited for e in entries):
            issues.append("\u65b9\u6848\u6ca1\u6709\u6807\u6ce8\u4efb\u4f55\u624b\u518c\u6761\u76ee\u6765\u6e90\uff0c\u8bf7\u7528\uff08\u6765\u6e90\uff1a\u6761\u76ee\u7f16\u53f7\uff09\u6807\u6ce8\u4f9d\u636e")
        missing_safety = [e for e in safety_state.get("required_entries", []) if e not in draft]
        if missing_safety:
            issues.append(f"\u7f3a\u5c11\u5fc5\u987b\u7684\u5b89\u5168\u63aa\u65bd\uff0c\u8bf7\u5f15\u7528\u5e76\u5199\u51fa\u6761\u76ee {', '.join(missing_safety)} \u7684\u8981\u6c42")
        no_support = (not retrieval_state.get("skipped", True) and retrieval_state.get("no_evidence")
                      and not data.get("candidate_entries"))
        if no_support and not REFUSAL.search(draft):
            issues.append("\u624b\u518c\u6ca1\u6709\u76f8\u5173\u8bc1\u636e\uff0c\u5e94\u660e\u786e\u8bf4\u660e\u624b\u518c\u672a\u8986\u76d6\u3001\u65e0\u6cd5\u4f9d\u636e\u624b\u518c\u56de\u7b54\uff0c\u4e0d\u8981\u7ed9\u51fa\u901a\u7528\u6b65\u9aa4")
        for code in retrieval_state.get("missing_codes", []) or []:
            if code not in draft:
                issues.append(f"\u7528\u6237\u95ee\u5230\u7684 {code} \u5728\u624b\u518c\u4e2d\u4e0d\u5b58\u5728\uff0c\u65b9\u6848\u9700\u660e\u786e\u8bf4\u660e")
        return issues

    def reviewer(state: DiagnosisState) -> dict:
        started = time.perf_counter()
        attempts = state.get("review_attempts", 0)
        issues = deterministic_issues(state)
        tokens, stage, missing_evidence = 0, "rules", ""
        retrieval_state = state.get("retrieval_result", {})
        has_evidence = bool(retrieval_state.get("entries")) or bool(state.get("data_evidence", {}).get("candidate_entries"))
        # The LLM review only judges a plan built on evidence; a refusal or a
        # chit-chat reply is fully covered by the rules above.
        if not issues and has_evidence:
            stage = "llm"
            response = json_llm.invoke([HumanMessage(content=REVIEWER_PROMPT.format(
                query=state["query"], evidence=evidence_bundle(state), draft=state.get("draft", "")))])
            tokens = tokens_of(response)
            try:
                verdict = parse_json(response.content)
                if str(verdict.get("verdict", "")).upper() == "REJECT":
                    issues = [str(i) for i in verdict.get("issues", [])] or ["\u5ba1\u6838\u672a\u901a\u8fc7"]
                    missing_evidence = str(verdict.get("missing_evidence") or "").strip()[:100]
            except (ValueError, json.JSONDecodeError):
                issues = ["\u5ba1\u6838\u8f93\u51fa\u65e0\u6cd5\u89e3\u6790\uff0c\u8bf7\u6309\u8bc1\u636e\u91cd\u5199\u5e76\u6807\u6ce8\u6765\u6e90"]
        review = {"verdict": "REJECT" if issues else "PASS", "issues": issues, "stage": stage}
        update = {"review": review}
        route = "finalize"
        if issues:
            update["review_attempts"] = attempts + 1
            # review_attempts counts rejections; 3 drafts at most (first + 2 retries).
            if attempts + 1 <= MAX_REVIEW_RETRIES:
                route = "diagnosis"
                requests = state.get("evidence_requests", 0)
                if missing_evidence and requests < budget_of(state):
                    route = "retrieval"
                    update["evidence_request"] = {"query": missing_evidence, "by": "reviewer"}
                    update["evidence_requests"] = requests + 1
        review["route"] = route
        update["trace"] = [step("reviewer", started, tokens=tokens, verdict=review["verdict"], stage=stage,
                                issues=issues, route=route, missing_evidence=missing_evidence)]
        return update

    def after_review(state: DiagnosisState) -> str:
        return state["review"].get("route", "finalize")

    def finalize(state: DiagnosisState) -> dict:
        started = time.perf_counter()
        # An evidence request that reached the user (budget spent, retries exhausted) is an
        # internal marker, not part of the answer.
        answer = "\n".join(line for line in state.get("draft", "").splitlines()
                           if not EVIDENCE_REQUEST.match(line)).strip()
        safety_state = state.get("safety_report", {})
        missing = [e for e in safety_state.get("required_entries", []) if e not in answer]
        # Retries exhausted without the safety entries: put them in front so they cannot be lost.
        if missing and safety_state.get("actions_text"):
            answer = (f"\u3010\u5f3a\u5236\u5b89\u5168\u63aa\u65bd\uff08\u6765\u6e90\uff1a{', '.join(missing)}\uff09\u3011\n"
                      + "\n\n".join(doc.page_content for e in missing for doc in retriever.entry(e))
                      + "\n\n" + answer)
        retrieval = state.get('retrieval_result') or {}
        unsupported = bool(not retrieval.get('skipped', True) and retrieval.get('no_evidence')
                           and not (state.get('data_evidence') or {}).get('candidate_entries'))
        return {"final_answer": answer, "messages": [AIMessage(content=answer)],
                "trace": [step("finalize", started, safety_prepended=missing, unsupported=unsupported,
                               refusal_match=bool(unsupported and REFUSAL.search(answer)))]}

    graph = StateGraph(DiagnosisState)
    for name, node in (("planner", planner), ("data_analyst", data_analyst), ("retrieval", retrieval),
                       ("safety", safety), ("diagnosis", diagnosis), ("reviewer", reviewer), ("finalize", finalize)):
        graph.add_node(name, observe_failures(name, node))
    graph.add_edge(START, "planner")
    graph.add_conditional_edges("planner", after_planner, {"finalize": "finalize", "data_analyst": "data_analyst"})
    graph.add_edge("data_analyst", "retrieval")
    graph.add_edge("retrieval", "safety")
    graph.add_edge("safety", "diagnosis")
    graph.add_conditional_edges("diagnosis", after_diagnosis, {"retrieval": "retrieval", "reviewer": "reviewer"})
    graph.add_conditional_edges("reviewer", after_review,
                                {"diagnosis": "diagnosis", "retrieval": "retrieval", "finalize": "finalize"})
    graph.add_edge("finalize", END)
    return graph.compile(checkpointer=checkpointer)


def turn_contexts(state: dict) -> list[str]:
    """What the Diagnosis Agent read this turn, for Ragas and the API response."""
    contexts = []
    data, retrieval_state, safety_state = state.get("data_evidence", {}), state.get("retrieval_result", {}), state.get("safety_report", {})
    if data.get("status") not in (None, "skipped"):
        contexts.append(data.get("text", ""))
    if not retrieval_state.get("skipped", True):
        contexts.append(retrieval_state.get("evidence_text", ""))
    if safety_state.get("actions_text"):
        contexts.append(safety_state["actions_text"])
    return [c for c in contexts if c]
