"""Load-test server: the real API with a fixed-latency stub LLM.

    python loadtest/stub_llm_server.py            # port 8001
    STUB_LLM_SECONDS=0.5 RATE_LIMIT_PER_MINUTE=100000 python loadtest/stub_llm_server.py

Everything except the LLM is the production stack: API-key auth, Redis rate limit
and conversation lock, PostgreSQL memory and PostgresSaver checkpoints, bge-m3 +
Chroma + BM25 retrieval and the BGE cross-encoder reranker. The stub removes the
provider's latency and rate limits, so the numbers show what this service itself
can sustain. Not for production: it never calls a model.
"""

import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

import json  # noqa: E402

from langchain_core.messages import AIMessage  # noqa: E402

import api_main  # noqa: E402

DELAY = float(os.getenv("STUB_LLM_SECONDS", "0.5"))
SOURCE = re.compile("\u6765\u6e90: ([^ |\\]]+)")
REQUIRED = re.compile("\u5fc5\u987b\u5f15\u7528\u7684\u5b89\u5168\u6761\u76ee\uff1a([^\\n]+)")
USAGE = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}


class StubLLM:
    """Answers the three prompts the graph sends: planner JSON, diagnosis text, reviewer JSON."""

    def bind(self, **_kwargs):
        return self

    def invoke(self, messages):
        time.sleep(DELAY)
        prompt = "\n".join(str(m.content) for m in messages)
        if "Planner Agent" in prompt:
            query = prompt.rsplit("\n", 1)[-1].split("\uff1a", 1)[-1][:60]
            content = json.dumps({"need_data": False, "need_retrieval": True, "need_safety": False,
                                  "search_query": query, "reason": "stub"}, ensure_ascii=False)
        elif "Reviewer Agent" in prompt:
            content = json.dumps({"verdict": "PASS", "issues": []})
        else:
            cited = list(dict.fromkeys(SOURCE.findall(prompt)))
            required = REQUIRED.search(prompt)
            cited += [e.strip() for e in required.group(1).split(",")] if required else []
            if cited:
                content = "\uff1b".join(f"\u4f9d\u636e\u6761\u76ee\u5904\u7406\uff08\u6765\u6e90\uff1a{e}\uff09" for e in cited)
            else:
                content = "\u624b\u518c\u672a\u8986\u76d6\u8be5\u95ee\u9898\uff0c\u65e0\u6cd5\u4f9d\u636e\u624b\u518c\u56de\u7b54\u3002"
        return AIMessage(content=content, usage_metadata=USAGE)


def build_stub_llms():
    stub = StubLLM()
    return stub, stub


api_main.build_llms = build_stub_llms

if __name__ == "__main__":
    import uvicorn

    print(f"[stub] LLM latency {DELAY}s per call, rate limit {api_main.RATE_LIMIT_PER_MINUTE}/min")
    uvicorn.run(api_main.app, host="127.0.0.1", port=int(os.getenv("STUB_PORT", "8001")))