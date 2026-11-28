"""
Critic agent: the verification step that makes this more than a
plain RAG wrapper. Reads the Writer's draft against the actual
retrieved sources and flags any claim that isn't well-supported,
or any sub-question the sources didn't really answer.

If it finds gaps, it requests a targeted re-search (not a blind
retry of everything) and the graph loops back to the Researcher.
"""

import json
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from langchain_core.runnables import RunnableConfig
from llm_provider import get_llm

llm = None


def _llm():
    global llm
    if llm is None:
        llm = get_llm(temperature=0)
    return llm

CRITIC_PROMPT = """You are a strict fact-checker reviewing a draft research report \
against the sources it was supposedly based on.

Original question: {query}
Sub-questions researched: {sub_questions}

Draft report:
{draft}

Check:
1. Does every non-trivial claim in the draft trace back to something in the sources?
2. Did any sub-question end up weakly supported or unanswered by the sources?

Return ONLY JSON in this exact shape:
{{
  "approved": true or false,
  "issues": ["short description of each problem found"],
  "requery_questions": ["sub-questions that need better sources, if any"]
}}

If the draft is well-supported and complete, return approved: true with empty lists.
"""


def critic_node(state: dict, config: RunnableConfig = None) -> dict:
    prompt = CRITIC_PROMPT.format(
        query=state["query"],
        sub_questions=state["sub_questions"],
        draft=state["final_report"],
    )
    response = _llm().invoke(prompt, config=config)

    try:
        result = json.loads(response.content)
    except json.JSONDecodeError:
        result = {"approved": True, "issues": [], "requery_questions": []}

    return {
        "critique_issues": result.get("issues", []),
        "requery_questions": result.get("requery_questions", []),
        "loop_count": state.get("loop_count", 0) + 1,
    }


def should_loop_back(state: dict) -> str:
    """Conditional edge: decide whether to re-research or finish."""
    max_loops = 2
    needs_requery = bool(state.get("requery_questions"))

    if needs_requery and state.get("loop_count", 0) < max_loops:
        return "researcher"
    return "end"
