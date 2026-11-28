"""
Shared state that flows through every node in the graph.
LangGraph passes this dict between nodes; each node reads what it needs
and returns a partial update that gets merged in.
"""

from typing import TypedDict, List, Dict


class ResearchState(TypedDict):
    query: str                          # original user question
    sub_questions: List[str]            # from Planner
    research_results: Dict[str, list]   # sub_question -> list of {title, url, content}
    critique_issues: List[str]          # unsupported claims / gaps found by Critic
    requery_questions: List[str]        # sub-questions the Critic wants re-searched
    loop_count: int                     # guards against infinite re-search loops
    final_report: str                   # Writer's output
    citations: List[Dict]               # [{n, title, url}, ...] — real source data, not LLM text
