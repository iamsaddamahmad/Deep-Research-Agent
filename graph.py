"""
The graph: Planner -> Researcher -> Writer -> Critic -> (loop back to
Researcher if the Critic flags gaps, max 2 loops) -> END.

This is what makes it "deterministic multi-agent" rather than a free-form
agent loop: the edges are fixed, only the loop-or-finish branch is conditional.
"""

from langgraph.graph import StateGraph, END
from state import ResearchState
from agents.planner import planner_node
from agents.researcher import researcher_node
from agents.writer import writer_node
from agents.critic import critic_node, should_loop_back


def build_graph():
    graph = StateGraph(ResearchState)

    graph.add_node("planner", planner_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("writer", writer_node)
    graph.add_node("critic", critic_node)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "researcher")
    graph.add_edge("researcher", "writer")
    graph.add_edge("writer", "critic")

    graph.add_conditional_edges(
        "critic",
        should_loop_back,
        {"researcher": "researcher", "end": END},
    )

    return graph.compile()


if __name__ == "__main__":
    # Quick manual test: run `python graph.py` from the project root
    app = build_graph()
    result = app.invoke({
        "query": "What are the main tradeoffs between RAG and fine-tuning for enterprise AI?",
        "sub_questions": [],
        "research_results": {},
        "critique_issues": [],
        "requery_questions": [],
        "loop_count": 0,
        "final_report": "",
        "citations": [],
    })
    print(result["final_report"])
    print("\nCitations:", result["citations"])
