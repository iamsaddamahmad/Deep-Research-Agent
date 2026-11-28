"""
FastAPI wrapper. Streams progress events (Server-Sent Events) so the
frontend can show "Planning... Researching... Verifying... Writing..."
instead of a blank spinner while the graph runs.

Run: uvicorn main:app --reload
"""

import json
import re
import time
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv

from graph import build_graph
from pdf_export import generate_pdf

load_dotenv()

app = FastAPI(title="Deep Research Agent")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

research_graph = build_graph()

NODE_LABELS = {
    "planner": "Planning research approach",
    "researcher": "Searching sources",
    "writer": "Drafting report",
    "critic": "Verifying claims against sources",
}


def make_initial_state(query: str) -> dict:
    return {
        "query": query,
        "sub_questions": [],
        "research_results": {},
        "critique_issues": [],
        "requery_questions": [],
        "loop_count": 0,
        "final_report": "",
        "citations": [],
    }


def _get_langfuse_callbacks(query: str) -> list:
    """
    Returns a Langfuse callback handler if LANGFUSE_SECRET_KEY / PUBLIC_KEY
    are set in .env, otherwise an empty list — tracing is fully optional,
    the app runs fine without it.
    """
    import os
    if not (os.environ.get("LANGFUSE_SECRET_KEY") and os.environ.get("LANGFUSE_PUBLIC_KEY")):
        return []

    from langfuse.langchain import CallbackHandler
    handler = CallbackHandler()
    return [handler]


@app.get("/research/stream")
async def research_stream(query: str):
    def event_stream():
        state = make_initial_state(query)
        callbacks = _get_langfuse_callbacks(query)
        run_config = {
            "callbacks": callbacks,
            "metadata": {
                "langfuse_session_id": None,  # set to a real session id if you add user tracking
                "langfuse_tags": ["research-agent"],
            },
        }

        node_start = time.monotonic()
        latest_report = ""
        latest_citations = []

        # `.stream()` yields the state after each node finishes,
        # which is exactly what lets us report progress live.
        # IMPORTANT: the Writer node sets final_report on every pass — including
        # its FIRST draft, before the Critic has verified anything. We only
        # want to send the report to the frontend once, after the whole graph
        # run finishes (i.e. after this loop ends) — so we just track the
        # latest values here and emit them once, at the very end.
        for step in research_graph.stream(state, config=run_config):
            node_name = list(step.keys())[0]
            node_output = step[node_name]

            elapsed = round(time.monotonic() - node_start, 2)
            node_start = time.monotonic()

            progress = {
                "type": "progress",
                "step": node_name,
                "label": NODE_LABELS.get(node_name, node_name),
                "elapsed_seconds": elapsed,
            }
            yield f"data: {json.dumps(progress)}\n\n"

            if node_name == "critic" and node_output.get("critique_issues"):
                yield f"data: {json.dumps({'type': 'critic_note', 'issues': node_output['critique_issues']})}\n\n"

            if "final_report" in node_output and node_output["final_report"]:
                latest_report = node_output["final_report"]
                latest_citations = node_output.get("citations", [])

        # Graph run is fully done (Critic approved, or max loops hit) —
        # NOW send the report, exactly once.
        final = {"type": "final", "report": latest_report, "citations": latest_citations}
        yield f"data: {json.dumps(final)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/health")
def health():
    return {"status": "ok"}


class PdfRequest(BaseModel):
    query: str
    report: str
    citations: list = []


def _safe_filename(query: str) -> str:
    """Turn a query into a filesystem-safe filename, e.g. for Content-Disposition."""
    slug = re.sub(r"[^a-zA-Z0-9\s-]", "", query).strip()
    slug = re.sub(r"\s+", "-", slug)[:60]
    return slug or "research-report"


@app.post("/research/pdf")
async def research_pdf(payload: PdfRequest):
    pdf_bytes = generate_pdf(payload.query, payload.report, payload.citations)
    filename = _safe_filename(payload.query)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}.pdf"'},
    )


# Serve the minimal frontend at /
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
