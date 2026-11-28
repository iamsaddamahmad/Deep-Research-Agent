[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

# Deep Research Agent

A multi-agent research pipeline: ask a question, get a cited report — with a
verification loop that catches unsupported claims before they reach you.

## Architecture

```
User query
    │
    ▼
┌─────────┐
│ Planner │  breaks the question into 2-4 searchable sub-questions
└────┬────┘
     ▼
┌────────────┐
│ Researcher │  searches Tavily for each sub-question, collects sources
└────┬───────┘
     ▼
┌────────┐
│ Writer │  drafts a cited report from the collected sources
└────┬───┘
     ▼
┌────────┐
│ Critic │  checks the draft against the actual sources
└────┬───┘
     │
     ├── issues found & loop_count < 2 ──► back to Researcher (targeted re-query)
     │
     └── approved, or max loops hit ──► done
```

This is a **deterministic** graph (fixed edges via LangGraph), not a free-form
agent loop — the only branch point is "does the Critic approve, or do we
re-research." That's a deliberate design choice: it's debuggable, it's
boundable (max 2 loops), and it's easy to reason about failure modes.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env    # then fill in your real API keys
```

You'll need:
- An Anthropic API key (console.anthropic.com)
- A Tavily API key (free tier: 1,000 searches/month — app.tavily.com)

## Run it

```bash
uvicorn main:app --reload
```

Then open `http://localhost:8000` in a browser and ask a question.

## Test the graph directly (no server)

```bash
python graph.py
```

## What to say about this project

The one-line pitch: "A multi-agent research pipeline (LangGraph) with a
verification loop — a Critic agent checks the Writer's draft against the
actual retrieved sources and triggers a targeted re-search when it finds
unsupported claims, capped at 2 loops to stay bounded. A relevance filter
in the Researcher also drops off-topic search results before they ever
reach the Writer. Every run is traced in Langfuse (optional), showing
per-node latency and how often the verification loop actually fires."

## Observability with Langfuse (optional)

1. Sign up free at cloud.langfuse.com, create a project, grab your
   `LANGFUSE_SECRET_KEY` and `LANGFUSE_PUBLIC_KEY`.
2. Add them to `.env`.
3. Run a query — traces show up automatically in the Langfuse dashboard,
   with a breakdown of every node (Planner, Researcher, Writer, Critic),
   their individual LLM calls, token usage, and latency.
4. Leave the keys blank and the app runs exactly the same, just without
   tracing — it's fully optional.

## Next steps (if you want to extend it)

- **Add Docker**: containerize with a `Dockerfile` + `docker-compose.yml`,
  deploy to Fly.io / Render / an AWS EC2 instance.
- **Add your own document RAG**: let users upload a PDF and have the
  Researcher search a local vector store (Chroma) alongside the web.

## License

MIT License. See [LICENSE](LICENSE) for details.