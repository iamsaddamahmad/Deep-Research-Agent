"""
Researcher agent: runs a Tavily search for every sub-question
(or just the ones the Critic flagged for re-query, on loop 2+),
drops sources whose URLs are confirmed dead, filters out clearly
irrelevant results, and stores the survivors in state.
"""

import sys
import os
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from langchain_core.runnables import RunnableConfig

from search_adapters.tavily_adapter import TavilySearch
from llm_provider import get_llm

_searcher = None
_filter_llm = None


def _get_searcher():
    global _searcher
    if _searcher is None:
        _searcher = TavilySearch()
    return _searcher


def _get_filter_llm():
    # Lazy init, same reasoning as the searcher above.
    global _filter_llm
    if _filter_llm is None:
        _filter_llm = get_llm(temperature=0)
    return _filter_llm


def _is_confirmed_dead(url: str, timeout: float = 3.0) -> bool:
    """
    Checks if a URL is DEFINITELY dead (404/410 Gone). Deliberately
    conservative: timeouts, connection errors, 403s (bot-blocking is
    common on legitimate sites), and any other outcome are treated as
    "keep it" — we only drop what we can positively confirm is gone,
    since a false "dead" verdict silently removes a possibly-good source.
    """
    headers = {"User-Agent": "Mozilla/5.0 (research-agent link checker)"}
    try:
        resp = requests.head(url, timeout=timeout, allow_redirects=True, headers=headers)
        if resp.status_code == 405:  # HEAD not supported — fall back to GET
            resp = requests.get(url, timeout=timeout, allow_redirects=True,
                                 headers=headers, stream=True)
        return resp.status_code in (404, 410)
    except requests.RequestException:
        return False  # couldn't tell — don't penalize the source for it


def _drop_dead_links(sources: list) -> list:
    """Runs liveness checks concurrently so this doesn't add much latency."""
    if not sources:
        return sources

    with ThreadPoolExecutor(max_workers=min(len(sources), 8)) as pool:
        futures = {pool.submit(_is_confirmed_dead, s["url"]): s for s in sources}
        dead = set()
        for future in as_completed(futures):
            source = futures[future]
            try:
                if future.result():
                    dead.add(source["url"])
            except Exception:
                pass  # keep the source if the check itself blew up

    return [s for s in sources if s["url"] not in dead]


RELEVANCE_PROMPT = """You are filtering search results for relevance to a research \
sub-question. Below is the sub-question and a numbered list of search results \
(title + short snippet).

Sub-question: {sub_question}

Results:
{results_block}

Return ONLY a JSON array of the numbers (1-indexed) of results that are genuinely \
relevant and useful for answering the sub-question. Drop results that are off-topic, \
unrelated hardware/product specs, or clearly irrelevant. Return an empty array if none \
are relevant. Example: [1, 3, 4]
"""


def _filter_relevant(sub_question: str, sources: list, config: RunnableConfig = None) -> list:
    """Drop sources that are obviously irrelevant before they reach the Writer."""
    if not sources:
        return sources

    results_block = "\n".join(
        f"{i+1}. {s['title']} — {s['content'][:150]}"
        for i, s in enumerate(sources)
    )
    prompt = RELEVANCE_PROMPT.format(sub_question=sub_question, results_block=results_block)

    try:
        response = _get_filter_llm().invoke(prompt, config=config)
        keep_indices = json.loads(response.content)
        return [sources[i - 1] for i in keep_indices if 1 <= i <= len(sources)]
    except (json.JSONDecodeError, IndexError, TypeError):
        # If the filter call fails for any reason, fail open — keep all
        # sources rather than silently dropping everything.
        return sources


def researcher_node(state: dict, config: RunnableConfig = None) -> dict:
    # First pass: research everything. Later passes: only re-query
    # the sub-questions the Critic flagged as weakly supported.
    questions_to_search = state.get("requery_questions") or state["sub_questions"]

    results = dict(state.get("research_results", {}))  # keep prior results
    for question in questions_to_search:
        raw_results = _get_searcher().search(question, max_results=5)
        alive_results = _drop_dead_links(raw_results)
        results[question] = _filter_relevant(question, alive_results, config=config)

    return {"research_results": results}
