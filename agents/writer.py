
"""
Writer agent: synthesizes all gathered sources into a cited report.

Runs once for the initial draft, and again after any Critic-triggered
re-research loop to produce the final version.

Citation numbering and the Sources list are NOT left to the LLM.
The LLM writes [n] inline markers referencing the numbered source list.
After generation, we programmatically extract which numbers were used,
remap them to a clean 1..N sequence, and build the citations list from
the original source data.
"""

import re
import sys
import os

sys.path.append(
    os.path.join(os.path.dirname(__file__), "..")
)

from llm_provider import get_llm
from langchain_core.runnables import RunnableConfig


# Lazy initialization so importing this module does not require an API key.
llm = None


def _llm():
    global llm

    if llm is None:
        llm = get_llm(temperature=0.3)

    return llm


def _content_to_text(content) -> str:
    """
    Convert LLM response content into plain text.

    Supports:
    - A regular string
    - A list of strings
    - A list of LangChain/Gemini content blocks
    """

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        text_parts = []

        for item in content:

            # Example: ["Part 1", "Part 2"]
            if isinstance(item, str):
                text_parts.append(item)

            # Example:
            # [{"type": "text", "text": "Generated report"}]
            elif isinstance(item, dict):
                text = item.get("text")

                if text:
                    text_parts.append(text)

        return "".join(text_parts).strip()

    # Safe fallback for unexpected content types.
    return str(content).strip()


WRITER_PROMPT = """You are a research writer producing an in-depth,
comprehensive report — not a brief summary. Using ONLY the sources
provided below, thoroughly answer the user's question in detail.

Depth and structure:

- Cover EVERY sub-question with its own section (use ## headings),
  not just a passing mention.
- Within each section, explain the mechanisms, reasoning, and
  specifics — not just a one-line conclusion.
- Where sources give examples, numbers, named standards, or
  step-by-step detail, include them rather than summarizing them away.
- Add a brief introduction that frames the question and a conclusion
  that synthesizes the sections together and notes any remaining gaps
  or open questions.
- Aim for genuine depth: a reader should come away with a real
  working understanding, not just a list of buzzwords.

Rules:

- Every non-obvious claim must be traceable to a source below.
- Cite sources inline like [1], [2] matching the numbered source list.
  Add the citation directly after the sentence or clause it supports.
- If the sources don't fully answer part of the question, say so
  explicitly rather than filling the gap with unsourced knowledge.
- If a source is clearly irrelevant to the question, simply don't cite it.
- Do NOT write a "Sources" section, bibliography, or reference list
  yourself. It will be generated automatically from your inline
  [n] citations.
- End your report after the main content, with no trailing source list.

User question: {query}

Sources (grouped by sub-question):

{sources_block}
"""


def _format_sources(research_results: dict) -> tuple[str, list]:
    """
    Flatten all sources into one numbered list the writer can cite.

    Returns:
        sources_block: Formatted sources for the LLM prompt.
        numbered_sources: Original source objects in numbered order.
    """

    numbered_sources = []
    blocks = []
    counter = 1

    for sub_question, sources in research_results.items():

        blocks.append(
            f"\nSub-question: {sub_question}"
        )

        for source in sources:

            numbered_sources.append(source)

            title = source.get("title", "Untitled source")
            url = source.get("url", "")
            content = source.get("content", "")

            blocks.append(
                f"[{counter}] {title} ({url})\n"
                f"{content[:1800]}"
            )

            counter += 1

    return "\n".join(blocks), numbered_sources


def _strip_any_llm_written_sources_section(text: str) -> str:
    """
    Safety net: if the model ignores the instruction and writes its own
    Sources/References section anyway, cut it off.

    Matches headings such as:
        Sources
        ## Sources
        **Sources**
        References
        ## References
        Bibliography
    """

    pattern = re.compile(
        r"(?im)^[ \t]*(?:#{1,3}[ \t]*)?"
        r"(?:\*\*[ \t]*)?"
        r"(sources|references|bibliography)"
        r"(?:[ \t]*\*\*)?[ \t]*:?[ \t]*$"
    )

    match = pattern.search(text)

    if match:
        return text[:match.start()].rstrip()

    return text


def _renumber_citations(
    text: str,
    numbered_sources: list
) -> tuple[str, list]:
    """
    Find every [n] citation used by the model.

    Remap the used citation numbers to a clean 1..N sequence.
    Rewrite inline markers and build the citations list using the
    original source title and URL.
    """

    cited_numbers = sorted(
        set(
            int(number)
            for number in re.findall(
                r"\[(\d+)\]",
                text
            )
            if 1 <= int(number) <= len(numbered_sources)
        )
    )

    old_to_new = {
        old_number: new_number
        for new_number, old_number in enumerate(
            cited_numbers,
            start=1
        )
    }

    def replace_citation(match):
        old_number = int(match.group(1))
        new_number = old_to_new.get(old_number)

        # Remove citations that point to an invalid source number.
        return f"[{new_number}]" if new_number else ""

    renumbered_text = re.sub(
        r"\[(\d+)\]",
        replace_citation,
        text
    )

    citations = [
        {
            "n": new_number,
            "title": numbered_sources[old_number - 1].get(
                "title",
                "Untitled source"
            ),
            "url": numbered_sources[old_number - 1].get(
                "url",
                ""
            ),
        }
        for old_number, new_number in sorted(
            old_to_new.items(),
            key=lambda item: item[1]
        )
    ]

    return renumbered_text, citations


def writer_node(
    state: dict,
    config: RunnableConfig = None
) -> dict:
    """
    Generate the final research report.

    Existing workflow:
        1. Format gathered sources.
        2. Generate report using the LLM.
        3. Validate report length.
        4. Remove any LLM-generated Sources section.
        5. Renumber citations.
        6. Return final_report and citations.
    """

    # Step 1: Format the research sources.
    sources_block, numbered_sources = _format_sources(
        state["research_results"]
    )

    # Step 2: Build the writer prompt.
    prompt = WRITER_PROMPT.format(
        query=state["query"],
        sources_block=sources_block
    )

    # Step 3: Invoke the LLM.
    response = _llm().invoke(
        prompt,
        config=config
    )

    # Step 4: Normalize the LLM response content.
    #
    # Gemini/LangChain may return either a string or a list.
    # Convert it into plain text before using string operations.
    writer_content = _content_to_text(
        response.content
    )

    # Optional debugging information.
    print(
        f"Writer response type: "
        f"{type(response.content).__name__}",
        file=sys.stderr
    )

    # Step 5: Sanity check the generated report.
    #
    # A comprehensive report should not be suspiciously short.
    if len(writer_content) < 200:

        print(
            "\nWARNING: Writer LLM returned a suspiciously "
            f"short response ({len(writer_content)} chars) "
            "for what should be a comprehensive report.\n"
            f"Raw response: {response.content!r}\n"
            "If you're on OpenRouter, check that "
            "LLM_PROVIDER/OPENROUTER_MODEL in .env points "
            "to a real pinned model, not the "
            "'openrouter/free' auto-router — it can pick "
            "an unsuitable model.\n",
            file=sys.stderr
        )

    # Step 6: Remove any Sources/References section generated by the LLM.
    cleaned = _strip_any_llm_written_sources_section(
        writer_content
    )

    # Step 7: Extract and renumber citations.
    #
    # The citations are built from the original source data,
    # not from source information generated by the LLM.
    final_text, citations = _renumber_citations(
        cleaned,
        numbered_sources
    )

    # Step 8: Preserve the existing LangGraph state structure.
    return {
        "final_report": final_text,
        "citations": citations
    }
