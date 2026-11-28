
"""
Planner agent: takes the raw user question and breaks it into
3-5 concrete, searchable sub-questions.
"""

import json
import sys
import os

sys.path.append(
    os.path.join(os.path.dirname(__file__), "..")
)

from llm_provider import get_llm
from langchain_core.runnables import RunnableConfig


# Lazy-initialized so importing this module doesn't require a key.
llm = None


def _llm():
    global llm

    if llm is None:
        llm = get_llm(temperature=0)

    return llm


PLANNER_PROMPT = """You are a research planner. Break the user's question into 3-5
specific, independently searchable sub-questions that together would let someone
write a thorough, comprehensive, well-sourced answer covering the topic in depth.

Rules:
- Each sub-question must be answerable via a web search.
- Each sub-question must be concrete and specific.
- Do not repeat the original question verbatim as one of the sub-questions.
- Return ONLY a valid JSON array of strings, nothing else.

Example output:
[
    "What are the main causes of this issue?",
    "What recent research or statistics explain this issue?",
    "What are the major impacts and challenges?",
    "What solutions or recommendations have experts proposed?"
]

User question: {query}
"""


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
            # [{"type": "text", "text": "[...]"}]
            elif isinstance(item, dict):
                text = item.get("text")

                if text:
                    text_parts.append(text)

        return "".join(text_parts).strip()

    return str(content).strip()


def _parse_sub_questions(
    content,
    original_query: str
) -> list[str]:
    """
    Parse the planner response into a list of sub-questions.

    Supports:
    - A JSON string containing an array of strings.
    - A list of strings.
    - A list of LangChain/Gemini text blocks.

    Falls back to the original question if parsing fails.
    """

    try:

        # Case 1: The response content is already a list.
        if isinstance(content, list):

            # Example:
            # ["Question 1", "Question 2"]
            if all(isinstance(item, str) for item in content):

                sub_questions = content

            else:
                # Example:
                # [{"type": "text", "text": "[...]"}]
                text_parts = []

                for item in content:

                    if isinstance(item, dict):
                        text = item.get("text")

                        if text:
                            text_parts.append(text)

                if not text_parts:
                    raise ValueError(
                        f"Unexpected list content format: {content!r}"
                    )

                content = "".join(text_parts).strip()
                sub_questions = json.loads(content)

        # Case 2: The response content is a JSON string.
        elif isinstance(content, str):

            content = content.strip()

            # Remove Markdown code fences if the model adds them.
            if content.startswith("```"):
                content = content.replace("```json", "")
                content = content.replace("```", "")
                content = content.strip()

            sub_questions = json.loads(content)

        else:
            raise TypeError(
                "Unsupported response content type: "
                f"{type(content).__name__}"
            )

        # Validate the final structure.
        if not isinstance(sub_questions, list):
            raise ValueError(
                "Planner response must be a JSON array."
            )

        if not all(
            isinstance(question, str)
            for question in sub_questions
        ):
            raise ValueError(
                "Every sub-question must be a string."
            )

        # Remove empty questions and whitespace.
        sub_questions = [
            question.strip()
            for question in sub_questions
            if question.strip()
        ]

        if not sub_questions:
            raise ValueError(
                "Planner returned an empty list of questions."
            )

        return sub_questions

    except (
        json.JSONDecodeError,
        TypeError,
        ValueError
    ) as error:

        print(
            f"\nWARNING: Planner parsing failed: {error}",
            file=sys.stderr
        )

        print(
            f"Received planner content: {content!r}",
            file=sys.stderr
        )

        # Safe fallback.
        return [original_query]


def planner_node(
    state: dict,
    config: RunnableConfig = None
) -> dict:
    """
    Generate searchable sub-questions from the user's query.

    Existing LangGraph state structure is preserved:
        sub_questions: list[str]
        loop_count: 0
    """

    query = state["query"]

    # Build the planner prompt.
    prompt = PLANNER_PROMPT.format(
        query=query
    )

    # Invoke the LLM.
    response = _llm().invoke(
        prompt,
        config=config
    )

    # Debugging information.
    print(
        f"Planner response type: "
        f"{type(response.content).__name__}",
        file=sys.stderr
    )

    print(
        f"Planner response content: "
        f"{response.content!r}",
        file=sys.stderr
    )

    # Parse the response safely.
    sub_questions = _parse_sub_questions(
        content=response.content,
        original_query=query
    )

    # Preserve your existing LangGraph workflow.
    return {
        "sub_questions": sub_questions,
        "loop_count": 0
    }
