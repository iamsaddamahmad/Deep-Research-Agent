"""
Picks an LLM provider automatically based on which API key is set in your
.env file — so the agents work with whatever provider you actually have
a key for, without touching agent code.

Priority order (first one found wins), unless you force a specific
provider via LLM_PROVIDER in .env:

    LLM_PROVIDER=anthropic   -> Claude (paid, best structured-output reliability)
    LLM_PROVIDER=gemini      -> Gemini (free tier available)
    LLM_PROVIDER=openai      -> GPT (free trial credits)
    LLM_PROVIDER=openrouter  -> OpenRouter free models (rotating catalog, no cost)

If LLM_PROVIDER isn't set, it auto-picks based on whichever key exists,
checking Anthropic first, then Gemini, then OpenAI, then OpenRouter.
"""

import os


def get_llm(temperature: float = 0):
    forced = os.environ.get("LLM_PROVIDER", "").lower().strip()

    provider = forced or _auto_detect()

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model="claude-sonnet-4-6", temperature=temperature)

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model="gemini-3.6-flash")
        # return ChatGoogleGenerativeAI(model="gemini-3.6-flash", temperature=temperature)

    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model="gpt-4o-mini", temperature=temperature)

    if provider == "openrouter":
        from langchain_openai import ChatOpenAI
        # OpenRouter is OpenAI-compatible: same client, different base_url + key.
        # Default to "openrouter/free" — OpenRouter's own router that auto-picks
        # a currently-available free model for you, so you're never stuck with
        # a hardcoded model ID that rotated out. Override with OPENROUTER_MODEL
        # in .env if you want a specific model instead (see openrouter.ai/models?max_price=0).
        model = os.environ.get("OPENROUTER_MODEL") or "openrouter/free"
        return ChatOpenAI(
            model=model,
            temperature=temperature,
            base_url="https://openrouter.ai/api/v1",
            api_key=os.environ.get("OPENROUTER_API_KEY"),
        )

    raise RuntimeError(
        "No LLM provider configured. Set one of ANTHROPIC_API_KEY, "
        "GOOGLE_API_KEY, OPENAI_API_KEY, or OPENROUTER_API_KEY in your "
        ".env file (or set LLM_PROVIDER explicitly)."
    )


def _auto_detect() -> str:
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.environ.get("GOOGLE_API_KEY"):
        return "gemini"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if os.environ.get("OPENROUTER_API_KEY"):
        return "openrouter"
    return ""
