"""Free LLM backends: local Ollama (default) or Gemini's free tier."""

from __future__ import annotations

from functools import lru_cache

from langchain_core.language_models import BaseChatModel

from agent.config import settings


@lru_cache(maxsize=1)
def get_llm(temperature: float = 0.7) -> BaseChatModel:
    if settings.llm_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=settings.gemini_model, temperature=temperature)

    from langchain_ollama import ChatOllama

    # num_ctx raised so a week of trend signals fits in the prompt.
    return ChatOllama(model=settings.ollama_model, temperature=temperature, num_ctx=16384)


def structured(schema):
    """LLM that returns an instance of the given Pydantic model."""
    return get_llm().with_structured_output(schema)
