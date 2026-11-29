"""
agents/llm.py
─────────────
Shared Groq LLM client.

One ChatGroq object is created lazily and reused by every agent, so the HTTP
connection stays warm. Creating a new client per call made each agent call
take ~20s on a cold connection (measured) vs ~0.5s when the client is reused.

Model is configurable via the GROQ_MODEL env var (Groq retired
llama-3.3-70b-versatile on 2026-08-16).
"""
import os
from functools import lru_cache

from langchain_groq import ChatGroq

DEFAULT_MODEL = "openai/gpt-oss-120b"


@lru_cache(maxsize=1)
def get_llm() -> ChatGroq:
    return ChatGroq(model=os.getenv("GROQ_MODEL", DEFAULT_MODEL), temperature=0.0)
