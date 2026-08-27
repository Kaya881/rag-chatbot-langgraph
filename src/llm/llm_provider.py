"""
LLM provider setup with Groq as primary and Gemini as fallback,
matching the existing multi-provider pattern while staying resilient.
"""

import logging
from langchain_core.messages import AIMessage
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from src.config import config

logger = logging.getLogger("rag_chatbot.llm")


class SafeLLM:
    """Simple fallback LLM used when API credentials are missing or unavailable."""

    def __init__(self, fallback_message: str):
        self._fallback_message = fallback_message

    def bind_tools(self, tools):
        return self

    def invoke(self, payload):
        return AIMessage(content=self._fallback_message)


def get_primary_llm():
    """Groq LLM - fast and free-tier friendly."""
    if not config.GROQ_API_KEY:
        logger.warning("GROQ API key missing; using safe fallback LLM")
        return SafeLLM("I’m having trouble reaching the language model right now. Please try again shortly.")

    try:
        return ChatGroq(
            api_key=config.GROQ_API_KEY,
            model=config.GROQ_MODEL,
            temperature=0.3,
        )
    except Exception as exc:
        logger.warning("Failed to initialize Groq LLM: %s", exc)
        return SafeLLM("I’m having trouble reaching the language model right now. Please try again shortly.")


def get_fallback_llm():
    """Gemini LLM - used when Groq is unavailable or fails."""
    if not config.GEMINI_API_KEY:
        logger.warning("GEMINI API key missing; using safe fallback LLM")
        return SafeLLM("I’m having trouble reaching the language model right now. Please try again shortly.")

    try:
        return ChatGoogleGenerativeAI(
            google_api_key=config.GEMINI_API_KEY,
            model=config.GEMINI_MODEL,
            temperature=0.3,
        )
    except Exception as exc:
        logger.warning("Failed to initialize Gemini LLM: %s", exc)
        return SafeLLM("I’m having trouble reaching the language model right now. Please try again shortly.")


def invoke_with_fallback(prompt: str) -> str:
    """Try the primary LLM first, then fall back to the secondary provider."""
    try:
        response = get_primary_llm().invoke(prompt)
        return getattr(response, "content", "") or ""
    except Exception as primary_error:
        logger.warning("Primary LLM failed: %s. Falling back to Gemini...", primary_error)
        try:
            response = get_fallback_llm().invoke(prompt)
            return getattr(response, "content", "") or ""
        except Exception as fallback_error:
            logger.error("Fallback LLM also failed: %s", fallback_error)
            return "Sorry, I’m unable to generate a response right now. Please try again later."


def summarize_content(content: str, sender: str | None = None, subject: str | None = None) -> str:
    """Summarize email-like content into a compact, user-friendly format."""
    if not content or not str(content).strip():
        return ""

    sender_text = f"Sender: {sender}\n" if sender else ""
    subject_text = f"Subject: {subject}\n" if subject else ""
    prompt = f"""Summarize the following message into a concise and professional format.
Use this structure:
Subject:
<subject>

From:
<sender>

Summary:
<2-3 sentence summary>

Important Points:
• point 1
• point 2

Action Required:
<action or None>

Priority:
High/Medium/Low

Message:
{sender_text}{subject_text}{content}"""

    try:
        response = get_primary_llm().invoke(prompt)
        return getattr(response, "content", "") or ""
    except Exception as exc:
        logger.warning("Summarization failed: %s", exc)
        return "A concise summary is unavailable right now."