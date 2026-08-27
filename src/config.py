"""
Central configuration file for the RAG chatbot.
All environment variables and constants are loaded here.
"""

import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    # --- LLM API Keys ---
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

    # --- Ollama (for Nomic Embed Text) ---
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    EMBEDDING_MODEL = "nomic-embed-text"

    # --- ChromaDB ---
    CHROMA_DB_DIR = os.getenv("CHROMA_DB_DIR", "./chroma_db")
    COLLECTION_NAME = os.getenv("COLLECTION_NAME", "rag_collection")

    # --- LLM Models ---
    GROQ_MODEL = "llama-3.3-70b-versatile"
    GEMINI_MODEL = "gemini-flash-latest"

    # --- Chunking ---
    SEMANTIC_CHUNK_BREAKPOINT_TYPE = "percentile"  # percentile | standard_deviation | interquartile
    SEMANTIC_CHUNK_BREAKPOINT_AMOUNT = 90

    # --- Retrieval ---
    TOP_K_RESULTS = 4

    # --- Data ---
    RAW_DATA_DIR = "./data/raw"

    # --- Email configuration ---
    SENDER_EMAIL = os.getenv("SENDER_EMAIL") or os.getenv("MAILTRAP_SENDER")
    SENDER_APP_PASSWORD = os.getenv("SENDER_APP_PASSWORD") or os.getenv("SMTP_PASSWORD") or os.getenv("MAILTRAP_PASSWORD")
    SMTP_HOST = os.getenv("SMTP_HOST") or os.getenv("MAILTRAP_HOST", "smtp.gmail.com")
    SMTP_PORT = int(os.getenv("SMTP_PORT") or os.getenv("MAILTRAP_PORT", "587"))
    SMTP_USERNAME = os.getenv("SMTP_USERNAME") or os.getenv("MAILTRAP_USERNAME")
    SMTP_PASSWORD = os.getenv("SMTP_PASSWORD") or os.getenv("SENDER_APP_PASSWORD") or os.getenv("MAILTRAP_PASSWORD")
    SMTP_USE_TLS = os.getenv("SMTP_USE_TLS", "true").lower() in {"1", "true", "yes", "on"}
    SMTP_USE_SSL = os.getenv("SMTP_USE_SSL", "false").lower() in {"1", "true", "yes", "on"}
    SMTP_TIMEOUT = int(os.getenv("SMTP_TIMEOUT", "10"))
    SMTP_SENDER = os.getenv("SMTP_SENDER") or os.getenv("SENDER_EMAIL") or os.getenv("MAILTRAP_SENDER", "noreply@example.com")
    # --- LangSmith Observability ---
    LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "false")
    LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
    LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "rag_chatbot") 

config = Config()