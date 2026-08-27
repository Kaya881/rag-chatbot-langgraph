"""
Sets up Nomic Embed Text embeddings via Ollama.
Make sure Ollama is running locally and the model is pulled:
    ollama pull nomic-embed-text
"""

from langchain_ollama import OllamaEmbeddings
from src.config import config


def get_embedding_model() -> OllamaEmbeddings:
    """
    Returns an OllamaEmbeddings instance configured for
    the nomic-embed-text model.
    """
    return OllamaEmbeddings(
        model=config.EMBEDDING_MODEL,
        base_url=config.OLLAMA_BASE_URL,
    )