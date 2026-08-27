"""
Semantic chunking logic.
Instead of splitting text by fixed character count, this splits
text based on semantic meaning shifts between sentences, using
embeddings to detect where the "topic" changes.
"""

from langchain_experimental.text_splitter import SemanticChunker
from langchain_core.documents import Document
from src.config import config


def semantic_chunk_documents(
    documents: list[Document],
    embedding_model,
) -> list[Document]:
    """
    Splits documents into semantically coherent chunks.

    Args:
        documents: list of raw LangChain Documents.
        embedding_model: an embedding model instance (Nomic via Ollama).

    Returns:
        list of chunked Documents, each retaining original metadata.
    """
    splitter = SemanticChunker(
        embeddings=embedding_model,
        breakpoint_threshold_type=config.SEMANTIC_CHUNK_BREAKPOINT_TYPE,
        breakpoint_threshold_amount=config.SEMANTIC_CHUNK_BREAKPOINT_AMOUNT,
    )

    chunked_docs = splitter.split_documents(documents)

    print(f"Semantic chunking done: {len(documents)} docs -> {len(chunked_docs)} chunks")
    return chunked_docs