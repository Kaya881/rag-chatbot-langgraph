"""
Wrapper around ChromaDB for storing and retrieving embedded chunks.
"""

from langchain_chroma import Chroma
from langchain_core.documents import Document
from src.config import config


def build_vectorstore(chunks: list[Document], embedding_model) -> Chroma:
    """
    Creates (or overwrites) a Chroma vector store from given chunks.
    """
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        collection_name=config.COLLECTION_NAME,
        persist_directory=config.CHROMA_DB_DIR,
    )
    print(f"Vectorstore built and persisted at {config.CHROMA_DB_DIR}")
    return vectorstore


def load_vectorstore(embedding_model) -> Chroma:
    """
    Loads an existing persisted Chroma vector store.
    """
    vectorstore = Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=embedding_model,
        persist_directory=config.CHROMA_DB_DIR,
    )
    return vectorstore


def get_retriever(vectorstore: Chroma, k: int = None):
    """
    Returns a retriever object from the vectorstore.
    """
    k = k or config.TOP_K_RESULTS
    return vectorstore.as_retriever(search_kwargs={"k": k})