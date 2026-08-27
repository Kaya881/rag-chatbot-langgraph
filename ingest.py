"""
Standalone ingestion script.
Run this once (or whenever your dataset changes) to:
    1. Load raw documents
    2. Semantically chunk them
    3. Generate embeddings via Nomic (Ollama)
    4. Store them in ChromaDB

Usage:
    python ingest.py
"""

from src.config import config
from src.ingestion.loader import load_documents
from src.ingestion.chunker import semantic_chunk_documents
from src.ingestion.embeddings import get_embedding_model
from src.vectorstore.chroma_store import build_vectorstore


def main():
    print("Step 1: Loading documents...")
    documents = load_documents(config.RAW_DATA_DIR)

    if not documents:
        print("No documents found. Please add files to data/raw/")
        return

    print("Step 2: Setting up embedding model (Nomic via Ollama)...")
    embedding_model = get_embedding_model()

    print("Step 3: Performing semantic chunking...")
    chunks = semantic_chunk_documents(documents, embedding_model)

    print("Step 4: Building and persisting Chroma vectorstore...")
    build_vectorstore(chunks, embedding_model)

    print("Ingestion complete! Your chatbot is ready to answer questions.")


if __name__ == "__main__":
    main()