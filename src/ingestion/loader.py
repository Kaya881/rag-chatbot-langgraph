"""
Loads documents from the data/raw folder.
Supports PDF, TXT, and CSV files.
"""

import os
from langchain_core.documents import Document

try:
    from langchain_community.document_loaders import (
        PyPDFLoader,
        TextLoader,
        CSVLoader,
    )
except ImportError:
    from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader



def load_documents(raw_data_dir: str) -> list[Document]:
    """
    Walks through raw_data_dir and loads all supported files
    into a list of LangChain Document objects.
    """
    documents = []

    if not os.path.exists(raw_data_dir):
        raise FileNotFoundError(f"Directory not found: {raw_data_dir}")

    for filename in os.listdir(raw_data_dir):
        filepath = os.path.join(raw_data_dir, filename)

        if filename.lower().endswith(".pdf"):
            loader = PyPDFLoader(filepath)
            documents.extend(loader.load())

        elif filename.lower().endswith(".txt"):
            loader = TextLoader(filepath, encoding="utf-8")
            documents.extend(loader.load())

        elif filename.lower().endswith(".csv"):
            loader = CSVLoader(filepath)
            documents.extend(loader.load())

        else:
            print(f"Skipping unsupported file: {filename}")

    print(f"Loaded {len(documents)} raw documents from {raw_data_dir}")
    return documents


def save_uploaded_files(uploaded_files, raw_data_dir: str) -> list[str]:
    """Save uploaded files into the raw data directory for ingestion."""
    os.makedirs(raw_data_dir, exist_ok=True)
    saved_paths = []

    for uploaded_file in uploaded_files:
        filename = os.path.basename(uploaded_file.name)
        target_path = os.path.join(raw_data_dir, filename)
        with open(target_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        saved_paths.append(target_path)

    return saved_paths