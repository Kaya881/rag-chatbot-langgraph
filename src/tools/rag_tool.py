"""
Wraps the ChromaDB retriever as a LangGraph tool, so the agent can
decide when to look into the internal knowledge base vs. use other tools.
"""

from langchain_core.tools import tool
from src.ingestion.embeddings import get_embedding_model
from src.vectorstore.chroma_store import load_vectorstore, get_retriever


def _get_retriever():
    embedding_model = get_embedding_model()
    vectorstore = load_vectorstore(embedding_model)
    return get_retriever(vectorstore)


@tool
def search_knowledge_base(query: str) -> str:
    """
    Search the internal document knowledge base (uploaded PDFs/text/CSV data).
    Use this when the user asks a question that requires looking up
    specific information from the ingested documents.
    """
    try:
        retriever = _get_retriever()
        docs = retriever.invoke(query)
    except Exception:
        return (
            "Knowledge base is unavailable right now. "
            "Please upload documents and rebuild the vector store."
        )

    if not docs:
        return "No relevant information found in the knowledge base."
    return "\n\n".join([doc.page_content for doc in docs])
