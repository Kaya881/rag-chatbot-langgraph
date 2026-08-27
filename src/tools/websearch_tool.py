"""
Web search tool using DuckDuckGo (free, no API key needed).
"""

from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool

_search_engine = DuckDuckGoSearchRun()


@tool
def web_search(query: str) -> str:
    """
    Search the web for current information, news, or facts
    that are not present in the internal knowledge base.
    """
    try:
        return _search_engine.run(query)
    except Exception as e:
        return f"Web search failed: {str(e)}"