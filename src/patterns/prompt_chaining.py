"""
Prompt Chaining Pattern: breaks a task into sequential steps, where
each LLM call's output feeds directly into the next step's input.

Example task: write a short blog intro
    Step 1: generate 3 topic angles
    Step 2: pick the best angle and outline it
    Step 3: write the final intro paragraph from that outline
"""

from typing import TypedDict
from langgraph.graph import StateGraph, END
import importlib
import importlib.util

# Try to dynamically import langchain_groq; provide a helpful stub if missing.
_spec = importlib.util.find_spec("langchain_groq")
if _spec is None:
    class ChatGroq:  # pragma: no cover - fallback stub that raises a helpful error on use
        def __init__(self, *args, **kwargs):
            raise ImportError(
                "langchain_groq not found. Install it with `pip install langchain-groq` "
                "or ensure it's available in your environment."
            )
else:
    _mod = importlib.import_module("langchain_groq")
    ChatGroq = getattr(_mod, "ChatGroq")
from src.config import config

_llm = ChatGroq(api_key=config.GROQ_API_KEY, model=config.GROQ_MODEL, temperature=0.7)


class ChainState(TypedDict):
    topic: str
    angles: str
    outline: str
    final_intro: str


def generate_angles(state: ChainState) -> ChainState:
    """Step 1: brainstorm 3 different angles for the topic."""
    prompt = f"Suggest 3 distinct angles to write about the topic: {state['topic']}. List them briefly."
    response = _llm.invoke(prompt)
    state["angles"] = response.content
    return state


def create_outline(state: ChainState) -> ChainState:
    """Step 2: pick the best angle and outline it."""
    prompt = f"""From these angles:
{state['angles']}

Pick the strongest one and write a 3-point outline for a blog intro based on it."""
    response = _llm.invoke(prompt)
    state["outline"] = response.content
    return state


def write_intro(state: ChainState) -> ChainState:
    """Step 3: write the final paragraph from the outline."""
    prompt = f"""Using this outline:
{state['outline']}

Write a compelling 3-sentence blog introduction paragraph."""
    response = _llm.invoke(prompt)
    state["final_intro"] = response.content
    return state


def build_chaining_graph():
    workflow = StateGraph(ChainState)

    workflow.add_node("generate_angles", generate_angles)
    workflow.add_node("create_outline", create_outline)
    workflow.add_node("write_intro", write_intro)

    workflow.set_entry_point("generate_angles")
    workflow.add_edge("generate_angles", "create_outline")
    workflow.add_edge("create_outline", "write_intro")
    workflow.add_edge("write_intro", END)

    return workflow.compile()