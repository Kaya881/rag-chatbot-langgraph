"""
Routing Pattern: classifies input, then sends it down one of several
specialized paths, each with its own prompt/handling logic.

Example: a customer message router — billing vs technical vs general.
"""

from typing import TypedDict, Literal, TYPE_CHECKING
from langgraph.graph import StateGraph, END

if TYPE_CHECKING:
    # For type checkers only; avoids unresolved-import warnings in editors
    from langchain_groq import ChatGroq  # type: ignore
else:
    try:
        from langchain_groq import ChatGroq
    except ImportError:  # pragma: no cover - optional dependency
        class ChatGroq:  # type: ignore[override]
            def __init__(self, *args, **kwargs):
                raise ImportError(
                    "langchain_groq is required. Install it with `pip install langchain-groq`."
                )

from src.config import config

_llm = ChatGroq(api_key=config.GROQ_API_KEY, model=config.GROQ_MODEL, temperature=0.2)


class RouteState(TypedDict):
    message: str
    category: str
    response: str


def classify(state: RouteState) -> RouteState:
    prompt = f"""Classify this customer message into exactly one word:
BILLING, TECHNICAL, or GENERAL.

Message: {state['message']}

Category:"""
    result = _llm.invoke(prompt).content.strip().upper()
    state["category"] = result
    return state


def handle_billing(state: RouteState) -> RouteState:
    prompt = f"You are a billing support specialist. Respond to: {state['message']}"
    state["response"] = _llm.invoke(prompt).content
    return state


def handle_technical(state: RouteState) -> RouteState:
    prompt = f"You are a technical support engineer. Respond to: {state['message']}"
    state["response"] = _llm.invoke(prompt).content
    return state


def handle_general(state: RouteState) -> RouteState:
    prompt = f"You are a friendly general support agent. Respond to: {state['message']}"
    state["response"] = _llm.invoke(prompt).content
    return state


def route_decision(state: RouteState) -> Literal["billing", "technical", "general"]:
    if "BILLING" in state["category"]:
        return "billing"
    elif "TECHNICAL" in state["category"]:
        return "technical"
    return "general"


def build_routing_graph():
    workflow = StateGraph(RouteState)

    workflow.add_node("classify", classify)
    workflow.add_node("billing", handle_billing)
    workflow.add_node("technical", handle_technical)
    workflow.add_node("general", handle_general)

    workflow.set_entry_point("classify")
    workflow.add_conditional_edges(
        "classify",
        route_decision,
        {"billing": "billing", "technical": "technical", "general": "general"},
    )
    workflow.add_edge("billing", END)
    workflow.add_edge("technical", END)
    workflow.add_edge("general", END)

    return workflow.compile()