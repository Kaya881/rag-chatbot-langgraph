"""
Evaluator-Optimizer Pattern: one LLM call generates a response, another
LLM call evaluates it against criteria. If it doesn't pass, the graph
loops back to regenerate with feedback -- until it passes or a max
retry limit is hit.

Example: generate a product tagline, evaluate if it's catchy and under
10 words, loop back with feedback if not.
"""

from typing import TypedDict
from langgraph.graph import StateGraph, END
try:
    import importlib
    ChatGroq = importlib.import_module("langchain_groq").ChatGroq
except Exception:  # pragma: no cover - fallback for missing dependency in dev env
    class ChatGroq:  # minimal fallback to provide clearer error if used
        def __init__(self, *args, **kwargs):
            raise ImportError(
                "langchain_groq is not installed. Install it with `pip install langchain-groq` to use ChatGroq."
            )
from src.config import config

_llm = ChatGroq(api_key=config.GROQ_API_KEY, model=config.GROQ_MODEL, temperature=0.7)


class EvalOptState(TypedDict):
    product: str
    tagline: str
    feedback: str
    passed: bool
    attempts: int


def generate_tagline(state: EvalOptState) -> EvalOptState:
    feedback_note = f"\nPrevious feedback to address: {state['feedback']}" if state.get("feedback") else ""
    prompt = f"""Write a catchy tagline (under 10 words) for this product: {state['product']}{feedback_note}"""

    state["tagline"] = _llm.invoke(prompt).content.strip()
    state["attempts"] = state.get("attempts", 0) + 1
    return state


def evaluate_tagline(state: EvalOptState) -> EvalOptState:
    prompt = f"""Evaluate this tagline against two criteria:
1. Is it under 10 words?
2. Is it catchy and memorable?

Tagline: "{state['tagline']}"

Respond with exactly one line starting with PASS or FAIL, followed by
a brief reason. Example: "FAIL: too long, 14 words" or "PASS: concise and catchy"."""

    result = _llm.invoke(prompt).content.strip()
    state["passed"] = result.upper().startswith("PASS")
    state["feedback"] = result
    return state


def should_continue(state: EvalOptState) -> str:
    """Loop back to generate if failed AND under max attempts, else end."""
    if state["passed"] or state["attempts"] >= 3:
        return "end"
    return "retry"


def build_evaluator_graph():
    workflow = StateGraph(EvalOptState)

    workflow.add_node("generate_tagline", generate_tagline)
    workflow.add_node("evaluate_tagline", evaluate_tagline)

    workflow.set_entry_point("generate_tagline")
    workflow.add_edge("generate_tagline", "evaluate_tagline")

    workflow.add_conditional_edges(
        "evaluate_tagline",
        should_continue,
        {
            "retry": "generate_tagline",  # LOOP back
            "end": END,
        },
    )

    return workflow.compile()