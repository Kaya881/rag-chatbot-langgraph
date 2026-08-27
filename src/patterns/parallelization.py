"""
Parallelization Pattern: runs multiple independent LLM calls
simultaneously (fan-out), then combines their results (fan-in).

Example: review a piece of text from 3 independent angles at once
    - Grammar check
    - Fact-check style critique
    - Tone/clarity check
Then combine into a single summary report.
"""

from typing import TypedDict, TYPE_CHECKING
from langgraph.graph import StateGraph, END, START

# Help linters and type-checkers understand the external dependency while
# providing a safe runtime fallback when the package is not installed.
if TYPE_CHECKING:  # pragma: no cover - used only for static type checkers
    from langchain_groq import ChatGroq  # type: ignore
else:
    try:
        from langchain_groq import ChatGroq
    except Exception:  # pragma: no cover - fallback for environments without the package
        class ChatGroq:  # minimal stub to satisfy runtime usage and produce clear error
            def __init__(self, *args, **kwargs):
                pass

            class _Resp:
                def __init__(self, msg: str):
                    self.content = msg

            def invoke(self, *args, **kwargs):
                raise RuntimeError(
                    "langchain_groq is not installed or could not be imported. "
                    "Install the package or configure your environment to use the real ChatGroq client."
                )
from src.config import config

_llm = ChatGroq(api_key=config.GROQ_API_KEY, model=config.GROQ_MODEL, temperature=0.3)


class ParallelState(TypedDict):
    text: str
    grammar_review: str
    clarity_review: str
    tone_review: str
    combined_report: str


def check_grammar(state: ParallelState) -> ParallelState:
    prompt = f"Review this text for grammar issues only, briefly:\n{state['text']}"
    state["grammar_review"] = _llm.invoke(prompt).content
    return state


def check_clarity(state: ParallelState) -> ParallelState:
    prompt = f"Review this text for clarity issues only, briefly:\n{state['text']}"
    state["clarity_review"] = _llm.invoke(prompt).content
    return state


def check_tone(state: ParallelState) -> ParallelState:
    prompt = f"Review this text for tone issues only, briefly:\n{state['text']}"
    state["tone_review"] = _llm.invoke(prompt).content
    return state


def combine_reviews(state: ParallelState) -> ParallelState:
    state["combined_report"] = f"""FULL REVIEW REPORT
==================
Grammar: {state['grammar_review']}

Clarity: {state['clarity_review']}

Tone: {state['tone_review']}"""
    return state


def build_parallel_graph():
    workflow = StateGraph(ParallelState)

    workflow.add_node("check_grammar", check_grammar)
    workflow.add_node("check_clarity", check_clarity)
    workflow.add_node("check_tone", check_tone)
    workflow.add_node("combine_reviews", combine_reviews)

    # Fan-out: START branches into all three simultaneously
    workflow.set_entry_point("check_grammar")

    # This is the key part: all three nodes start from the graph's entry,
    # and all three must complete before combine_reviews runs
    from langgraph.graph import START
    workflow.add_edge(START, "check_grammar")
    workflow.add_edge(START, "check_clarity")
    workflow.add_edge(START, "check_tone")

    # Fan-in: combine_reviews waits for all three to finish
    workflow.add_edge("check_grammar", "combine_reviews")
    workflow.add_edge("check_clarity", "combine_reviews")
    workflow.add_edge("check_tone", "combine_reviews")
    workflow.add_edge("combine_reviews", END)

    return workflow.compile()