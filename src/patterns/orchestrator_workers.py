"""
Orchestrator-Workers Pattern: an orchestrator LLM dynamically breaks
a task into subtasks (the number/nature of subtasks isn't fixed in
code -- the LLM decides), then worker LLM calls handle each subtask,
and results are synthesized.

Example: research task -- orchestrator decides which sub-questions
to research, workers answer each, then a final synthesis combines them.
"""

import importlib
import json
from typing import TypedDict
from langgraph.graph import StateGraph, END
from src.config import config

try:
    ChatGroq = importlib.import_module("langchain_groq").ChatGroq
except ModuleNotFoundError as exc:
    raise ImportError(
        "Missing dependency `langchain_groq`. Install it with `pip install langchain-groq`."
    ) from exc

_llm = ChatGroq(api_key=config.GROQ_API_KEY, model=config.GROQ_MODEL, temperature=0.3)


class OrchestratorState(TypedDict):
    task: str
    subtasks: list[str]
    worker_results: list[str]
    final_synthesis: str


def orchestrate(state: OrchestratorState) -> OrchestratorState:
    """
    The orchestrator decides how to break down the task.
    Returns a JSON list of subtasks -- the number is decided by the LLM,
    not hardcoded.
    """
    prompt = f"""Break down this task into 2-4 focused sub-questions that,
when answered together, fully address the task. Respond ONLY with a JSON
list of strings, nothing else.

Task: {state['task']}"""

    response = _llm.invoke(prompt).content.strip()
    # Clean potential markdown fencing
    response = response.replace("```json", "").replace("```", "").strip()

    try:
        subtasks = json.loads(response)
    except json.JSONDecodeError:
        subtasks = [state["task"]]  # fallback: treat whole task as one subtask

    state["subtasks"] = subtasks
    return state


def run_workers(state: OrchestratorState) -> OrchestratorState:
    """
    Each subtask gets its own worker LLM call. Since the number of
    subtasks is dynamic, we loop here rather than defining fixed nodes.
    """
    results = []
    for subtask in state["subtasks"]:
        prompt = f"Answer this focused question concisely:\n{subtask}"
        answer = _llm.invoke(prompt).content
        results.append(f"Q: {subtask}\nA: {answer}")

    state["worker_results"] = results
    return state


def synthesize(state: OrchestratorState) -> OrchestratorState:
    """Combine all worker results into one coherent final answer."""
    combined = "\n\n".join(state["worker_results"])
    prompt = f"""Synthesize these sub-answers into one coherent response
to the original task.

Original task: {state['task']}

Sub-answers:
{combined}

Synthesized answer:"""
    state["final_synthesis"] = _llm.invoke(prompt).content
    return state


def build_orchestrator_graph():
    workflow = StateGraph(OrchestratorState)

    workflow.add_node("orchestrate", orchestrate)
    workflow.add_node("run_workers", run_workers)
    workflow.add_node("synthesize", synthesize)

    workflow.set_entry_point("orchestrate")
    workflow.add_edge("orchestrate", "run_workers")
    workflow.add_edge("run_workers", "synthesize")
    workflow.add_edge("synthesize", END)

    return workflow.compile()