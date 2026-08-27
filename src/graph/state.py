"""
Shared state schema for the master agent graph, combining tool-calling,
routing, orchestrator-workers (with parallelization), prompt chaining,
and evaluator-optimizer patterns.
"""

import operator
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages


class GraphState(TypedDict):
    messages: Annotated[list, add_messages]
    room_id: str
    user_name: str

    route: str
    task: str

    subtasks: list[str]
    worker_results: Annotated[list[str], operator.add]

    draft_answer: str

    eval_feedback: str
    eval_passed: bool
    eval_attempts: int

    tool_approved: bool
    last_human_decision: str
    approval_history: list[dict]
    tool_failure_count: int
    halt_reason: str
    halted: bool
    pending_approval: dict | None