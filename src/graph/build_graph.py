"""
Builds the master agent graph with routing, tool-calling (with human-in-
the-loop approval for sensitive tools), orchestrator-workers,
parallelization, prompt chaining, evaluator-optimizer, and graceful halt handling.
"""

import sqlite3
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
import importlib

try:
    _mod = importlib.import_module("langgraph.checkpoint.sqlite")
    SqliteSaver = getattr(_mod, "SqliteSaver")
except Exception:
    SqliteSaver = None

from src.graph.state import GraphState
from src.graph.nodes import (
    ALL_TOOLS,
    master_router_node,
    route_decision,
    agent_node,
    simple_finalize_node,
    orchestrator_node,
    dispatch_workers,
    worker_node,
    synthesize_node,
    evaluator_node,
    eval_decision,
    retry_simple_node,
    finalize_node,
    route_after_agent,
    human_approval_node,
    approval_decision,
    cancel_tool_node,
    halt_node,
)


def build_agent_graph():
    workflow = StateGraph(GraphState)

    workflow.add_node("master_router", master_router_node)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", ToolNode(ALL_TOOLS))
    workflow.add_node("simple_finalize", simple_finalize_node)
    workflow.add_node("human_approval", human_approval_node)
    workflow.add_node("cancel_tool", cancel_tool_node)
    workflow.add_node("halt", halt_node)

    workflow.add_node("orchestrator", orchestrator_node)
    workflow.add_node("worker", worker_node)
    workflow.add_node("synthesize", synthesize_node)

    workflow.add_node("evaluator", evaluator_node)
    workflow.add_node("retry_simple", retry_simple_node)
    workflow.add_node("finalize", finalize_node)

    workflow.set_entry_point("master_router")
    workflow.add_conditional_edges(
        "master_router", route_decision, {"simple": "agent", "complex": "orchestrator"}
    )

    workflow.add_conditional_edges(
        "agent",
        route_after_agent,
        {"tools": "tools", "human_approval": "human_approval", "simple_finalize": "simple_finalize", "halt": "halt"},
    )
    workflow.add_edge("tools", "agent")

    workflow.add_conditional_edges(
        "human_approval",
        approval_decision,
        {"tools": "tools", "cancel_tool": "cancel_tool"},
    )
    workflow.add_edge("cancel_tool", "agent")
    workflow.add_edge("halt", END)

    workflow.add_edge("simple_finalize", "evaluator")

    workflow.add_conditional_edges("orchestrator", dispatch_workers, ["worker"])
    workflow.add_edge("worker", "synthesize")
    workflow.add_edge("synthesize", "evaluator")

    workflow.add_conditional_edges(
        "evaluator",
        eval_decision,
        {"finalize": "finalize", "retry_simple": "retry_simple", "retry_complex": "synthesize"},
    )
    workflow.add_edge("retry_simple", "simple_finalize")
    workflow.add_edge("finalize", END)

    if SqliteSaver is not None:
        conn = sqlite3.connect("graph_checkpoints.db", check_same_thread=False)
        checkpointer = SqliteSaver(conn)
    else:
        checkpointer = None

    return workflow.compile(checkpointer=checkpointer)