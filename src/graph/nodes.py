"""
All graph nodes: the existing tool-calling agent (simple path), plus
routing, orchestrator-workers, parallelization, prompt chaining,
 evaluator-optimizer, and human-in-the-loop nodes for the complex path.
"""

import json
import logging
import re

from langchain_core.messages import SystemMessage, AIMessage as BaseAIMessage, HumanMessage, ToolMessage
from langgraph.types import Send, interrupt

from src.llm.llm_provider import get_primary_llm, get_fallback_llm, summarize_content
from src.tools.weather_tool import get_weather
from src.tools.calculator_tool import calculate
from src.tools.websearch_tool import web_search
from src.tools.calendar_tool import create_calendar_event
from src.tools.email_tool import send_email
from src.tools.design_tool import get_design_links
from src.tools.rag_tool import search_knowledge_base

logger = logging.getLogger("rag_chatbot.graph")


"""
Helpers to convert between runtime LangChain message objects and simple
primitive dicts that are safe to serialize in graph state/checkpoints.
"""


def to_primitive_msg(msg):
    if msg is None:
        return None
    # If already a plain dict, assume it's primitive
    if isinstance(msg, dict):
        return msg
    # If the message object provides dict()/to_dict(), prefer that
    if hasattr(msg, "dict"):
        try:
            return msg.dict()
        except Exception:
            pass
    if hasattr(msg, "to_dict"):
        try:
            return msg.to_dict()
        except Exception:
            pass
    # Fallback: build a minimal primitive representation
    return {"type": getattr(msg, "type", "ai"), "content": getattr(msg, "content", str(msg))}


def to_lc_message(raw):
    """Convert a primitive dict (from graph state) back to a LangChain message object."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        return raw
    t = raw.get("type", "ai").lower()
    content = raw.get("content", "")
    if t == "system" or t == "systemmessage" or t == "system_message":
        return SystemMessage(content=content)
    if t == "human" or t == "humanmessage" or t == "human_message":
        return HumanMessage(content=content)
    if t == "tool" or t == "toolmessage":
        return ToolMessage(content=content)
    # default to AI message
    return BaseAIMessage(content=content)


def get_msg_attr(msg, attr):
    if isinstance(msg, dict):
        return msg.get(attr)
    return getattr(msg, attr, None)


ALL_TOOLS = [
    get_weather,
    calculate,
    web_search,
    create_calendar_event,
    send_email,
    get_design_links,
    search_knowledge_base,
]

_primary_llm = get_primary_llm()
_primary_with_tools = _primary_llm.bind_tools(ALL_TOOLS)

_fallback_llm = get_fallback_llm()
_fallback_with_tools = _fallback_llm.bind_tools(ALL_TOOLS)

_plain_llm = get_primary_llm()

SYSTEM_PROMPT = """You are a helpful multi-purpose assistant with access to tools:
weather lookup, calculator, web search, calendar event creation, email sending,
design template links, and an internal knowledge base search.

Use a tool whenever the question requires it. If the user is just chatting
casually, respond directly without calling any tool. Always be concise and clear."""

MAX_TOOL_FAILURES = 2
MAX_EVAL_ATTEMPTS = 2


def _clean_display_text(text: str) -> str:
    if not text:
        return ""

    cleaned = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def _ensure_messages(state):
    raw = state.get("messages") or []
    # Convert any stored primitive dicts into LangChain message objects for runtime use
    messages = [to_lc_message(m) for m in raw]
    if not messages or not isinstance(messages[0], SystemMessage):
        return [SystemMessage(content=SYSTEM_PROMPT)] + list(messages)
    return list(messages)


def _tool_failure_count(messages) -> int:
    failures = 0
    for message in reversed(messages):
        content = str(getattr(message, "content", "") or "")
        lowered = content.lower()
        if any(token in lowered for token in ["error", "failed", "exception", "could not", "unable"]):
            failures += 1
    return failures


def _build_email_tool_call_from_message(text: str):
    """Create a deterministic email tool call from an explicit user request."""
    if not text:
        return None

    lowered = text.lower()
    if not any(keyword in lowered for keyword in ["send an email", "send email", "email", "mail"]):
        return None

    match = re.search(r"\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b", text, re.IGNORECASE)
    if not match:
        return None

    to_address = match.group(0)
    subject = "Email from chatbot"
    body = text

    subject_match = re.search(r"subject(?:\s*[:=]\s*|\s+)(.+?)(?=(?:\bbody\b|\bmessage\b|$))", text, re.IGNORECASE)
    if subject_match:
        subject = subject_match.group(1).strip()

    body_match = re.search(r"body(?:\s*[:=]\s*|\s+)(.+)", text, re.IGNORECASE)
    if body_match:
        body = body_match.group(1).strip()
    elif subject_match:
        body = text[subject_match.end():].strip() or body

    # Return a primitive dict representation so it can be safely persisted
    return {
        "type": "ai",
        "content": "I’m preparing that email request for your approval.",
        "tool_calls": [
            {
                "name": "send_email",
                "args": {"to_address": to_address, "subject": subject, "body": body},
                "id": "email_tool_call",
                "type": "tool_call",
            }
        ],
    }


# ============================================================
# ROUTING PATTERN
# ============================================================

def master_router_node(state):
    """Classify the latest user message as SIMPLE or COMPLEX."""
    last_user_msg = ""
    messages = _ensure_messages(state)
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            last_user_msg = msg.content
            break

    prompt = f"""Classify this user message as exactly one word: SIMPLE or COMPLEX.

Use COMPLEX only if the message requires breaking down into multiple
sub-questions or a multi-part in-depth analysis (e.g. "compare X and Y",
"explain the pros and cons of...", "give me a detailed breakdown of...").
Use SIMPLE for everything else, including casual chat, single facts,
weather, calculations, or single-tool requests.

Message: {last_user_msg}

Category:"""

    result = _plain_llm.invoke(prompt).content.strip().upper()
    route = "complex" if "COMPLEX" in result else "simple"
    return {"route": route, "task": last_user_msg}


def route_decision(state):
    return state["route"]


# ============================================================
# SIMPLE PATH: existing tool-calling agent
# ============================================================

def agent_node(state):
    """Run the main reasoning step and safely recover from LLM or tool issues."""
    messages = _ensure_messages(state)

    explicit_email_request = None
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            explicit_email_request = _build_email_tool_call_from_message(message.content)
            break

    if explicit_email_request is not None:
        return {"messages": [to_primitive_msg(explicit_email_request)], "tool_failure_count": state.get("tool_failure_count", 0)}

    try:
        response = _primary_with_tools.invoke(messages)
        failure_count = state.get("tool_failure_count", 0) + _tool_failure_count(messages)
        return {"messages": [to_primitive_msg(response)], "tool_failure_count": min(failure_count, MAX_TOOL_FAILURES)}
    except Exception as primary_error:
        logger.warning("Primary LLM tool-call failed: %s", primary_error)
        try:
            response = _fallback_with_tools.invoke(messages)
            failure_count = state.get("tool_failure_count", 0) + _tool_failure_count(messages)
            return {"messages": [to_primitive_msg(response)], "tool_failure_count": min(failure_count, MAX_TOOL_FAILURES)}
        except Exception as fallback_error:
            logger.error("Fallback LLM also failed: %s", fallback_error)
            error_message = {"type": "ai", "content": "I ran into an issue processing that request. Could you rephrase it?"}
            return {"messages": [error_message], "tool_failure_count": MAX_TOOL_FAILURES}


def simple_finalize_node(state):
    """Pulls the agent's final answer into draft_answer for evaluation."""
    raw = state.get("messages") or []
    msgs = [to_lc_message(m) for m in raw]
    last_content = getattr(msgs[-1], "content", "") if msgs else ""
    return {"draft_answer": _clean_display_text(last_content)}


# ============================================================
# ORCHESTRATOR-WORKERS + PARALLELIZATION PATTERN (complex path)
# ============================================================

def orchestrator_node(state):
    """Dynamically breaks the complex task into 2-4 focused sub-questions."""
    prompt = f"""Break this task into 2-4 focused sub-questions that,
when answered together, fully address it. Respond ONLY with a JSON
list of strings, nothing else.

Task: {state['task']}"""

    response = _plain_llm.invoke(prompt).content.strip()
    response = response.replace("```json", "").replace("```", "").strip()

    try:
        subtasks = json.loads(response)
        if not isinstance(subtasks, list) or not subtasks:
            subtasks = [state["task"]]
    except json.JSONDecodeError:
        subtasks = [state["task"]]

    return {"subtasks": subtasks}


def dispatch_workers(state):
    """Fans out one send per subtask for parallel execution."""
    return [Send("worker", {"subtask": subtask}) for subtask in state["subtasks"]]


def worker_node(state):
    """Each worker answers one subtask independently."""
    subtask = state["subtask"]
    prompt = f"Answer this focused question concisely (2-3 sentences):\n{subtask}"
    answer = _plain_llm.invoke(prompt).content
    return {"worker_results": [f"Q: {subtask}\nA: {answer}"]}


def synthesize_node(state):
    """Synthesize the worker results into one clear draft answer."""
    combined = "\n\n".join(state["worker_results"])
    feedback_note = ""
    if state.get("eval_feedback"):
        feedback_note = f"\n\nPrevious attempt's feedback to address: {state['eval_feedback']}"

    prompt = f"""Synthesize these sub-answers into one coherent, well-organized
response to the original task.

Original task: {state['task']}

Sub-answers:
{combined}{feedback_note}

Synthesized answer:"""

    draft = _plain_llm.invoke(prompt).content
    return {"draft_answer": draft}


# ============================================================
# EVALUATOR-OPTIMIZER PATTERN (shared by both paths)
# ============================================================

def evaluator_node(state):
    """Evaluate the draft answer for relevance, clarity, and completeness."""
    prompt = f"""Evaluate this answer against the original question.
Criteria: is it relevant, complete, and clearly written?

Question: {state['task'] or 'N/A'}

Answer: {state['draft_answer']}

Respond with exactly one line starting with PASS or FAIL, followed by
a brief reason."""

    result = _plain_llm.invoke(prompt).content.strip()
    passed = result.upper().startswith("PASS")
    attempts = state.get("eval_attempts", 0) + 1

    return {"eval_passed": passed, "eval_feedback": result, "eval_attempts": attempts}


def eval_decision(state):
    """Stop retrying after the cap to avoid infinite loops."""
    if state.get("halted"):
        return "finalize"
    if state.get("eval_passed") or state.get("eval_attempts", 0) >= MAX_EVAL_ATTEMPTS:
        return "finalize"
    return "retry_" + state["route"]


def retry_simple_node(state):
    """Retry the simple path with evaluator feedback."""
    feedback_msg = HumanMessage(
        content=f"Your previous answer needs improvement. Feedback: {state['eval_feedback']}. Please try again."
    )
    # Convert stored primitives to LangChain messages for the retry
    messages = [to_lc_message(m) for m in (state.get("messages") or [])] + [feedback_msg]
    response = _primary_with_tools.invoke([SystemMessage(content=SYSTEM_PROMPT)] + messages)
    return {"messages": [to_primitive_msg(response)]}


def finalize_node(state):
    """Append the final evaluated answer to the message history."""
    if state.get("halted"):
        reason = state.get("halt_reason") or "Execution stopped gracefully."
        return {"messages": [{"type": "ai", "content": _clean_display_text(reason)}]}
    return {"messages": [{"type": "ai", "content": _clean_display_text(state.get("draft_answer", ""))}]}


SENSITIVE_TOOLS = {"send_email"}


def route_after_agent(state):
    """Route to tools, human approval, finalization, or safe halt."""
    if state.get("halted"):
        return "halt"

    if not state.get("messages"):
        return "halt"
    raw_last = (state.get("messages") or [])[-1]
    if isinstance(raw_last, dict):
        tool_calls = raw_last.get("tool_calls")
    else:
        tool_calls = getattr(raw_last, "tool_calls", None)

    if not tool_calls:
        return "simple_finalize"

    if state.get("tool_failure_count", 0) >= MAX_TOOL_FAILURES:
        return "halt"

    tool_names = {tc["name"] for tc in tool_calls}
    if tool_names & SENSITIVE_TOOLS:
        return "human_approval"
    return "tools"


def human_approval_node(state):
    """Pause execution until the human approves or denies the tool action."""
    raw_last = (state.get("messages") or [])[-1]
    if isinstance(raw_last, dict):
        tool_call = raw_last.get("tool_calls", [])[0]
    else:
        tool_call = raw_last.tool_calls[0]
    payload = {
        "action": "approve_tool",
        "tool_name": tool_call["name"],
        "tool_args": tool_call["args"],
    }
    decision = interrupt(payload)
    decision_value = str(decision or "deny").lower()
    approved = decision_value == "approve"
    history = list(state.get("approval_history") or [])
    history.append({"tool_name": tool_call["name"], "decision": decision_value})

    return {
        "tool_approved": approved,
        "last_human_decision": decision_value,
        "approval_history": history,
        "pending_approval": payload,
    }


def approval_decision(state):
    return "tools" if state.get("tool_approved") else "cancel_tool"


def cancel_tool_node(state):
    """Create a tool message for cancelled actions and keep the conversation stable."""
    raw_last = (state.get("messages") or [])[-1]
    tool_calls = raw_last.get("tool_calls", []) if isinstance(raw_last, dict) else getattr(raw_last, "tool_calls", [])
    # Return primitive tool messages
    tool_messages = [
        {"type": "tool", "content": "This action was cancelled by the user.", "tool_call_id": tc.get("id")}
        for tc in tool_calls
    ]
    return {"messages": tool_messages}


def halt_node(state):
    """Emit a graceful halt message when the graph should stop."""
    reason = state.get("halt_reason") or "Execution stopped gracefully."
    return {"messages": [{"type": "ai", "content": _clean_display_text(reason)}], "halted": True}