"""
Standalone Streamlit page to test and visualize each agentic pattern
independently: Prompt Chaining, Routing, Parallelization,
Orchestrator-Workers, and Evaluator-Optimizer.

Run with: streamlit run patterns_demo.py
"""

import streamlit as st

from src.patterns.prompt_chaining import build_chaining_graph
from src.patterns.routing import build_routing_graph
from src.patterns.parallelization import build_parallel_graph
from src.patterns.orchestrator_workers import build_orchestrator_graph
from src.patterns.evaluator_optimizer import build_evaluator_graph

st.set_page_config(page_title="Agentic Patterns Demo", page_icon="🧩", layout="wide")
st.title("🧩 Agentic Design Patterns — Live Demo")

pattern = st.sidebar.radio(
    "Choose a pattern to test",
    ["Prompt Chaining", "Routing", "Parallelization", "Orchestrator-Workers", "Evaluator-Optimizer"],
)

st.sidebar.markdown("---")
show_graph = st.sidebar.checkbox("Show graph structure", value=True)


def render_graph(graph):
    if show_graph:
        try:
            st.image(graph.get_graph().draw_mermaid_png())
        except Exception:
            st.text(graph.get_graph().draw_ascii())


if pattern == "Prompt Chaining":
    st.header("Prompt Chaining")
    st.caption("Sequential steps: angles → outline → final intro")
    graph = build_chaining_graph()
    render_graph(graph)

    topic = st.text_input("Blog topic", value="the future of remote work")
    if st.button("Run Chain"):
        with st.spinner("Running chain..."):
            result = graph.invoke({"topic": topic, "angles": "", "outline": "", "final_intro": ""})
        st.subheader("Step 1: Angles")
        st.write(result["angles"])
        st.subheader("Step 2: Outline")
        st.write(result["outline"])
        st.subheader("Step 3: Final Intro")
        st.success(result["final_intro"])


elif pattern == "Routing":
    st.header("Routing")
    st.caption("Classifies message, routes to a specialized handler")
    graph = build_routing_graph()
    render_graph(graph)

    message = st.text_area("Customer message", value="My internet keeps disconnecting every hour")
    if st.button("Route Message"):
        with st.spinner("Routing..."):
            result = graph.invoke({"message": message, "category": "", "response": ""})
        st.write(f"**Detected category:** {result['category']}")
        st.success(result["response"])


elif pattern == "Parallelization":
    st.header("Parallelization")
    st.caption("Grammar, clarity, and tone checks run simultaneously, then combine")
    graph = build_parallel_graph()
    render_graph(graph)

    text = st.text_area(
        "Text to review",
        value="Their going to the store tomorow, and there really exited about it, i think there gonna buy alot of stuff.",
    )
    if st.button("Run Parallel Review"):
        with st.spinner("Running 3 checks in parallel..."):
            result = graph.invoke({
                "text": text, "grammar_review": "", "clarity_review": "",
                "tone_review": "", "combined_report": "",
            })
        st.text(result["combined_report"])


elif pattern == "Orchestrator-Workers":
    st.header("Orchestrator-Workers")
    st.caption("Orchestrator dynamically decides subtasks, workers answer each, synthesis combines them")
    graph = build_orchestrator_graph()
    render_graph(graph)

    task = st.text_area("Research task", value="Explain the pros and cons of remote work for small startups")
    if st.button("Run Orchestrator"):
        with st.spinner("Orchestrating..."):
            result = graph.invoke({
                "task": task, "subtasks": [], "worker_results": [], "final_synthesis": "",
            })
        st.subheader("Subtasks decided by orchestrator")
        for s in result["subtasks"]:
            st.write(f"- {s}")
        st.subheader("Final synthesis")
        st.success(result["final_synthesis"])


elif pattern == "Evaluator-Optimizer":
    st.header("Evaluator-Optimizer")
    st.caption("Generates a tagline, evaluates it, loops back with feedback if it fails")
    graph = build_evaluator_graph()
    render_graph(graph)

    product = st.text_input("Product", value="a reusable water bottle that tracks hydration")
    if st.button("Run Evaluator Loop"):
        with st.spinner("Generating and evaluating..."):
            result = graph.invoke({
                "product": product, "tagline": "", "feedback": "",
                "passed": False, "attempts": 0,
            })
        st.write(f"**Attempts taken:** {result['attempts']}")
        st.write(f"**Final feedback:** {result['feedback']}")
        st.success(f"**Final tagline:** {result['tagline']}")