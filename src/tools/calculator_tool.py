"""
Safe calculator tool using numexpr (no arbitrary eval/exec).
"""

import numexpr
from langchain_core.tools import tool


@tool
def calculate(expression: str) -> str:
    """
    Evaluate a mathematical expression safely.
    Use this for any arithmetic, percentage, or numeric calculation.
    Example input: "23 * 4 + 10 / 2"
    """
    try:
        result = numexpr.evaluate(expression).item()
        return f"Result: {result}"
    except Exception as e:
        return f"Could not calculate '{expression}': {str(e)}"