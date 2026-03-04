"""
eval/grader.py
Maps OpenAI function names to tool categories and grades individual runs.
"""

from __future__ import annotations

# Maps the function name the model calls → the expected_tool category label
TOOL_NAME_MAP: dict[str, str] = {
    "search_paper": "rag_tool",
    "compute":      "wolfram_tool",
    "web_search":   "serper_tool",
}


def grade(tool_called: str, expected_tool: str) -> bool:
    """
    Return True if the tool the agent called matches the expected tool.

    Parameters
    ----------
    tool_called   : function name returned by the model (e.g. "search_paper")
    expected_tool : category label from questions.json (e.g. "rag_tool")

    Returns
    -------
    bool — True if correct, False otherwise
    """
    mapped = TOOL_NAME_MAP.get(tool_called)
    return mapped == expected_tool


def category_from_tool(tool_called: str) -> str | None:
    """
    Return the category label for a function name, or None if unrecognised.
    """
    return TOOL_NAME_MAP.get(tool_called)
