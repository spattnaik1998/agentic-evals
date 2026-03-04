"""
agent/agent_loop.py
Runs one agent turn and returns which tool was selected (and its args).

The agent is NOT asked to execute the tool — only to decide which one
to call. This isolates the routing decision for clean evaluation.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError

from agent.tool_schemas import TOOL_SCHEMAS

load_dotenv()

SYSTEM_PROMPT = """You are a research assistant. You MUST use one of the provided tools to answer every question. Never answer from your own knowledge or memory.

Choose the most appropriate tool:
- search_paper: for questions about the Kuznets Curve research paper — its findings, methodology, authors, data, statistical results, or any content from the document.
- compute: for mathematical calculations, equation solving, statistical computations (RMSE, CAGR, integrals, derivatives), or precise numerical answers.
- web_search: for current events, recent news, live data, or anything requiring up-to-date information from the internet (2024, 2025, 2026)."""


def run_agent_once(
    question: str,
    model: str = "gpt-4o-mini",
    temperature: float = 1.0,
    max_retries: int = 3,
) -> dict[str, Any]:
    """
    Send a single question to the agent and return its tool selection.

    Parameters
    ----------
    question     : the evaluation question to route
    model        : OpenAI model ID (default: gpt-4o-mini)
    temperature  : sampling temperature — use 1.0 for pass@k semantics
    max_retries  : number of retries on RateLimitError

    Returns
    -------
    dict with keys:
        - tool_called (str)   : function name chosen by the model
        - tool_args   (dict)  : arguments the model passed to the function
        - raw_response (dict) : full API response content (for debugging)

    Raises
    ------
    RuntimeError if the model fails to call a tool after all retries.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY not set in environment / .env")
    client = OpenAI(api_key=api_key)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=TOOL_SCHEMAS,
                tool_choice="required",  # CRITICAL: forces a tool call every time
                temperature=temperature,
            )
            break
        except RateLimitError as exc:
            last_exc = exc
            wait = 2 ** (attempt + 1)  # 2, 4, 8 seconds
            print(f"  RateLimitError on attempt {attempt + 1}. Sleeping {wait}s …")
            time.sleep(wait)
    else:
        raise RuntimeError(
            f"Agent failed after {max_retries} attempts. Last error: {last_exc}"
        )

    choice = response.choices[0]
    message = choice.message

    # With tool_choice="required", finish_reason should always be "tool_calls"
    if choice.finish_reason != "tool_calls" or not message.tool_calls:
        raise RuntimeError(
            f"Model did not call a tool (finish_reason={choice.finish_reason!r}). "
            "Ensure tool_choice='required' is working."
        )

    # We care about the first (and only expected) tool call
    tool_call = message.tool_calls[0]
    tool_name = tool_call.function.name
    try:
        tool_args = json.loads(tool_call.function.arguments)
    except json.JSONDecodeError:
        tool_args = {"raw": tool_call.function.arguments}

    return {
        "tool_called": tool_name,
        "tool_args": tool_args,
        "raw_response": {
            "finish_reason": choice.finish_reason,
            "model": response.model,
            "usage": {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
            },
        },
    }
