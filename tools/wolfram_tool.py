"""
tools/wolfram_tool.py
compute(query) → Wolfram Alpha short answer string.
"""

from __future__ import annotations

import os

import wolframalpha
from dotenv import load_dotenv

load_dotenv()


def _get_client() -> wolframalpha.Client:
    api_key = os.getenv("WOLFRAM_API_KEY")
    if not api_key:
        raise EnvironmentError("WOLFRAM_API_KEY not set in environment / .env")
    return wolframalpha.Client(api_key)


def compute(query: str) -> str:
    """
    Send a mathematical or computational query to Wolfram Alpha.

    Parameters
    ----------
    query : mathematical expression, equation, or computation request

    Returns
    -------
    Short answer string from Wolfram Alpha, or an error description.
    """
    try:
        client = _get_client()
        res = client.query(query)

        # Try to get the plaintext of the primary result pod
        for pod in res.pods:
            if pod.get("@primary") == "true" or pod.title in (
                "Result",
                "Exact result",
                "Decimal approximation",
                "Solution",
                "Value",
            ):
                for sub in pod.subpods:
                    text = sub.get("plaintext", "").strip()
                    if text:
                        return f"Wolfram Alpha result: {text}"

        # Fallback: first non-empty plaintext from any pod
        for pod in res.pods:
            for sub in pod.subpods:
                text = sub.get("plaintext", "").strip()
                if text:
                    return f"Wolfram Alpha ({pod.title}): {text}"

        return "Wolfram Alpha returned no plaintext result for this query."

    except Exception as exc:
        return f"[WOLFRAM ERROR] {type(exc).__name__}: {exc}"
