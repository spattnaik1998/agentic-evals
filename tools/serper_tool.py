"""
tools/serper_tool.py
web_search(query) → top-3 organic search result snippets from Serper.dev.
"""

from __future__ import annotations

import json
import os

import requests
from dotenv import load_dotenv

load_dotenv()

_SERPER_URL = "https://google.serper.dev/search"
_TOP_N = 3


def web_search(query: str) -> str:
    """
    Search the web for current information using the Serper API.

    Parameters
    ----------
    query : search query string for live/current information

    Returns
    -------
    Formatted string with top-3 organic search result titles and snippets.
    Returns an error string on failure.
    """
    api_key = os.getenv("SERPER_API_KEY")
    if not api_key:
        return "[SERPER ERROR] SERPER_API_KEY not set in environment / .env"

    payload = json.dumps({"q": query, "num": _TOP_N})
    headers = {
        "X-API-KEY": api_key,
        "Content-Type": "application/json",
    }

    try:
        response = requests.post(_SERPER_URL, headers=headers, data=payload, timeout=10)
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as exc:
        return f"[SERPER ERROR] Request failed: {exc}"
    except json.JSONDecodeError as exc:
        return f"[SERPER ERROR] Invalid JSON response: {exc}"

    organic = data.get("organic", [])
    if not organic:
        return "No organic search results returned."

    results = []
    for i, item in enumerate(organic[:_TOP_N], start=1):
        title = item.get("title", "No title")
        snippet = item.get("snippet", "No snippet")
        link = item.get("link", "")
        results.append(f"[{i}] {title}\n    {snippet}\n    {link}")

    return "\n\n".join(results)
