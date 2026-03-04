"""
agent/tool_schemas.py
OpenAI function-calling JSON schemas for the three agent tools.

Description wording is the primary routing signal — it must be
precise and mutually exclusive to minimise tool-selection errors.
"""

from __future__ import annotations

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "search_paper",
            "description": (
                "Search the Kuznets Curve research paper "
                "'Rethinking Inequality and Economic Development'. "
                "Use this tool for ANY question about the paper's content: "
                "its findings, authors, methodology, datasets, models, "
                "statistical results (RMSE, R², Gini coefficients from the paper), "
                "country-specific results, theoretical framework, formulas defined "
                "in the paper, or any fact that requires reading the document. "
                "Trigger phrases: 'according to the paper', 'based on the study', "
                "'in the paper', 'the authors', 'the research', 'the Kuznets study'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "A natural-language question or keyword phrase "
                            "to search for in the paper."
                        ),
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compute",
            "description": (
                "Perform mathematical calculations, equation solving, "
                "symbolic computation, or precise numerical answers using Wolfram Alpha. "
                "Use this tool whenever the question requires arithmetic, algebra, "
                "calculus (derivatives, integrals), statistics (RMSE, mean, variance, "
                "CAGR), formula evaluation, unit conversion, or any exact numerical "
                "computation. Do NOT use for looking up facts from a document or "
                "retrieving live information from the internet. "
                "Trigger phrases: 'calculate', 'compute', 'solve', 'what is the "
                "integral', 'derivative of', 'evaluate', 'exact value', 'RMSE between', "
                "'CAGR of', 'using the formula'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "A mathematical expression, equation, or computation "
                            "request in plain English or standard notation."
                        ),
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the internet for current, up-to-date, or recent information. "
                "Use this tool for questions about live data, current statistics, "
                "recent news, ongoing events, today's prices, latest reports, "
                "or anything that requires information from 2024, 2025, or 2026 "
                "that would not be in a static research paper or computable by formula. "
                "Do NOT use for content from the Kuznets Curve paper or for pure math. "
                "Trigger phrases: 'current', 'latest', 'recent', 'today', 'now', "
                "'as of 2025', 'as of 2026', 'most recent', 'new', 'announced'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "A search query for live or recent information from the web."
                        ),
                    }
                },
                "required": ["query"],
            },
        },
    },
]
