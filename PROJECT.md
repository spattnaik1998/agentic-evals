# Project #1: AI Agent Tool Selection Evaluation Harness

## Overview

This project builds a reproducible evaluation framework that measures whether a GPT-powered AI agent correctly routes questions to the right tool. It is the first in a planned series of agent evaluation projects inspired by the Anthropic "Demystifying Evals for AI Agents" blog post.

## Problem Statement

AI agents with multiple tools succeed only when they select the right tool for each query. Mis-routing — sending a math question to web search, or a live-data question to a PDF retriever — produces wrong answers even if each individual tool works correctly. This harness isolates and quantifies that routing decision with statistical rigour.

## Agent Design

The agent is powered by **GPT-4o-mini** via OpenAI function calling with `tool_choice="required"`. It has access to three tools:

| Tool | Function Name | Purpose |
|------|--------------|---------|
| RAG Tool | `search_paper` | Semantic search over a 31-page PDF research paper (Kuznets Curve / Rethinking Inequality) |
| Wolfram Alpha | `compute` | Mathematical calculations, equation solving, statistical computations |
| Serper Web Search | `web_search` | Current events, live data, recent news requiring up-to-date information |

The agent is instructed to **never answer from memory** — it must always call a tool.

## Evaluation Metrics

Two complementary metrics from the Anthropic evaluation framework:

### pass@k (Optimistic)
```
pass@k = 1 - C(n-c, k) / C(n, k)
```
Probability that at least one of k sampled runs is correct. Measures whether the agent *can* solve the task.

### pass^k (Strict)
```
pass^k = (c / n)^k
```
Probability that all k runs are correct. Measures whether the agent *reliably* solves the task. Heavily penalises variance.

Both metrics are computed for k in {1, 3, 5} with n=5 trials per question.

## Evaluation Dataset

**45 hand-crafted questions** split evenly across three categories (15 each):
- **RAG**: Questions about specific findings, statistics, methodology, and data from the Kuznets Curve paper
- **Wolfram**: Mathematical computations, equation solving, RMSE/CAGR calculations
- **Serper**: Current events, live economic data, recent policy news

Questions use explicit disambiguation anchors ("According to the paper...", "Calculate...", "As of 2026...") to make ground-truth tool assignment unambiguous.

## Source Material

- **PDF**: `Kuznets_Curve_Rethinking_Inequality.pdf` -- 31-page research paper used as RAG source
- **Primary reference**: Anthropic Engineering Blog -- Demystifying Evals for AI Agents
- **Metrics reference**: Pass@k vs Pass^k -- philschmid.de

## Running the Evaluation

```bash
# Step 1: Install dependencies
pip install -r requirements.txt

# Step 2: Build RAG index (one-time)
python scripts/build_index.py

# Step 3: Run full evaluation
python scripts/run_eval.py --model gpt-4o-mini --n_trials 5
```

## Expected Outputs

| File | Description |
|------|-------------|
| `results/raw_runs.json` | 225 individual trial results (45 x 5) |
| `results/per_question_metrics.csv` | Per-question pass@k and pass^k for k=1,3,5 |
| `results/aggregate_report.json` | By-category and overall aggregates |
| `reports/summary_report.md` | Human-readable markdown summary |

## Project Structure

```
Agentic_Evals/
├── data/questions.json          # 45 labelled evaluation questions
├── data/rag_index/              # Precomputed PDF chunks + embeddings
├── rag/                         # PDF extraction, embedding, retrieval
├── tools/                       # Wrappers for each agent tool
├── agent/                       # Tool schemas + agent loop
├── eval/                        # Grader, metrics, runner
├── scripts/                     # build_index.py, run_eval.py
├── results/                     # Evaluation outputs
└── reports/                     # Auto-generated summary
```
