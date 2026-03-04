"""
eval/runner.py
Orchestrates n trials per question, with retry logic and rate-limit handling.

For each question:
  - Runs the agent n times (default n=5)
  - 0.5-second sleep between every call
  - Exponential backoff on RateLimitError (handled inside agent_loop)
  - Records each trial result to raw_runs.json
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.agent_loop import run_agent_once
from eval.grader import grade


def run_evaluation(
    questions: list[dict[str, Any]],
    n_trials: int = 5,
    model: str = "gpt-4o-mini",
    temperature: float = 1.0,
    inter_call_sleep: float = 0.5,
    output_path: str | Path = "results/raw_runs.json",
    resume: bool = True,
) -> list[dict[str, Any]]:
    """
    Run n_trials of the agent for each question and collect results.

    Parameters
    ----------
    questions        : list of question dicts from questions.json
    n_trials         : number of trials per question (default 5)
    model            : OpenAI model to use
    temperature      : sampling temperature
    inter_call_sleep : seconds to sleep between each API call
    output_path      : where to write raw_runs.json
    resume           : if True, skip questions that already have n_trials results

    Returns
    -------
    list of trial result dicts (one per trial)
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load existing runs if resuming
    all_runs: list[dict[str, Any]] = []
    if resume and output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            all_runs = json.load(f)
        print(f"Resuming: loaded {len(all_runs)} existing trial results.")

    # Build a map of question_id → list of existing runs
    existing: dict[str, list[dict]] = {}
    for run in all_runs:
        existing.setdefault(run["question_id"], []).append(run)

    total_questions = len(questions)
    for q_idx, question in enumerate(questions):
        qid = question["id"]
        already_done = len(existing.get(qid, []))

        if already_done >= n_trials:
            print(
                f"[{q_idx+1}/{total_questions}] {qid} — skipping "
                f"({already_done} trials already done)"
            )
            continue

        trials_to_run = n_trials - already_done
        print(
            f"[{q_idx+1}/{total_questions}] {qid} "
            f"— running {trials_to_run} trial(s) "
            f"(model={model}, category={question['category']})"
        )

        for trial_num in range(already_done + 1, n_trials + 1):
            try:
                result = run_agent_once(
                    question["question"],
                    model=model,
                    temperature=temperature,
                )
                tool_called = result["tool_called"]
                tool_args = result["tool_args"]
                correct = grade(tool_called, question["expected_tool"])
                error = None
            except Exception as exc:
                print(f"  Trial {trial_num} ERROR: {exc}")
                tool_called = "ERROR"
                tool_args = {}
                correct = False
                error = str(exc)

            run_record: dict[str, Any] = {
                "question_id": qid,
                "category": question["category"],
                "trial": trial_num,
                "expected_tool": question["expected_tool"],
                "tool_called": tool_called,
                "tool_args": tool_args,
                "correct": correct,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            if error:
                run_record["error"] = error

            all_runs.append(run_record)
            existing.setdefault(qid, []).append(run_record)

            status = "✓" if correct else "✗"
            print(
                f"  Trial {trial_num}/{n_trials}: {status} "
                f"called={tool_called!r} expected={question['expected_tool']!r}"
            )

            # Save after every trial (safe checkpointing)
            _save_runs(all_runs, output_path)

            if trial_num < n_trials:
                time.sleep(inter_call_sleep)

        # Brief pause between questions
        if q_idx < total_questions - 1:
            time.sleep(inter_call_sleep)

    return all_runs


def _save_runs(runs: list[dict[str, Any]], path: Path) -> None:
    """Atomically write runs to JSON."""
    tmp_path = path.with_suffix(".tmp.json")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(runs, f, ensure_ascii=False, indent=2)
    tmp_path.replace(path)
