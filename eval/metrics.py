"""
eval/metrics.py
pass@k and pass^k metrics with edge-case guards.

Definitions
-----------
n : total trials per question (fixed, e.g. 5)
c : number of correct trials
k : number of trials to sample (k ∈ {1, 3, 5})

pass@k  (optimistic) = 1 - C(n-c, k) / C(n, k)
  → probability at least one of k sampled runs is correct
  → edge case: if n-c < k, return 1.0 (impossible to sample k wrong)

pass^k  (strict) = (c / n)^k
  → probability all k runs are correct
  → edge case: n=0 → return 0.0
"""

from __future__ import annotations

import math
from typing import Sequence


def _comb(n: int, k: int) -> float:
    """Return C(n, k) as a float; returns 0.0 for invalid inputs (n < 0 or k > n)."""
    if k < 0 or k > n or n < 0:
        return 0.0
    return float(math.comb(n, k))


def pass_at_k(n: int, c: int, k: int) -> float:
    """
    Compute pass@k (optimistic): P(at least one of k sampled runs is correct).

    Parameters
    ----------
    n : total number of trials
    c : number of correct trials (0 <= c <= n)
    k : number of trials to sample (1 <= k <= n)

    Returns
    -------
    float in [0.0, 1.0]
    """
    if n <= 0:
        return 0.0
    if c < 0:
        c = 0
    if c > n:
        c = n
    # If there are fewer wrong answers than k, impossible to draw k wrong ones
    if (n - c) < k:
        return 1.0
    denom = _comb(n, k)
    if denom == 0.0:
        return 0.0
    return 1.0 - _comb(n - c, k) / denom


def pass_hat_k(n: int, c: int, k: int) -> float:
    """
    Compute pass^k (strict): P(all k sampled runs are correct).

    Parameters
    ----------
    n : total number of trials
    c : number of correct trials (0 <= c <= n)
    k : number of trials to sample (k >= 1)

    Returns
    -------
    float in [0.0, 1.0]
    """
    if n <= 0:
        return 0.0
    if c <= 0:
        return 0.0
    return (c / n) ** k


def compute_all_metrics(
    n: int,
    c: int,
    ks: Sequence[int] = (1, 3, 5),
) -> dict[str, float]:
    """
    Compute pass@k and pass^k for multiple values of k.

    Parameters
    ----------
    n  : total trials
    c  : correct trials
    ks : iterable of k values to compute

    Returns
    -------
    dict with keys like 'pass_at_1', 'pass_hat_1', 'pass_at_3', etc.
    plus 'accuracy' = c/n.
    """
    result: dict[str, float] = {
        "n": float(n),
        "c": float(c),
        "accuracy": c / n if n > 0 else 0.0,
    }
    for k in ks:
        result[f"pass_at_{k}"] = pass_at_k(n, c, k)
        result[f"pass_hat_{k}"] = pass_hat_k(n, c, k)
    return result


def aggregate_metrics(
    per_question: list[dict[str, float]],
    ks: Sequence[int] = (1, 3, 5),
) -> dict[str, float]:
    """
    Average per-question metrics across a list of metric dicts.

    Parameters
    ----------
    per_question : list of dicts from compute_all_metrics()
    ks           : k values to aggregate

    Returns
    -------
    dict with mean values for each metric key.
    """
    if not per_question:
        return {}

    keys = ["accuracy"] + [f"pass_at_{k}" for k in ks] + [f"pass_hat_{k}" for k in ks]
    agg: dict[str, float] = {}
    for key in keys:
        values = [d[key] for d in per_question if key in d]
        agg[key] = sum(values) / len(values) if values else 0.0

    agg["n_questions"] = float(len(per_question))
    total_correct = sum(int(d.get("c", 0)) for d in per_question)
    total_trials = sum(int(d.get("n", 0)) for d in per_question)
    agg["total_correct"] = float(total_correct)
    agg["total_trials"] = float(total_trials)

    return agg
