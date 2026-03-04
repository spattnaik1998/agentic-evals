"""
scripts/run_eval.py
Entry point for the full evaluation pipeline.

Steps:
  1. Load questions from data/questions.json
  2. Run agent on each question for n_trials (default 5)
  3. Grade each trial
  4. Compute pass@k and pass^k metrics per question
  5. Aggregate by category and overall
  6. Write results/per_question_metrics.csv
  7. Write results/aggregate_report.json
  8. Generate reports/summary_report.md

Usage:
    python scripts/run_eval.py
    python scripts/run_eval.py --model gpt-4o-mini --n_trials 5
    python scripts/run_eval.py --no-resume   # restart from scratch
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from eval.runner import run_evaluation
from eval.metrics import compute_all_metrics, aggregate_metrics

KS = [1, 3, 5]
RESULTS_DIR = Path("results")
REPORTS_DIR = Path("reports")


def load_questions(path: str | Path = "data/questions.json") -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_per_question_metrics(
    raw_runs: list[dict],
    questions: list[dict],
    n_trials: int,
) -> list[dict]:
    """Aggregate trials per question and compute metrics."""
    # Group runs by question_id
    runs_by_qid: dict[str, list[dict]] = defaultdict(list)
    for run in raw_runs:
        runs_by_qid[run["question_id"]].append(run)

    # Build a lookup for question metadata
    q_meta = {q["id"]: q for q in questions}

    rows = []
    for qid, runs in sorted(runs_by_qid.items()):
        n = len(runs)
        c = sum(1 for r in runs if r.get("correct"))
        metrics = compute_all_metrics(n, c, ks=KS)
        meta = q_meta.get(qid, {})
        row = {
            "question_id": qid,
            "category": meta.get("category", "unknown"),
            "difficulty": meta.get("difficulty", "unknown"),
            **metrics,
        }
        rows.append(row)
    return rows


def write_per_question_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    # Reorder columns
    first_cols = ["question_id", "category", "difficulty", "n", "c", "accuracy"]
    metric_cols = sorted([c for c in df.columns if c not in first_cols])
    df = df[first_cols + metric_cols]
    df.to_csv(path, index=False, float_format="%.4f")
    print(f"  Saved per-question CSV: {path}")


def build_aggregate_report(
    per_question_rows: list[dict],
    categories: list[str],
) -> dict:
    """Build by-category and overall aggregate metric dicts."""
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "ks": KS,
        "categories": {},
        "overall": {},
    }

    all_metrics = []
    for category in categories:
        cat_rows = [r for r in per_question_rows if r["category"] == category]
        if not cat_rows:
            continue
        cat_metrics = [
            {k: v for k, v in r.items() if k not in ("question_id", "category", "difficulty")}
            for r in cat_rows
        ]
        agg = aggregate_metrics(cat_metrics, ks=KS)
        report["categories"][category] = agg
        all_metrics.extend(cat_metrics)

    overall = aggregate_metrics(all_metrics, ks=KS)
    report["overall"] = overall
    return report


def generate_summary_report(
    aggregate: dict,
    per_question_rows: list[dict],
    output_path: Path,
) -> None:
    """Write a human-readable markdown summary."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Evaluation Summary Report",
        f"\n**Generated:** {aggregate['generated_at']}",
        f"\n**k values evaluated:** {aggregate['ks']}",
        "",
    ]

    # Overall metrics table
    overall = aggregate["overall"]
    lines += [
        "## Overall Results",
        "",
        f"- **Total questions:** {int(overall.get('n_questions', 0))}",
        f"- **Total trials:** {int(overall.get('total_trials', 0))}",
        f"- **Total correct:** {int(overall.get('total_correct', 0))}",
        f"- **Overall accuracy:** {overall.get('accuracy', 0):.1%}",
        "",
        "| Metric | k=1 | k=3 | k=5 |",
        "|--------|-----|-----|-----|",
        f"| pass@k | {overall.get('pass_at_1', 0):.3f} | {overall.get('pass_at_3', 0):.3f} | {overall.get('pass_at_5', 0):.3f} |",
        f"| pass^k | {overall.get('pass_hat_1', 0):.3f} | {overall.get('pass_hat_3', 0):.3f} | {overall.get('pass_hat_5', 0):.3f} |",
        "",
    ]

    # By-category table
    lines += [
        "## Results by Category",
        "",
        "| Category | Questions | Accuracy | pass@1 | pass@3 | pass@5 | pass^1 | pass^3 | pass^5 |",
        "|----------|-----------|----------|--------|--------|--------|--------|--------|--------|",
    ]
    for cat, metrics in aggregate["categories"].items():
        lines.append(
            f"| {cat} "
            f"| {int(metrics.get('n_questions', 0))} "
            f"| {metrics.get('accuracy', 0):.1%} "
            f"| {metrics.get('pass_at_1', 0):.3f} "
            f"| {metrics.get('pass_at_3', 0):.3f} "
            f"| {metrics.get('pass_at_5', 0):.3f} "
            f"| {metrics.get('pass_hat_1', 0):.3f} "
            f"| {metrics.get('pass_hat_3', 0):.3f} "
            f"| {metrics.get('pass_hat_5', 0):.3f} |"
        )

    # Per-question detail table
    lines += [
        "",
        "## Per-Question Results",
        "",
        "| ID | Category | Difficulty | n | c | Accuracy | pass@1 | pass@3 | pass@5 | pass^1 | pass^3 | pass^5 |",
        "|----|----------|------------|---|---|----------|--------|--------|--------|--------|--------|--------|",
    ]
    for row in per_question_rows:
        lines.append(
            f"| {row['question_id']} "
            f"| {row['category']} "
            f"| {row['difficulty']} "
            f"| {int(row['n'])} "
            f"| {int(row['c'])} "
            f"| {row['accuracy']:.1%} "
            f"| {row.get('pass_at_1', 0):.3f} "
            f"| {row.get('pass_at_3', 0):.3f} "
            f"| {row.get('pass_at_5', 0):.3f} "
            f"| {row.get('pass_hat_1', 0):.3f} "
            f"| {row.get('pass_hat_3', 0):.3f} "
            f"| {row.get('pass_hat_5', 0):.3f} |"
        )

    # Sanity checks
    lines += [
        "",
        "## Metric Sanity Checks",
        "",
    ]
    violations = []
    for row in per_question_rows:
        n, c = int(row["n"]), int(row["c"])
        # pass@5 with n=5 should equal 1.0 when c>=1, 0.0 when c=0
        p5 = row.get("pass_at_5", -1)
        if n == 5:
            if c >= 1 and abs(p5 - 1.0) > 1e-9:
                violations.append(f"  {row['question_id']}: pass@5 should be 1.0 (c={c}) but got {p5:.4f}")
            if c == 0 and abs(p5) > 1e-9:
                violations.append(f"  {row['question_id']}: pass@5 should be 0.0 (c=0) but got {p5:.4f}")

    if violations:
        lines.append("**WARNINGS:**")
        lines.extend(violations)
    else:
        lines.append("All sanity checks passed.")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  Saved summary report: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the agent tool-selection evaluation.")
    parser.add_argument("--model", default="gpt-4o-mini", help="OpenAI model ID")
    parser.add_argument("--n_trials", type=int, default=5, help="Trials per question")
    parser.add_argument("--questions", default="data/questions.json")
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Start fresh (ignore existing raw_runs.json)",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.5,
        help="Seconds to sleep between API calls (default 0.5)",
    )
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_runs_path = RESULTS_DIR / "raw_runs.json"

    print("=" * 60)
    print("AI Agent Tool Selection Evaluation")
    print(f"  Model     : {args.model}")
    print(f"  Trials/Q  : {args.n_trials}")
    print(f"  Questions : {args.questions}")
    print(f"  Resume    : {not args.no_resume}")
    print("=" * 60)

    # 1. Load questions
    questions = load_questions(args.questions)
    print(f"\nLoaded {len(questions)} questions.")
    categories = sorted(set(q["category"] for q in questions))

    # 2. Run evaluation
    print(f"\n--- Running Evaluation ({len(questions)} questions × {args.n_trials} trials) ---\n")
    raw_runs = run_evaluation(
        questions=questions,
        n_trials=args.n_trials,
        model=args.model,
        inter_call_sleep=args.sleep,
        output_path=raw_runs_path,
        resume=not args.no_resume,
    )
    print(f"\nTotal trial records: {len(raw_runs)}")

    # 3. Compute per-question metrics
    print("\n--- Computing Metrics ---")
    per_question_rows = compute_per_question_metrics(raw_runs, questions, args.n_trials)

    # 4. Write per-question CSV
    csv_path = RESULTS_DIR / "per_question_metrics.csv"
    write_per_question_csv(per_question_rows, csv_path)

    # 5. Build and write aggregate report
    aggregate = build_aggregate_report(per_question_rows, categories)
    agg_path = RESULTS_DIR / "aggregate_report.json"
    agg_path.parent.mkdir(parents=True, exist_ok=True)
    with open(agg_path, "w", encoding="utf-8") as f:
        json.dump(aggregate, f, indent=2)
    print(f"  Saved aggregate report: {agg_path}")

    # 6. Generate summary markdown
    summary_path = REPORTS_DIR / "summary_report.md"
    generate_summary_report(aggregate, per_question_rows, summary_path)

    # 7. Print quick summary to console
    overall = aggregate["overall"]
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"  Overall accuracy : {overall.get('accuracy', 0):.1%}")
    print(f"  pass@1           : {overall.get('pass_at_1', 0):.3f}")
    print(f"  pass@3           : {overall.get('pass_at_3', 0):.3f}")
    print(f"  pass@5           : {overall.get('pass_at_5', 0):.3f}")
    print(f"  pass^1           : {overall.get('pass_hat_1', 0):.3f}")
    print(f"  pass^3           : {overall.get('pass_hat_3', 0):.3f}")
    print(f"  pass^5           : {overall.get('pass_hat_5', 0):.3f}")
    print()
    for cat, cat_metrics in aggregate["categories"].items():
        print(
            f"  {cat:<15} acc={cat_metrics.get('accuracy', 0):.1%}  "
            f"pass@1={cat_metrics.get('pass_at_1', 0):.3f}  "
            f"pass^5={cat_metrics.get('pass_hat_5', 0):.3f}"
        )
    print("=" * 60)
    print(f"\nAll outputs saved to results/ and reports/")


if __name__ == "__main__":
    main()
