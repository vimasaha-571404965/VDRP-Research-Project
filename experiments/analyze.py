"""Statistical analysis script for VDRP experiments (VDRP_TESTING_PLAN.md Part D).

Computes real statistics only from measured CSV files — never invents values.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k / n."""
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def exact_mcnemar(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def cohens_kappa(labels_a: list[Any], labels_b: list[Any]) -> float:
    """Compute Cohen's kappa agreement score between two annotators."""
    if len(labels_a) != len(labels_b) or not labels_a:
        raise ValueError("Label lists must be non-empty and the same length.")
    n = len(labels_a)
    observed = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    categories = set(labels_a) | set(labels_b)
    expected = sum(
        (sum(1 for a in labels_a if a == cat) / n)
        * (sum(1 for b in labels_b if b == cat) / n)
        for cat in categories
    )
    if abs(1.0 - expected) < 1e-12:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


def summarize_results_csv(csv_path: Path | str) -> list[dict[str, Any]]:
    """Summarize execution rate, within-2pp rate, and token totals per system."""
    by_system: dict[str, list[dict[str, str]]] = defaultdict(list)
    with Path(csv_path).open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            by_system[row.get("system", "unknown")].append(row)

    summary: list[dict[str, Any]] = []
    for system, rows in sorted(by_system.items()):
        n = len(rows)
        executed = sum(1 for r in rows if str(r.get("executed", "")).lower() == "true")
        within_2 = sum(
            1
            for r in rows
            if r.get("difference", "") != "" and abs(float(r["difference"])) <= 2.0
        )
        toks = [int(r.get("tokens_in") or 0) + int(r.get("tokens_out") or 0) for r in rows]
        lo, hi = wilson_ci(within_2, n)
        summary.append({
            "system": system,
            "n": n,
            "executed": f"{executed}/{n}",
            "within_2pp": f"{within_2}/{n}",
            "wilson_95": f"[{lo:.3f}, {hi:.3f}]",
            "mean_tokens": round(sum(toks) / n, 1) if n else 0.0,
        })
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze VDRP experiment result CSVs.")
    parser.add_argument("--results", required=True, help="Path to results CSV file.")
    args = parser.parse_args()

    rows = summarize_results_csv(args.results)
    if not rows:
        print("No rows found in results CSV.")
        return 0
    print("| System | N | Executed | Within 2 pp | 95% Wilson CI | Mean tokens |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print(
            f"| {r['system']} | {r['n']} | {r['executed']} | "
            f"{r['within_2pp']} | {r['wilson_95']} | {r['mean_tokens']} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
