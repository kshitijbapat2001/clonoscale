"""Group level comparison of per sample repertoire metrics.

Repertoire metrics are skewed and cohorts are small, so the tests here are
permutation based and come with a rank effect size rather than a t statistic.
"""

from __future__ import annotations

from collections.abc import Mapping as AbstractMapping
from typing import Any, Dict, Sequence

import numpy as np
import pandas as pd

__all__ = [
    "DEFAULT_COMPARISON_METRICS",
    "benjamini_hochberg",
    "cliffs_delta",
    "hedges_g",
    "permutation_test",
    "compare_groups",
]

#: Metrics tested by default.
DEFAULT_COMPARISON_METRICS = (
    "cei",
    "clonality_std",
    "evenness_q1_std",
    "hill_q1_std",
    "hill_q2_std",
    "richness_std",
)


def benjamini_hochberg(p_values) -> np.ndarray:
    """Benjamini and Hochberg adjusted p values, ignoring missing entries."""
    p = np.asarray(p_values, dtype=float)
    out = np.full(p.shape, np.nan, dtype=float)
    finite = np.isfinite(p)
    values = p[finite]
    if values.size == 0:
        return out
    order = np.argsort(values)
    ranked = values[order]
    total = ranked.size
    adjusted = ranked * total / np.arange(1, total + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)
    restored = np.empty(total, dtype=float)
    restored[order] = adjusted
    out[finite] = restored
    return out


def cliffs_delta(first, second) -> float:
    """Rank effect size in minus one to one, positive when ``second`` is larger."""
    a = np.asarray(first, dtype=float)
    b = np.asarray(second, dtype=float)
    if a.size == 0 or b.size == 0:
        return float("nan")
    return float(np.mean(np.sign(b[:, None] - a[None, :])))


def hedges_g(first, second) -> float:
    """Standardised mean difference with the small sample correction."""
    a = np.asarray(first, dtype=float)
    b = np.asarray(second, dtype=float)
    n_a, n_b = int(a.size), int(b.size)
    if n_a < 2 or n_b < 2:
        return float("nan")
    pooled = (
        (n_a - 1) * float(np.var(a, ddof=1)) + (n_b - 1) * float(np.var(b, ddof=1))
    ) / float(n_a + n_b - 2)
    if pooled <= 0.0:
        return float("nan")
    raw = (float(np.mean(b)) - float(np.mean(a))) / float(np.sqrt(pooled))
    correction = 1.0 - 3.0 / (4.0 * (n_a + n_b) - 9.0)
    return float(raw * correction)


def permutation_test(
    values,
    labels,
    n_perm: int = 10_000,
    seed: int = 0,
    alternative: str = "two-sided",
) -> Dict[str, Any]:
    """Label permutation test on the difference in group means."""
    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError("alternative must be 'two-sided', 'greater' or 'less'")
    values = np.asarray(values, dtype=float)
    labels = np.asarray(labels)
    if values.size != labels.size:
        raise ValueError("values and labels must have the same length")
    keep = np.isfinite(values)
    values = values[keep]
    labels = labels[keep]
    groups = np.unique(labels)
    if groups.size != 2:
        raise ValueError("permutation_test compares exactly two groups")
    first = values[labels == groups[0]]
    second = values[labels == groups[1]]
    if first.size < 2 or second.size < 2:
        raise ValueError("each group needs at least two samples")
    observed = float(np.mean(second) - np.mean(first))
    rng = np.random.default_rng(seed)
    cut = int(second.size)
    hits = 0
    rounds = int(n_perm)
    for _ in range(rounds):
        shuffled = rng.permutation(values)
        statistic = float(np.mean(shuffled[:cut]) - np.mean(shuffled[cut:]))
        if alternative == "two-sided":
            if abs(statistic) >= abs(observed) - 1e-12:
                hits += 1
        elif alternative == "greater":
            if statistic >= observed - 1e-12:
                hits += 1
        else:
            if statistic <= observed + 1e-12:
                hits += 1
    return {
        "group_a": str(groups[0]),
        "group_b": str(groups[1]),
        "n_a": int(first.size),
        "n_b": int(second.size),
        "mean_a": float(np.mean(first)),
        "mean_b": float(np.mean(second)),
        "difference": observed,
        "cliffs_delta": cliffs_delta(first, second),
        "hedges_g": hedges_g(first, second),
        "p_value": float((hits + 1.0) / (rounds + 1.0)),
        "n_permutations": rounds,
    }


def compare_groups(
    metrics_table: pd.DataFrame,
    groups,
    metrics: Sequence[str] = DEFAULT_COMPARISON_METRICS,
    n_perm: int = 10_000,
    seed: int = 0,
    alternative: str = "two-sided",
) -> pd.DataFrame:
    """Test every requested metric between two groups and adjust the p values.

    ``groups`` is a mapping from sample name to group label, or any table with
    a ``sample`` and a ``group`` column.
    """
    table = metrics_table.copy()
    if "sample" not in table.columns:
        raise ValueError("the metrics table needs a 'sample' column")
    if isinstance(groups, AbstractMapping):
        table["group"] = table["sample"].astype(str).map(
            {str(k): str(v) for k, v in groups.items()}
        )
    else:
        mapping = pd.DataFrame(groups)
        if not {"sample", "group"}.issubset(mapping.columns):
            raise ValueError("the group table needs 'sample' and 'group' columns")
        mapping = mapping[["sample", "group"]].copy()
        mapping["sample"] = mapping["sample"].astype(str)
        table["sample"] = table["sample"].astype(str)
        table = table.merge(mapping, on="sample", how="left")
    table = table[table["group"].notna()]
    rows = []
    for metric in metrics:
        if metric not in table.columns:
            rows.append({"metric": metric, "note": "metric not present in the table"})
            continue
        try:
            record = permutation_test(
                table[metric].to_numpy(dtype=float),
                table["group"].to_numpy(),
                n_perm=n_perm,
                seed=seed,
                alternative=alternative,
            )
        except ValueError as exc:
            rows.append({"metric": metric, "note": str(exc)})
            continue
        record["metric"] = metric
        rows.append(record)
    out = pd.DataFrame(rows)
    if "p_value" in out.columns:
        out["q_value"] = benjamini_hochberg(out["p_value"].to_numpy(dtype=float))
    preferred = [
        "metric",
        "group_a",
        "group_b",
        "n_a",
        "n_b",
        "mean_a",
        "mean_b",
        "difference",
        "cliffs_delta",
        "hedges_g",
        "p_value",
        "q_value",
        "n_permutations",
        "note",
    ]
    present = [column for column in preferred if column in out.columns]
    remainder = [column for column in out.columns if column not in present]
    return out[present + remainder]
