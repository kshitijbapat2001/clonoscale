"""Depth standardised clonal architecture metrics for a single sample."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from .coverage import (
    as_counts,
    chao1,
    expected_coverage,
    frequency_counts,
    sample_coverage,
    size_at_coverage,
)
from .hill import (
    normalize_q_grid,
    profile_value,
    rarefied_hill_profile,
    simpson_hill_unbiased,
)

__all__ = [
    "DEFAULT_Q_MAX",
    "clonal_expansion_index",
    "normalized_shannon_clonality",
    "SampleResult",
    "analyze_sample",
]

#: Upper diversity order used by the clonal expansion index.
DEFAULT_Q_MAX = 2.0

_trapezoid = getattr(np, "trapezoid", None)
if _trapezoid is None:  # numpy below 2.0
    _trapezoid = np.trapz


def clonal_expansion_index(q_grid, hill, q_max: float = DEFAULT_Q_MAX) -> float:
    """Normalised area above the Hill evenness profile from q equal to 0 to q_max.

    The evenness profile is the Hill number at each order divided by the
    richness at the same standardised depth. It starts at 1 by construction and
    falls as abundance concentrates into fewer clones. The index is one minus
    the average height of that curve, so it reads as the share of the profile
    that clonal expansion has eaten away.

    The value is 0 for a perfectly even repertoire and approaches 1 when a
    single clone carries the whole library.
    """
    grid = np.asarray(q_grid, dtype=float)
    values = np.asarray(hill, dtype=float)
    if grid.size != values.size:
        raise ValueError("q grid and Hill values must have the same length")
    if grid.size < 2:
        raise ValueError("the clonal expansion index needs at least two q values")
    order = np.argsort(grid)
    grid = grid[order]
    values = values[order]
    q_max = float(q_max)
    if q_max <= 0.0:
        raise ValueError("q_max must be positive")
    if abs(grid[0]) > 1e-8:
        raise ValueError("the q grid must include q equal to 0")
    if grid[-1] < q_max - 1e-8:
        raise ValueError("the q grid must reach q_max")
    richness = float(values[0])
    if richness <= 1.0:
        return 0.0
    keep = grid <= q_max + 1e-8
    sub_grid = grid[keep]
    sub_values = values[keep]
    if sub_grid[-1] < q_max - 1e-8:
        raise ValueError(
            "the q grid must contain a point at q equal to %g, the default grid does"
            % q_max
        )
    ratio = np.clip(sub_values / richness, 0.0, 1.0)
    area = float(_trapezoid(ratio, sub_grid))
    return float(np.clip(1.0 - area / q_max, 0.0, 1.0))


def normalized_shannon_clonality(hill_q1: float, richness: float) -> float:
    """One minus Shannon entropy divided by its maximum at the same richness.

    This is the clonality value most repertoire papers report. It is included
    so that existing results stay comparable, and it is computed here at the
    standardised depth rather than at the raw library size.
    """
    richness = float(richness)
    hill_q1 = float(hill_q1)
    if richness <= 1.0 or hill_q1 <= 0.0:
        return 0.0
    value = 1.0 - float(np.log(hill_q1)) / float(np.log(richness))
    return float(np.clip(value, 0.0, 1.0))


@dataclass
class SampleResult:
    """Profile and summary metrics for one sample."""

    name: str
    q_grid: np.ndarray
    hill: np.ndarray
    metrics: Dict[str, Any]


def analyze_sample(
    counts,
    target_coverage: float,
    name: str = "sample",
    q_grid=None,
    n_draws: int = 200,
    q_max: float = DEFAULT_Q_MAX,
    seed: int = 0,
) -> SampleResult:
    """Profile one sample at a fixed estimated completeness.

    Parameters
    ----------
    counts
        Positive clone counts for the sample.
    target_coverage
        Completeness every sample in the comparison is standardised to.
    n_draws
        Number of subsamples averaged for the orders other than q equal to 0.
    """
    x = as_counts(counts)
    n = int(x.sum())
    grid = normalize_q_grid(q_grid)
    for required in (0.0, 1.0, 2.0, float(q_max)):
        if required > grid[-1] + 1e-8:
            raise ValueError("the q grid must reach q equal to %g" % required)
    tallies = frequency_counts(x)
    observed_coverage = sample_coverage(x)
    depth = size_at_coverage(x, target_coverage)
    reached = expected_coverage(x, depth)
    grid, hill = rarefied_hill_profile(
        x, depth, q_grid=grid, n_draws=n_draws, seed=seed
    )
    richness = profile_value(grid, hill, 0.0)
    hill_q1 = profile_value(grid, hill, 1.0)
    hill_q2 = profile_value(grid, hill, 2.0)
    estimated = chao1(x)
    metrics: Dict[str, Any] = {
        "sample": str(name),
        "n_reads": n,
        "n_clones_observed": tallies["n_clones"],
        "singletons": tallies["f1"],
        "doubletons": tallies["f2"],
        "coverage_observed": observed_coverage,
        "chao1_richness": estimated["richness"],
        "standardized_depth": int(depth),
        "standardized_coverage": reached,
        "coverage_shortfall": bool(reached < float(target_coverage) - 1e-9),
        "richness_std": richness,
        "hill_q1_std": hill_q1,
        "hill_q2_std": hill_q2,
        "evenness_q1_std": (hill_q1 / richness) if richness > 0.0 else float("nan"),
        "evenness_q2_std": (hill_q2 / richness) if richness > 0.0 else float("nan"),
        "clonality_std": normalized_shannon_clonality(hill_q1, richness),
        "cei": clonal_expansion_index(grid, hill, q_max=q_max),
        "hill_q2_unbiased": simpson_hill_unbiased(x),
        "top_clone_fraction": float(x.max()) / float(n),
    }
    return SampleResult(name=str(name), q_grid=grid, hill=hill, metrics=metrics)
