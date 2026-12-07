"""Cohort level analysis: pick one completeness and profile every sample there."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping as AbstractMapping
from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional

import numpy as np
import pandas as pd

from .bootstrap import bootstrap_sample_metrics
from .coverage import as_counts, sample_coverage
from .hill import normalize_q_grid
from .index import DEFAULT_Q_MAX, analyze_sample

__all__ = ["CohortResult", "recommend_target_coverage", "analyze_cohort"]

_MAX_TARGET = 0.9999
_MIN_TARGET = 0.0001


def _floor_to(value: float, digits: int = 4) -> float:
    scale = 10.0 ** int(digits)
    return math.floor(float(value) * scale) / scale


def recommend_target_coverage(samples: Mapping[str, object], min_reads: int = 200, digits: int = 4) -> float:
    """Highest completeness that every usable sample in the cohort can reach.

    Standardising to this value keeps every sample in the comparison and
    discards as little sequencing depth as the shallowest library allows.
    """
    values = []
    for counts in samples.values():
        try:
            x = as_counts(counts)
        except ValueError:
            continue
        if int(x.sum()) < int(min_reads):
            continue
        values.append(sample_coverage(x))
    if not values:
        raise ValueError("no sample reaches the minimum read count")
    target = _floor_to(min(values), digits)
    return float(min(max(target, _MIN_TARGET), _MAX_TARGET))


@dataclass
class CohortResult:
    """Tables produced by :func:`analyze_cohort`."""

    metrics: pd.DataFrame
    profiles: pd.DataFrame
    target_coverage: float
    q_grid: np.ndarray
    skipped: Dict[str, str] = field(default_factory=dict)

    def __repr__(self) -> str:  # pragma: no cover
        return "CohortResult(samples=%d, target_coverage=%.4f, skipped=%d)" % (
            len(self.metrics),
            self.target_coverage,
            len(self.skipped),
        )


def analyze_cohort(
    samples: Mapping[str, object],
    target_coverage: Optional[float] = None,
    q_grid=None,
    n_draws: int = 200,
    n_boot: int = 0,
    bootstrap_mode: str = "augmented",
    bootstrap_draws: int = 50,
    q_max: float = DEFAULT_Q_MAX,
    min_reads: int = 200,
    seed: int = 0,
    level: float = 0.95,
) -> CohortResult:
    """Profile every sample at one shared completeness.

    Parameters
    ----------
    samples
        Mapping from sample name to a vector of positive clone counts.
    target_coverage
        Completeness to standardise to. Chosen from the cohort when omitted.
    n_draws
        Subsamples averaged per sample. Raise it for smoother profiles.
    n_boot
        Bootstrap replicates per sample. Zero skips the intervals.
    min_reads
        Samples below this library size are reported as skipped.
    """
    if not isinstance(samples, AbstractMapping):
        raise TypeError("samples must be a mapping from sample name to counts")
    if len(samples) == 0:
        raise ValueError("no samples supplied")
    grid = normalize_q_grid(q_grid)
    usable: Dict[str, np.ndarray] = {}
    skipped: Dict[str, str] = {}
    for name, counts in samples.items():
        try:
            x = as_counts(counts)
        except ValueError as exc:
            skipped[str(name)] = str(exc)
            continue
        if int(x.sum()) < int(min_reads):
            skipped[str(name)] = "below min_reads with %d reads" % int(x.sum())
            continue
        usable[str(name)] = x
    if not usable:
        raise ValueError(
            "every sample was skipped, lower min_reads or check the input table"
        )
    if target_coverage is None:
        target_coverage = recommend_target_coverage(usable, min_reads=min_reads)
    target_coverage = float(target_coverage)
    if not 0.0 < target_coverage < 1.0:
        raise ValueError("target_coverage must lie strictly between 0 and 1")
    rows = []
    profile_rows = []
    for offset, name in enumerate(sorted(usable)):
        result = analyze_sample(
            usable[name],
            target_coverage,
            name=name,
            q_grid=grid,
            n_draws=n_draws,
            q_max=q_max,
            seed=int(seed) + offset,
        )
        record = dict(result.metrics)
        if int(n_boot) >= 2:
            record.update(
                bootstrap_sample_metrics(
                    usable[name],
                    target_coverage,
                    q_grid=grid,
                    n_boot=int(n_boot),
                    mode=bootstrap_mode,
                    n_draws=int(bootstrap_draws),
                    q_max=q_max,
                    seed=int(seed) + 1000 + offset,
                    level=level,
                )
            )
        rows.append(record)
        richness = float(result.hill[0])
        for q_value, hill_value in zip(result.q_grid, result.hill):
            profile_rows.append(
                {
                    "sample": name,
                    "q": float(q_value),
                    "hill": float(hill_value),
                    "evenness": float(hill_value / richness)
                    if richness > 0.0
                    else float("nan"),
                }
            )
    metrics = pd.DataFrame(rows)
    profiles = pd.DataFrame(profile_rows)
    if "coverage_shortfall" in metrics.columns:
        shortfall = int(metrics["coverage_shortfall"].sum())
        if shortfall:
            warnings.warn(
                "%d sample(s) could not reach the target completeness and were "
                "profiled at their own full depth" % shortfall,
                RuntimeWarning,
                stacklevel=2,
            )
    return CohortResult(
        metrics=metrics,
        profiles=profiles,
        target_coverage=target_coverage,
        q_grid=grid,
        skipped=skipped,
    )
