"""Bootstrap intervals for depth standardised repertoire metrics."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from .coverage import as_counts, chao1, sample_coverage
from .index import DEFAULT_Q_MAX, analyze_sample

__all__ = [
    "BOOTSTRAP_METRICS",
    "augmented_probabilities",
    "bootstrap_sample_metrics",
]

#: Metrics that get an interval by default.
BOOTSTRAP_METRICS = (
    "richness_std",
    "hill_q1_std",
    "hill_q2_std",
    "evenness_q1_std",
    "evenness_q2_std",
    "clonality_std",
    "cei",
)


def augmented_probabilities(
    counts, bias_corrected: bool = True, max_unseen: int = 200_000
) -> np.ndarray:
    """Clone probabilities for resampling, padded with estimated unseen clones.

    Observed clones are scaled by the estimated coverage and the remaining
    probability mass is spread evenly over the estimated number of clones the
    library missed. Without that padding, richness intervals collapse onto the
    observed clone list and come out far too narrow.

    The padding spreads the missing mass evenly rather than tilting it towards
    the rarest clones, which keeps the construction simple at the cost of a
    slightly conservative interval at q equal to 0.
    """
    x = as_counts(counts)
    n = float(x.sum())
    observed = x.astype(float) / n
    coverage = sample_coverage(x)
    unseen = int(min(round(chao1(x, bias_corrected)["f0"]), int(max_unseen)))
    if unseen < 1 or coverage >= 1.0:
        return observed
    padded = np.concatenate(
        [coverage * observed, np.full(unseen, (1.0 - coverage) / float(unseen))]
    )
    return padded / padded.sum()


def _safe_multinomial(rng, n: int, probabilities) -> np.ndarray:
    p = np.clip(np.asarray(probabilities, dtype=float), 0.0, None)
    total = float(p.sum())
    if total <= 0.0:
        raise ValueError("resampling probabilities sum to zero")
    p = p / total
    try:
        return rng.multinomial(int(n), p)
    except ValueError:
        drift = float(p.sum() - 1.0)
        p[int(np.argmax(p))] -= drift
        p = np.clip(p, 0.0, None)
        return rng.multinomial(int(n), p / float(p.sum()))


def bootstrap_sample_metrics(
    counts,
    target_coverage: float,
    q_grid=None,
    n_boot: int = 200,
    mode: str = "augmented",
    n_draws: int = 50,
    q_max: float = DEFAULT_Q_MAX,
    seed: int = 0,
    level: float = 0.95,
    metrics: Sequence[str] = BOOTSTRAP_METRICS,
) -> Dict[str, float]:
    """Percentile bootstrap intervals for the standardised metrics.

    Each replicate is a fresh library of the same size, drawn from the
    augmented clone probabilities, and is then put through the same
    standardisation as the real sample.
    """
    x = as_counts(counts)
    n = int(x.sum())
    if int(n_boot) < 2:
        raise ValueError("n_boot must be at least 2")
    if not 0.0 < float(level) < 1.0:
        raise ValueError("level must lie strictly between 0 and 1")
    if mode == "augmented":
        probabilities = augmented_probabilities(x)
    elif mode == "empirical":
        probabilities = x.astype(float) / float(n)
    else:
        raise ValueError("mode must be 'augmented' or 'empirical'")
    keys = tuple(metrics)
    if not keys:
        raise ValueError("no metrics requested")
    rng = np.random.default_rng(seed)
    collected: Dict[str, list] = {key: [] for key in keys}
    for _ in range(int(n_boot)):
        replicate = _safe_multinomial(rng, n, probabilities)
        replicate = replicate[replicate > 0]
        if replicate.size < 2 or int(replicate.sum()) < 2:
            continue
        try:
            result = analyze_sample(
                replicate,
                target_coverage,
                q_grid=q_grid,
                n_draws=int(n_draws),
                q_max=q_max,
                seed=int(rng.integers(0, 2**31 - 1)),
            )
        except ValueError:
            continue
        for key in keys:
            collected[key].append(float(result.metrics[key]))
    low_percentile = 100.0 * (1.0 - float(level)) / 2.0
    high_percentile = 100.0 - low_percentile
    out: Dict[str, float] = {}
    used = 0
    for key in keys:
        values = collected[key]
        used = max(used, len(values))
        if len(values) < 2:
            out[key + "_low"] = float("nan")
            out[key + "_high"] = float("nan")
            out[key + "_sd"] = float("nan")
            continue
        array = np.asarray(values, dtype=float)
        out[key + "_low"] = float(np.percentile(array, low_percentile))
        out[key + "_high"] = float(np.percentile(array, high_percentile))
        out[key + "_sd"] = float(np.std(array, ddof=1))
    out["n_bootstrap_used"] = int(used)
    return out
