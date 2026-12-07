"""Sample completeness estimators and coverage based rarefaction.

A repertoire sample is treated as a sample of sequencing reads (or UMIs, or
templates) drawn from an unknown clone frequency distribution. Every function
in this module operates on a vector of positive clone counts.

The estimators follow the species sampling literature. See the reference list
in the project README for the primary sources.
"""

from __future__ import annotations

from typing import Dict, Iterable, Sequence

import numpy as np
from scipy.special import gammaln

__all__ = [
    "as_counts",
    "frequency_counts",
    "log_binom",
    "sample_coverage",
    "expected_coverage",
    "coverage_curve",
    "size_at_coverage",
    "chao1",
]


def as_counts(counts) -> np.ndarray:
    """Validate a clone count vector and return it as positive int64 values.

    Zero entries are dropped. Counts must be whole numbers because every
    estimator here is derived for discrete sampling, so passing relative
    frequencies is rejected rather than silently rounded.
    """
    array = np.asarray(counts)
    if array.ndim != 1:
        array = array.ravel()
    if array.size == 0:
        raise ValueError("count vector is empty")
    try:
        values = array.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("count vector must be numeric") from exc
    if not np.all(np.isfinite(values)):
        raise ValueError("count vector contains missing or infinite values")
    rounded = np.rint(values)
    if np.any(np.abs(values - rounded) > 1e-8):
        raise ValueError(
            "counts must be whole numbers, pass read or template counts "
            "rather than relative frequencies"
        )
    out = rounded.astype(np.int64)
    if np.any(out < 0):
        raise ValueError("counts must not be negative")
    out = out[out > 0]
    if out.size == 0:
        raise ValueError("count vector has no positive entries")
    return out


def log_binom(upper, lower) -> np.ndarray:
    """Natural log of the binomial coefficient, vectorised over ``upper``.

    Entries where ``upper < lower`` return negative infinity, which maps to a
    coefficient of zero once exponentiated.
    """
    upper = np.atleast_1d(np.asarray(upper, dtype=float))
    lower = float(lower)
    out = np.full(upper.shape, -np.inf, dtype=float)
    ok = upper >= lower
    if np.any(ok):
        valid = upper[ok]
        out[ok] = (
            gammaln(valid + 1.0) - gammaln(lower + 1.0) - gammaln(valid - lower + 1.0)
        )
    return out


def frequency_counts(counts) -> Dict[str, int]:
    """Library size, observed clone count, singletons and doubletons."""
    x = as_counts(counts)
    return {
        "n_reads": int(x.sum()),
        "n_clones": int(x.size),
        "f1": int(np.count_nonzero(x == 1)),
        "f2": int(np.count_nonzero(x == 2)),
    }


def sample_coverage(counts) -> float:
    """Estimated fraction of the underlying repertoire that the sample saw.

    This is the Good and Turing coverage estimator with the Chao and Jost
    correction term. A value of 0.80 means roughly one in five reads from a new
    aliquot of the same material would belong to a clone this library missed.
    """
    x = as_counts(counts)
    n = int(x.sum())
    if n < 2:
        raise ValueError("sample coverage needs at least two reads")
    f1 = int(np.count_nonzero(x == 1))
    f2 = int(np.count_nonzero(x == 2))
    if f1 == 0:
        return 1.0
    if f2 > 0:
        adjust = ((n - 1) * f1) / ((n - 1) * f1 + 2 * f2)
    else:
        numerator = (n - 1) * (f1 - 1)
        adjust = numerator / (numerator + 2)
    return float(np.clip(1.0 - (f1 / n) * adjust, 0.0, 1.0))


def _interpolated_coverage(x: np.ndarray, n: int, m: int) -> float:
    """Expected coverage of a subsample of ``m`` reads, for ``m`` below ``n``."""
    missing = np.zeros(x.size, dtype=float)
    usable = (n - x) >= m
    if np.any(usable):
        denominator = float(log_binom(np.array([n - 1], dtype=float), m)[0])
        missing[usable] = np.exp(log_binom(n - x[usable], m) - denominator)
    deficit = float(np.sum((x / n) * missing))
    return float(np.clip(1.0 - deficit, 0.0, 1.0))


def expected_coverage(counts, m) -> float:
    """Expected coverage of a subsample of ``m`` reads drawn without replacement.

    At ``m`` equal to the library size the Good and Turing estimator is used,
    because a subsample of every read trivially covers the sample itself but
    not the repertoire behind it.
    """
    x = as_counts(counts)
    n = int(x.sum())
    m = int(m)
    if m < 1 or m > n:
        raise ValueError("subsample size must be between 1 and the library size")
    if m == n:
        return sample_coverage(x)
    return _interpolated_coverage(x, n, m)


def coverage_curve(counts, sizes: Iterable[int]) -> np.ndarray:
    """Expected coverage at each requested subsample size."""
    return np.array([expected_coverage(counts, int(m)) for m in sizes], dtype=float)


def size_at_coverage(counts, target: float) -> int:
    """Smallest subsample size whose expected coverage reaches ``target``.

    Returns the full library size when the sample cannot reach ``target``, so
    callers should check the coverage actually achieved.
    """
    x = as_counts(counts)
    n = int(x.sum())
    if n < 2:
        raise ValueError("coverage standardisation needs at least two reads")
    if not 0.0 < float(target) < 1.0:
        raise ValueError("target coverage must lie strictly between 0 and 1")
    target = float(target)
    if sample_coverage(x) < target:
        return n
    if n == 2 or _interpolated_coverage(x, n, n - 1) < target:
        return n
    low, high = 1, n - 1
    while low < high:
        middle = (low + high) // 2
        if _interpolated_coverage(x, n, middle) >= target:
            high = middle
        else:
            low = middle + 1
    return int(low)


def chao1(counts, bias_corrected: bool = True) -> Dict[str, float]:
    """Chao1 lower bound on the number of clones in the source repertoire."""
    x = as_counts(counts)
    n = int(x.sum())
    observed = int(x.size)
    f1 = int(np.count_nonzero(x == 1))
    f2 = int(np.count_nonzero(x == 2))
    if f1 == 0:
        unseen = 0.0
    elif bias_corrected or f2 == 0:
        unseen = ((n - 1) / n) * (f1 * (f1 - 1)) / (2.0 * (f2 + 1))
    else:
        unseen = ((n - 1) / n) * (float(f1) * float(f1)) / (2.0 * f2)
    return {
        "observed": float(observed),
        "f0": float(unseen),
        "richness": float(observed + unseen),
    }
