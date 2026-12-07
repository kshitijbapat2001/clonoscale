"""Hill number diversity profiles and depth standardised rarefaction.

Hill numbers put richness, Shannon diversity and Simpson diversity on one
scale. All of them are reported in units of effective clone number, so a Hill
number of 400 means the sample behaves like a repertoire of 400 equally
abundant clones at that diversity order.
"""

from __future__ import annotations

import warnings
from typing import Optional, Sequence, Tuple

import numpy as np

from .coverage import as_counts, log_binom

__all__ = [
    "DEFAULT_Q_GRID",
    "normalize_q_grid",
    "basic_sums",
    "sums_to_hill",
    "hill_numbers",
    "rarefied_richness",
    "rarefied_hill_profile",
    "simpson_concentration_unbiased",
    "simpson_hill_unbiased",
    "profile_value",
]

#: Diversity orders profiled by default. The grid includes q equal to 0, 1 and
#: 2 exactly, which the summary metrics need.
DEFAULT_Q_GRID = np.round(np.arange(0.0, 3.0 + 1e-9, 0.25), 6)

_Q_TOL = 1e-9
_MAX_BLOCK_CELLS = 4_000_000
_MAX_HYPERGEOMETRIC_TOTAL = 1_000_000_000


def normalize_q_grid(q_grid=None) -> np.ndarray:
    """Return a sorted, validated grid of diversity orders."""
    if q_grid is None:
        return DEFAULT_Q_GRID.copy()
    grid = np.asarray(q_grid, dtype=float).ravel()
    if grid.size == 0:
        raise ValueError("q grid is empty")
    if not np.all(np.isfinite(grid)):
        raise ValueError("q grid contains non finite values")
    if np.any(grid < 0.0):
        raise ValueError("q values must not be negative")
    return np.sort(grid)


def _proportions(values) -> np.ndarray:
    p = np.asarray(values, dtype=float).ravel()
    p = p[p > 0.0]
    if p.size == 0:
        raise ValueError("no positive proportions")
    total = float(p.sum())
    if total <= 0.0:
        raise ValueError("proportions sum to zero")
    return p / total


def basic_sums(proportions, q_grid) -> np.ndarray:
    """Quantities that are averaged over subsamples before the Hill transform.

    For q equal to 0 this is richness, for q equal to 1 it is Shannon entropy
    and otherwise it is the sum of p raised to q. Averaging these and then
    transforming keeps the q equal to 0 case identical to analytic rarefaction.
    """
    p = _proportions(proportions)
    grid = np.asarray(q_grid, dtype=float)
    out = np.empty(grid.size, dtype=float)
    log_p = np.log(p)
    for position, q in enumerate(grid):
        if abs(q - 1.0) < _Q_TOL:
            out[position] = -float(np.sum(p * log_p))
        elif abs(q) < _Q_TOL:
            out[position] = float(p.size)
        else:
            out[position] = float(np.sum(np.exp(q * log_p)))
    return out


def sums_to_hill(sums, q_grid) -> np.ndarray:
    """Convert the quantities from :func:`basic_sums` to Hill numbers."""
    sums = np.asarray(sums, dtype=float)
    grid = np.asarray(q_grid, dtype=float)
    if sums.size != grid.size:
        raise ValueError("sums and q grid must have the same length")
    out = np.empty(grid.size, dtype=float)
    for position, q in enumerate(grid):
        if abs(q - 1.0) < _Q_TOL:
            out[position] = float(np.exp(sums[position]))
        elif abs(q) < _Q_TOL:
            out[position] = float(sums[position])
        else:
            out[position] = float(sums[position] ** (1.0 / (1.0 - q)))
    return out


def hill_numbers(proportions, q_grid=None) -> np.ndarray:
    """Hill numbers of a frequency vector, in the order of the sorted q grid."""
    grid = normalize_q_grid(q_grid)
    return sums_to_hill(basic_sums(proportions, grid), grid)


def rarefied_richness(counts, m) -> float:
    """Expected number of clones seen in a subsample of ``m`` reads.

    This is the classical analytic rarefaction curve, so no simulation is
    needed for the q equal to 0 end of the profile.
    """
    x = as_counts(counts)
    n = int(x.sum())
    m = int(m)
    if m < 1 or m > n:
        raise ValueError("subsample size must be between 1 and the library size")
    if m == n:
        return float(x.size)
    absent = np.zeros(x.size, dtype=float)
    usable = (n - x) >= m
    if np.any(usable):
        denominator = float(log_binom(np.array([n], dtype=float), m)[0])
        absent[usable] = np.exp(log_binom(n - x[usable], m) - denominator)
    return float(np.sum(1.0 - absent))


def simpson_concentration_unbiased(counts) -> float:
    """Unbiased estimate of the chance that two distinct reads share a clone.

    The estimator does not depend on library size, which is why the Simpson
    end of the profile needs no depth correction.
    """
    x = as_counts(counts).astype(float)
    n = float(x.sum())
    if n < 2.0:
        raise ValueError("the unbiased Simpson estimator needs at least two reads")
    return float(np.sum(x * (x - 1.0)) / (n * (n - 1.0)))


def simpson_hill_unbiased(counts) -> float:
    """Simpson diversity in effective clone units, from the unbiased estimator."""
    concentration = simpson_concentration_unbiased(counts)
    if concentration <= 0.0:
        return float("inf")
    return float(1.0 / concentration)


def _subsample_block(rng, x: np.ndarray, m: int, size: int) -> np.ndarray:
    """Draw ``size`` subsamples of ``m`` reads without replacement."""
    total = int(x.sum())
    if total < _MAX_HYPERGEOMETRIC_TOTAL:
        try:
            return rng.multivariate_hypergeometric(x, m, size=size, method="marginals")
        except (ValueError, TypeError, MemoryError, OverflowError):
            pass
    warnings.warn(
        "falling back to sampling with replacement for rarefaction, the two "
        "schemes agree closely when the subsample is much smaller than the library",
        RuntimeWarning,
        stacklevel=3,
    )
    probabilities = x.astype(float) / float(total)
    return rng.multinomial(m, probabilities, size=size)


def rarefied_hill_profile(
    counts,
    m,
    q_grid=None,
    n_draws: int = 200,
    seed: int = 0,
    exact_q0: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Hill numbers expected in a subsample of ``m`` reads.

    Returns the sorted q grid and the matching Hill numbers. These are plug in
    values for a library of ``m`` reads rather than bias corrected estimates of
    the source repertoire. That is deliberate. The goal is a number that two
    samples can be compared on, and the plug in value at a shared depth is the
    quantity that behaves the same way in both of them.
    """
    x = as_counts(counts)
    n = int(x.sum())
    m = int(m)
    grid = normalize_q_grid(q_grid)
    if m < 1 or m > n:
        raise ValueError("subsample size must be between 1 and the library size")
    if m == n:
        hill = sums_to_hill(basic_sums(x.astype(float) / float(n), grid), grid)
        return grid, hill
    if int(n_draws) < 1:
        raise ValueError("n_draws must be at least 1")
    n_draws = int(n_draws)
    rng = np.random.default_rng(seed)
    running = np.zeros(grid.size, dtype=float)
    per_block = max(1, int(_MAX_BLOCK_CELLS // max(int(x.size), 1)))
    drawn = 0
    while drawn < n_draws:
        take = int(min(per_block, n_draws - drawn))
        block = _subsample_block(rng, x, m, take)
        for row in block:
            kept = row[row > 0]
            running += basic_sums(kept.astype(float) / float(m), grid)
        drawn += take
    hill = sums_to_hill(running / float(n_draws), grid)
    if exact_q0:
        zero = np.where(np.abs(grid) < _Q_TOL)[0]
        if zero.size:
            hill[zero[0]] = rarefied_richness(x, m)
    return grid, hill


def profile_value(q_grid, hill, q) -> float:
    """Hill number at a single diversity order, interpolating if needed."""
    grid = np.asarray(q_grid, dtype=float)
    values = np.asarray(hill, dtype=float)
    if grid.size != values.size:
        raise ValueError("q grid and Hill values must have the same length")
    order = np.argsort(grid)
    grid = grid[order]
    values = values[order]
    wanted = float(q)
    exact = np.where(np.abs(grid - wanted) < 1e-8)[0]
    if exact.size:
        return float(values[exact[0]])
    if wanted < grid[0] - 1e-8 or wanted > grid[-1] + 1e-8:
        raise ValueError("q equal to %g lies outside the profiled range" % wanted)
    return float(np.interp(wanted, grid, values))
