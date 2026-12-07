"""Synthetic repertoires for tests, demos and sanity checks.

The generator is deliberately plain. A lognormal clone frequency distribution
gives the long tail that real repertoires show, and a block of expanded clones
on top of it gives the dominance pattern seen after antigen exposure or in
tumour infiltrate.
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

__all__ = ["clone_frequencies", "simulate_counts", "simulate_cohort"]


def clone_frequencies(
    n_clones: int = 20_000,
    sigma: float = 1.3,
    expanded: int = 0,
    expanded_share: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """Underlying clone frequencies of one synthetic repertoire.

    Parameters
    ----------
    n_clones
        Number of clones in the source repertoire, before sampling.
    sigma
        Spread of the lognormal that generates the baseline frequencies.
    expanded
        Number of clones that carry an expanded share of the repertoire.
    expanded_share
        Total frequency those expanded clones hold together.
    """
    n_clones = int(n_clones)
    expanded = int(expanded)
    expanded_share = float(expanded_share)
    if n_clones < 2:
        raise ValueError("a repertoire needs at least two clones")
    if not 0.0 <= expanded_share < 1.0:
        raise ValueError("expanded_share must lie in the interval from 0 to 1")
    if expanded < 0:
        raise ValueError("expanded must not be negative")
    if expanded >= n_clones:
        raise ValueError("expanded must be smaller than n_clones")
    rng = np.random.default_rng(seed)
    base = rng.lognormal(mean=0.0, sigma=float(sigma), size=n_clones)
    base = np.sort(base)[::-1]
    base = base / base.sum()
    if expanded > 0 and expanded_share > 0.0:
        top = np.full(expanded, expanded_share / expanded)
        rest = base[expanded:]
        rest = rest / rest.sum() * (1.0 - expanded_share)
        base = np.concatenate([top, rest])
    return base / base.sum()


def simulate_counts(frequencies, n_reads: int, seed: int = 0) -> np.ndarray:
    """Sequence a repertoire to ``n_reads`` reads and return positive counts."""
    rng = np.random.default_rng(seed)
    p = np.asarray(frequencies, dtype=float)
    p = np.clip(p, 0.0, None)
    total = float(p.sum())
    if total <= 0.0:
        raise ValueError("frequencies sum to zero")
    p = p / total
    draw = rng.multinomial(int(n_reads), p)
    return draw[draw > 0].astype(np.int64)


def simulate_cohort(
    n_per_group: int = 6,
    n_clones: int = 20_000,
    sigma: float = 1.3,
    depths: Sequence[int] = (30_000, 300_000),
    expanded: int = 12,
    expanded_share: float = 0.45,
    seed: int = 0,
) -> Tuple[Dict[str, np.ndarray], Dict[str, str]]:
    """Two arms that differ in clonal expansion, with uneven sequencing depth.

    The depth imbalance is the point. A naive comparison of clonality across
    these samples is confounded by library size, and standardising by
    completeness is what removes that confounding.
    """
    n_per_group = int(n_per_group)
    if n_per_group < 2:
        raise ValueError("each arm needs at least two samples")
    low, high = int(min(depths)), int(max(depths))
    if low < 100:
        raise ValueError("the shallowest depth must be at least 100 reads")
    rng = np.random.default_rng(seed)
    samples: Dict[str, np.ndarray] = {}
    groups: Dict[str, str] = {}
    arms = (
        ("diverse", 0, 0.0),
        ("expanded", int(expanded), float(expanded_share)),
    )
    for arm, arm_expanded, arm_share in arms:
        for position in range(n_per_group):
            name = "%s_%02d" % (arm, position + 1)
            frequencies = clone_frequencies(
                n_clones=n_clones,
                sigma=sigma,
                expanded=arm_expanded,
                expanded_share=arm_share,
                seed=int(rng.integers(0, 2**31 - 1)),
            )
            depth = int(rng.integers(low, high + 1))
            samples[name] = simulate_counts(
                frequencies, depth, seed=int(rng.integers(0, 2**31 - 1))
            )
            groups[name] = arm
    return samples, groups
