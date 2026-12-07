import numpy as np
import pytest

from clonoscale.hill import hill_numbers, normalize_q_grid
from clonoscale.index import (
    analyze_sample,
    clonal_expansion_index,
    normalized_shannon_clonality,
)

GRID = normalize_q_grid(None)


def _dominated(share, others=49):
    return np.concatenate([[share], np.full(others, (1.0 - share) / others)])


def test_expansion_index_is_zero_for_an_even_repertoire():
    p = np.full(50, 1.0 / 50.0)
    value = clonal_expansion_index(GRID, hill_numbers(p, GRID))
    assert value == pytest.approx(0.0, abs=1e-9)


def test_expansion_index_grows_with_dominance():
    values = [
        clonal_expansion_index(GRID, hill_numbers(_dominated(share), GRID))
        for share in (0.02, 0.2, 0.5, 0.9)
    ]
    assert all(later > earlier for earlier, later in zip(values, values[1:]))
    assert values[0] == pytest.approx(0.0, abs=1e-9)
    assert values[-1] < 1.0


def test_expansion_index_needs_zero_and_q_max_on_the_grid():
    with pytest.raises(ValueError):
        clonal_expansion_index([0.5, 1.0, 2.0], [10.0, 5.0, 3.0])
    with pytest.raises(ValueError):
        clonal_expansion_index([0.0, 1.0], [10.0, 5.0], q_max=2.0)
    with pytest.raises(ValueError):
        clonal_expansion_index([0.0, 1.0, 3.0], [10.0, 5.0, 2.0], q_max=2.0)


def test_expansion_index_is_zero_for_a_single_clone():
    assert clonal_expansion_index([0.0, 1.0, 2.0], [1.0, 1.0, 1.0]) == 0.0


def test_clonality_spans_the_unit_interval():
    assert normalized_shannon_clonality(50.0, 50.0) == pytest.approx(0.0)
    assert normalized_shannon_clonality(1.0, 50.0) == pytest.approx(1.0)
    assert normalized_shannon_clonality(5.0, 1.0) == 0.0


def test_analyze_sample_reports_a_complete_record():
    rng = np.random.default_rng(11)
    p = rng.dirichlet(np.full(500, 0.4))
    counts = rng.multinomial(50_000, p)
    result = analyze_sample(counts[counts > 0], 0.95, name="s1", n_draws=50)
    for key in (
        "sample",
        "n_reads",
        "coverage_observed",
        "standardized_depth",
        "standardized_coverage",
        "richness_std",
        "hill_q1_std",
        "hill_q2_std",
        "clonality_std",
        "cei",
        "hill_q2_unbiased",
        "top_clone_fraction",
    ):
        assert key in result.metrics
    assert result.metrics["sample"] == "s1"
    assert 0.0 <= result.metrics["cei"] <= 1.0
    assert 0.0 <= result.metrics["clonality_std"] <= 1.0
    assert result.metrics["standardized_coverage"] >= 0.95 - 1e-9
    assert result.metrics["standardized_depth"] <= result.metrics["n_reads"]
    assert result.q_grid[0] == 0.0
    assert result.hill.size == result.q_grid.size


def test_analyze_sample_separates_an_expanded_repertoire():
    rng = np.random.default_rng(2)
    even = rng.multinomial(40_000, np.full(2000, 1.0 / 2000.0))
    skewed_p = _dominated(0.6, others=1999)
    skewed = rng.multinomial(40_000, skewed_p / skewed_p.sum())
    target = 0.9
    even_metrics = analyze_sample(even[even > 0], target, n_draws=50).metrics
    skewed_metrics = analyze_sample(skewed[skewed > 0], target, n_draws=50).metrics
    assert skewed_metrics["cei"] > even_metrics["cei"] + 0.2
    assert skewed_metrics["clonality_std"] > even_metrics["clonality_std"]


def test_analyze_sample_rejects_a_grid_that_stops_too_early():
    counts = np.array([10, 8, 5, 3, 2, 1, 1], dtype=np.int64)
    with pytest.raises(ValueError):
        analyze_sample(counts, 0.5, q_grid=[0.0, 0.5, 1.0], n_draws=5)
