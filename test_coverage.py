import numpy as np
import pytest

from clonoscale.coverage import (
    as_counts,
    chao1,
    coverage_curve,
    expected_coverage,
    frequency_counts,
    sample_coverage,
    size_at_coverage,
)


def test_as_counts_drops_zeros_and_rejects_frequencies():
    assert as_counts([3, 0, 1]).tolist() == [3, 1]
    with pytest.raises(ValueError):
        as_counts([0.4, 0.6])
    with pytest.raises(ValueError):
        as_counts([0, 0])
    with pytest.raises(ValueError):
        as_counts([])


def test_frequency_counts_tallies_the_rare_end():
    assert frequency_counts([1, 1, 2, 5]) == {
        "n_reads": 9,
        "n_clones": 4,
        "f1": 2,
        "f2": 1,
    }


def test_coverage_is_one_without_singletons():
    assert sample_coverage([4, 4, 4]) == 1.0


def test_coverage_stays_inside_the_unit_interval():
    rng = np.random.default_rng(0)
    counts = rng.poisson(1.5, size=800)
    counts = counts[counts > 0]
    value = sample_coverage(counts)
    assert 0.0 <= value <= 1.0


def test_interpolated_coverage_at_one_read_matches_unbiased_simpson():
    counts = np.array([10, 7, 5, 3, 2, 1, 1, 1], dtype=np.int64)
    n = float(counts.sum())
    expected = float(np.sum(counts * (counts - 1)) / (n * (n - 1.0)))
    assert expected_coverage(counts, 1) == pytest.approx(expected, rel=1e-12)


def test_coverage_never_falls_as_the_subsample_grows():
    counts = np.array([30, 20, 10, 5, 3, 2, 1, 1, 1, 1], dtype=np.int64)
    values = coverage_curve(counts, range(1, int(counts.sum())))
    assert np.all(np.diff(values) >= -1e-12)


def test_size_at_coverage_returns_the_smallest_sufficient_depth():
    counts = np.array([40, 25, 15, 8, 5, 3, 2, 1, 1, 1], dtype=np.int64)
    target = 0.9
    depth = size_at_coverage(counts, target)
    assert 1 <= depth <= int(counts.sum())
    assert expected_coverage(counts, depth) >= target
    if depth > 1:
        assert expected_coverage(counts, depth - 1) < target


def test_size_at_coverage_falls_back_to_full_depth_when_unreachable():
    counts = np.ones(50, dtype=np.int64)
    assert size_at_coverage(counts, 0.99) == int(counts.sum())


def test_expected_coverage_rejects_impossible_depths():
    counts = np.array([5, 3, 2], dtype=np.int64)
    with pytest.raises(ValueError):
        expected_coverage(counts, 0)
    with pytest.raises(ValueError):
        expected_coverage(counts, int(counts.sum()) + 1)


def test_chao1_is_never_below_the_observed_count():
    counts = np.array([5, 3, 2, 1, 1, 1, 1], dtype=np.int64)
    estimate = chao1(counts)
    assert estimate["observed"] == 7.0
    assert estimate["richness"] >= estimate["observed"]
    assert chao1(np.array([4, 4, 4]))["f0"] == 0.0
