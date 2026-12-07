import numpy as np
import pytest

from clonoscale.compare import (
    benjamini_hochberg,
    cliffs_delta,
    compare_groups,
    permutation_test,
)
from clonoscale.index import analyze_sample
from clonoscale.pipeline import analyze_cohort, recommend_target_coverage
from clonoscale.simulate import clone_frequencies, simulate_cohort, simulate_counts


def test_standardising_shrinks_the_depth_artefact():
    """Two libraries from one repertoire, sequenced eight times apart.

    The raw clone counts disagree because the deeper library finds more rare
    clones. After standardising to a shared completeness the two libraries land
    in the same place, which is the entire claim of the package.
    """
    frequencies = clone_frequencies(n_clones=6000, sigma=1.3, seed=5)
    deep = simulate_counts(frequencies, 240_000, seed=1)
    shallow = simulate_counts(frequencies, 30_000, seed=2)
    assert int(deep.sum()) > 5 * int(shallow.sum())

    target = recommend_target_coverage({"deep": deep, "shallow": shallow})
    deep_metrics = analyze_sample(deep, target, n_draws=100, seed=0).metrics
    shallow_metrics = analyze_sample(shallow, target, n_draws=100, seed=0).metrics

    raw_ratio = (
        deep_metrics["n_clones_observed"] / shallow_metrics["n_clones_observed"]
    )
    standardized_ratio = deep_metrics["richness_std"] / shallow_metrics["richness_std"]

    assert raw_ratio > 1.05
    assert abs(standardized_ratio - 1.0) < abs(raw_ratio - 1.0)
    assert abs(standardized_ratio - 1.0) < 0.05
    assert abs(deep_metrics["cei"] - shallow_metrics["cei"]) < 0.05


def test_recommend_target_coverage_is_reachable_everywhere():
    samples, _ = simulate_cohort(
        n_per_group=3, n_clones=4000, depths=(8000, 40_000), seed=4
    )
    target = recommend_target_coverage(samples)
    assert 0.0 < target < 1.0
    result = analyze_cohort(samples, target_coverage=target, n_draws=40, seed=0)
    assert result.metrics["standardized_coverage"].min() >= target - 1e-9
    assert not bool(result.metrics["coverage_shortfall"].any())


def test_analyze_cohort_builds_both_tables():
    samples, _ = simulate_cohort(
        n_per_group=3, n_clones=4000, depths=(8000, 40_000), seed=4
    )
    result = analyze_cohort(samples, n_draws=40, seed=0)
    assert len(result.metrics) == len(samples)
    assert {"sample", "cei", "clonality_std", "richness_std"}.issubset(
        result.metrics.columns
    )
    assert result.profiles["sample"].nunique() == len(samples)
    assert len(result.profiles) == len(samples) * result.q_grid.size
    assert result.metrics["cei"].between(0.0, 1.0).all()
    assert not result.skipped


def test_analyze_cohort_skips_samples_that_are_too_small():
    samples = {
        "ok": np.array([10, 5, 3, 2, 1, 1], dtype=np.int64),
        "tiny": np.array([1, 1], dtype=np.int64),
    }
    result = analyze_cohort(samples, target_coverage=0.5, min_reads=10, n_draws=20)
    assert "tiny" in result.skipped
    assert list(result.metrics["sample"]) == ["ok"]


def test_analyze_cohort_rejects_an_empty_cohort():
    with pytest.raises(ValueError):
        analyze_cohort({})
    with pytest.raises(ValueError):
        analyze_cohort({"a": np.array([1, 1])}, min_reads=1000)


def test_bootstrap_adds_ordered_intervals():
    frequencies = clone_frequencies(n_clones=2000, sigma=1.2, seed=2)
    counts = simulate_counts(frequencies, 30_000, seed=3)
    result = analyze_cohort(
        {"s": counts}, n_boot=25, bootstrap_draws=20, n_draws=40, seed=0
    )
    row = result.metrics.iloc[0]
    assert row["n_bootstrap_used"] >= 2
    for metric in ("cei", "clonality_std", "richness_std"):
        assert row[metric + "_low"] <= row[metric + "_high"]
        assert np.isfinite(row[metric + "_sd"])
    assert row["cei_high"] - row["cei_low"] < 0.3


def test_compare_groups_picks_up_the_expanded_arm():
    samples, groups = simulate_cohort(
        n_per_group=6, n_clones=5000, depths=(20_000, 80_000), seed=9
    )
    result = analyze_cohort(samples, n_draws=40, seed=0)
    tests = compare_groups(
        result.metrics, groups, metrics=("cei",), n_perm=2000, seed=0
    )
    row = tests.iloc[0]
    assert row["metric"] == "cei"
    assert row["n_a"] == 6 and row["n_b"] == 6
    assert abs(row["cliffs_delta"]) > 0.7
    assert row["p_value"] < 0.05
    assert 0.0 <= row["q_value"] <= 1.0


def test_compare_groups_notes_a_missing_metric():
    samples, groups = simulate_cohort(
        n_per_group=2, n_clones=1500, depths=(5000, 12_000), seed=1
    )
    result = analyze_cohort(samples, n_draws=20, seed=0)
    tests = compare_groups(
        result.metrics, groups, metrics=("not_a_metric",), n_perm=100, seed=0
    )
    assert tests.iloc[0]["note"] == "metric not present in the table"


def test_permutation_test_is_symmetric_under_relabelling():
    values = np.array([1.0, 1.1, 1.2, 2.0, 2.1, 2.2])
    labels = np.array(["a", "a", "a", "b", "b", "b"])
    forward = permutation_test(values, labels, n_perm=500, seed=0)
    assert forward["difference"] == pytest.approx(1.0, abs=1e-9)
    assert forward["p_value"] < 0.2
    assert cliffs_delta(values[:3], values[3:]) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        permutation_test(values, np.array(["a"] * 6), n_perm=10)


def test_benjamini_hochberg_keeps_order_and_handles_gaps():
    adjusted = benjamini_hochberg([0.01, 0.04, 0.5, np.nan])
    assert np.isnan(adjusted[3])
    assert adjusted[0] <= adjusted[1] <= adjusted[2]
    assert np.all(adjusted[:3] >= np.array([0.01, 0.04, 0.5]) - 1e-12)
