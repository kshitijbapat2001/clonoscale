import numpy as np
import pytest

from clonoscale.hill import (
    hill_numbers,
    normalize_q_grid,
    profile_value,
    rarefied_hill_profile,
    rarefied_richness,
    simpson_hill_unbiased,
)


def test_hill_numbers_equal_richness_for_an_even_repertoire():
    p = np.full(8, 1.0 / 8.0)
    values = hill_numbers(p, [0.0, 0.5, 1.0, 2.0, 3.0])
    assert np.allclose(values, 8.0)


def test_hill_profile_never_rises_with_q():
    p = np.array([0.5, 0.2, 0.15, 0.1, 0.05])
    values = hill_numbers(p, normalize_q_grid(None))
    assert np.all(np.diff(values) <= 1e-9)


def test_hill_matches_the_closed_forms():
    p = np.array([0.6, 0.3, 0.1])
    values = hill_numbers(p, [0.0, 1.0, 2.0])
    assert values[0] == pytest.approx(3.0)
    assert values[1] == pytest.approx(float(np.exp(-np.sum(p * np.log(p)))))
    assert values[2] == pytest.approx(1.0 / float(np.sum(p**2)))


def test_normalize_q_grid_sorts_and_validates():
    assert normalize_q_grid([2.0, 0.0, 1.0]).tolist() == [0.0, 1.0, 2.0]
    with pytest.raises(ValueError):
        normalize_q_grid([-1.0, 0.0])
    with pytest.raises(ValueError):
        normalize_q_grid([])


def test_rarefied_richness_matches_a_direct_simulation():
    counts = np.array([20, 12, 9, 6, 4, 3, 2, 2, 1, 1, 1], dtype=np.int64)
    depth = 15
    analytic = rarefied_richness(counts, depth)
    rng = np.random.default_rng(3)
    draws = rng.multivariate_hypergeometric(
        counts, depth, size=4000, method="marginals"
    )
    simulated = float(np.mean(np.count_nonzero(draws > 0, axis=1)))
    assert analytic == pytest.approx(simulated, abs=0.2)


def test_profile_at_full_depth_is_the_plain_plug_in_value():
    counts = np.array([10, 5, 3, 1, 1], dtype=np.int64)
    grid, hill = rarefied_hill_profile(
        counts, int(counts.sum()), q_grid=[0.0, 1.0, 2.0]
    )
    p = counts / counts.sum()
    assert grid.tolist() == [0.0, 1.0, 2.0]
    assert hill[0] == pytest.approx(5.0)
    assert hill[1] == pytest.approx(float(np.exp(-np.sum(p * np.log(p)))))
    assert hill[2] == pytest.approx(1.0 / float(np.sum(p**2)))


def test_rarefied_profile_uses_the_exact_value_at_q_zero():
    counts = np.array([30, 20, 10, 5, 3, 2, 1, 1, 1], dtype=np.int64)
    grid, hill = rarefied_hill_profile(
        counts, 25, q_grid=[0.0, 1.0, 2.0], n_draws=50, seed=1
    )
    assert hill[0] == pytest.approx(rarefied_richness(counts, 25))


def test_rarefied_profile_is_reproducible():
    counts = np.array([40, 25, 15, 8, 5, 3, 2, 1, 1, 1], dtype=np.int64)
    first = rarefied_hill_profile(counts, 40, n_draws=30, seed=7)[1]
    second = rarefied_hill_profile(counts, 30, n_draws=30, seed=7)[1]
    repeat = rarefied_hill_profile(counts, 40, n_draws=30, seed=7)[1]
    assert np.allclose(first, repeat)
    assert not np.allclose(first, second)
    assert np.all(first > 0.0)


def test_simpson_hill_unbiased_barely_moves_with_depth():
    rng = np.random.default_rng(7)
    p = rng.dirichlet(np.full(300, 0.3))
    deep = rng.multinomial(200_000, p)
    shallow = rng.multinomial(20_000, p)
    wide = simpson_hill_unbiased(deep[deep > 0])
    narrow = simpson_hill_unbiased(shallow[shallow > 0])
    assert abs(wide - narrow) / wide < 0.15


def test_profile_value_interpolates_and_guards_the_range():
    grid = np.array([0.0, 1.0, 2.0])
    hill = np.array([100.0, 50.0, 25.0])
    assert profile_value(grid, hill, 1.0) == pytest.approx(50.0)
    assert profile_value(grid, hill, 1.5) == pytest.approx(37.5)
    with pytest.raises(ValueError):
        profile_value(grid, hill, 4.0)
