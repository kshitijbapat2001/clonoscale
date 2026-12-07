"""Write a small example cohort to disk, then analyse it.

Run it from the repository root.

    python examples/make_example_data.py

It writes four files into examples/output and prints the group comparison. The
simulated cohort has a deliberate depth imbalance, with libraries ranging over
roughly an order of magnitude, because that is the situation the package is
built for.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

import clonoscale

OUTPUT = Path(__file__).resolve().parent / "output"
N_PER_GROUP = 5
N_CLONES = 8000
DEPTHS = (12_000, 120_000)
SEED = 20261207


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)

    samples, groups = clonoscale.simulate_cohort(
        n_per_group=N_PER_GROUP,
        n_clones=N_CLONES,
        depths=DEPTHS,
        seed=SEED,
    )

    long_rows = []
    for name in sorted(samples):
        for position, count in enumerate(samples[name]):
            long_rows.append(
                {
                    "sample": name,
                    "clone": "%s_clone_%06d" % (name, position),
                    "count": int(count),
                }
            )
    counts_path = clonoscale.write_table(
        pd.DataFrame(long_rows), OUTPUT / "cohort_counts.tsv"
    )
    groups_path = clonoscale.write_table(
        pd.DataFrame(
            {
                "sample": sorted(groups),
                "group": [groups[name] for name in sorted(groups)],
            }
        ),
        OUTPUT / "cohort_groups.tsv",
    )

    result = clonoscale.analyze_cohort(samples, n_draws=200, n_boot=100, seed=0)
    tests = clonoscale.compare_groups(result.metrics, groups, n_perm=10_000, seed=0)

    metrics_path = clonoscale.write_table(result.metrics, OUTPUT / "metrics.tsv")
    tests_path = clonoscale.write_table(tests, OUTPUT / "group_tests.tsv")

    print("standardized completeness: %.4f" % result.target_coverage)
    print("")
    print(
        result.metrics[
            [
                "sample",
                "n_reads",
                "coverage_observed",
                "standardized_depth",
                "richness_std",
                "clonality_std",
                "cei",
                "cei_low",
                "cei_high",
            ]
        ].to_string(index=False)
    )
    print("")
    print(
        tests[
            ["metric", "mean_a", "mean_b", "difference", "cliffs_delta", "p_value", "q_value"]
        ].to_string(index=False)
    )
    print("")
    for path in (counts_path, groups_path, metrics_path, tests_path):
        print("written %s" % path)

    try:
        from clonoscale.plotting import plot_metric, plot_profiles

        print(
            "written %s"
            % plot_profiles(
                result.profiles,
                OUTPUT / "profiles.png",
                groups=groups,
                title="standardized diversity profiles",
            )
        )
        print(
            "written %s"
            % plot_metric(
                result.metrics,
                OUTPUT / "cei.png",
                metric="cei",
                groups=groups,
                title="clonal expansion index",
            )
        )
    except ImportError as exc:
        print("figures skipped: %s" % exc)


if __name__ == "__main__":
    main()
