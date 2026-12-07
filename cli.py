"""Command line interface for clonoscale."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import __version__
from .compare import DEFAULT_COMPARISON_METRICS, compare_groups
from .coverage import chao1, frequency_counts, sample_coverage
from .io import load_cohort, read_groups, write_table
from .pipeline import analyze_cohort, recommend_target_coverage
from .simulate import simulate_cohort

__all__ = ["main", "build_parser"]

_FLOAT_FORMAT = "%.6g"


def _add_input_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "input",
        help="count table, AIRR rearrangement table, or a directory of per sample tables",
    )
    parser.add_argument(
        "--format",
        dest="input_format",
        default="auto",
        choices=("auto", "long", "wide", "airr"),
        help="input layout, guessed from the header by default",
    )
    parser.add_argument("--sample-col", default=None, help="name of the sample column")
    parser.add_argument("--clone-col", default=None, help="name of the clone column")
    parser.add_argument("--count-col", default=None, help="name of the count column")
    parser.add_argument("--sep", default=None, help="column separator, inferred by default")


def _add_shared_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--coverage",
        type=float,
        default=None,
        help="completeness to standardise to, chosen from the cohort by default",
    )
    parser.add_argument(
        "--draws", type=int, default=200, help="subsamples averaged per sample"
    )
    parser.add_argument(
        "--min-reads", type=int, default=200, help="skip samples below this library size"
    )
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument(
        "--plot", action="store_true", help="also write figures, needs matplotlib"
    )


def _load_samples(args) -> Dict[str, np.ndarray]:
    return load_cohort(
        args.input,
        fmt=args.input_format,
        sample_col=args.sample_col,
        clone_col=args.clone_col,
        count_col=args.count_col,
        sep=args.sep,
    )


def _show(frame: pd.DataFrame, columns: Optional[List[str]] = None) -> None:
    view = frame if columns is None else frame[[c for c in columns if c in frame.columns]]
    print(view.to_string(index=False, float_format=lambda value: _FLOAT_FORMAT % value))


def _maybe_plot(result, groups, prefix: str) -> List[Path]:
    from .plotting import plot_metric, plot_profiles

    written = [
        plot_profiles(
            result.profiles,
            prefix + "_profiles.png",
            groups=groups,
            title="standardized diversity profiles",
        ),
        plot_metric(
            result.metrics,
            prefix + "_cei.png",
            metric="cei",
            groups=groups,
            title="clonal expansion index",
        ),
    ]
    return written


def _command_coverage(args) -> int:
    samples = _load_samples(args)
    rows = []
    for name in sorted(samples):
        counts = samples[name]
        tallies = frequency_counts(counts)
        rows.append(
            {
                "sample": name,
                "n_reads": tallies["n_reads"],
                "n_clones_observed": tallies["n_clones"],
                "singletons": tallies["f1"],
                "doubletons": tallies["f2"],
                "coverage_observed": round(sample_coverage(counts), 5),
                "chao1_richness": round(chao1(counts)["richness"], 1),
            }
        )
    table = pd.DataFrame(rows)
    _show(table)
    target = recommend_target_coverage(samples, min_reads=args.min_reads)
    print("")
    print("highest completeness every sample can reach: %.4f" % target)
    print("pass --coverage %.4f to hold this value fixed across analyses" % target)
    if args.out:
        print("table written to %s" % write_table(table, args.out))
    return 0


def _command_profile(args) -> int:
    samples = _load_samples(args)
    groups = read_groups(args.groups) if args.groups else None
    result = analyze_cohort(
        samples,
        target_coverage=args.coverage,
        n_draws=args.draws,
        n_boot=args.bootstrap,
        min_reads=args.min_reads,
        seed=args.seed,
    )
    prefix = str(args.out)
    metrics_path = write_table(result.metrics, prefix + "_metrics.tsv")
    profiles_path = write_table(result.profiles, prefix + "_profiles.tsv")
    print("standardized completeness: %.4f" % result.target_coverage)
    print("")
    _show(
        result.metrics,
        [
            "sample",
            "n_reads",
            "coverage_observed",
            "standardized_depth",
            "richness_std",
            "hill_q1_std",
            "clonality_std",
            "cei",
        ],
    )
    if result.skipped:
        print("")
        for name, reason in sorted(result.skipped.items()):
            print("skipped %s: %s" % (name, reason))
    print("")
    print("metrics written to %s" % metrics_path)
    print("profiles written to %s" % profiles_path)
    if args.plot:
        for path in _maybe_plot(result, groups, prefix):
            print("figure written to %s" % path)
    return 0


def _command_compare(args) -> int:
    samples = _load_samples(args)
    groups = read_groups(args.groups)
    kept = {name: counts for name, counts in samples.items() if name in groups}
    missing = sorted(set(samples) - set(kept))
    if not kept:
        raise SystemExit(
            "none of the sample names in the count table appear in the group table"
        )
    result = analyze_cohort(
        kept,
        target_coverage=args.coverage,
        n_draws=args.draws,
        n_boot=args.bootstrap,
        min_reads=args.min_reads,
        seed=args.seed,
    )
    tests = compare_groups(
        result.metrics,
        groups,
        metrics=tuple(args.metrics) if args.metrics else DEFAULT_COMPARISON_METRICS,
        n_perm=args.permutations,
        seed=args.seed,
    )
    prefix = str(args.out)
    metrics_path = write_table(result.metrics, prefix + "_metrics.tsv")
    profiles_path = write_table(result.profiles, prefix + "_profiles.tsv")
    tests_path = write_table(tests, prefix + "_group_tests.tsv")
    print("standardized completeness: %.4f" % result.target_coverage)
    if missing:
        print("samples without a group label were dropped: %s" % ", ".join(missing))
    print("")
    _show(tests)
    print("")
    print("metrics written to %s" % metrics_path)
    print("profiles written to %s" % profiles_path)
    print("group tests written to %s" % tests_path)
    if args.plot:
        for path in _maybe_plot(result, groups, prefix):
            print("figure written to %s" % path)
    return 0


def _command_demo(args) -> int:
    out = Path(str(args.out))
    out.mkdir(parents=True, exist_ok=True)
    samples, groups = simulate_cohort(
        n_per_group=args.n_per_group,
        n_clones=args.n_clones,
        depths=(args.min_depth, args.max_depth),
        seed=args.seed,
    )
    long_rows = []
    for name in sorted(samples):
        for position, value in enumerate(samples[name]):
            long_rows.append(
                {
                    "sample": name,
                    "clone": "%s_clone_%06d" % (name, position),
                    "count": int(value),
                }
            )
    counts_path = write_table(pd.DataFrame(long_rows), out / "cohort_counts.tsv")
    groups_path = write_table(
        pd.DataFrame(
            {"sample": sorted(groups), "group": [groups[k] for k in sorted(groups)]}
        ),
        out / "cohort_groups.tsv",
    )
    result = analyze_cohort(samples, n_draws=args.draws, seed=args.seed)
    tests = compare_groups(
        result.metrics, groups, n_perm=args.permutations, seed=args.seed
    )
    prefix = str(out / "demo")
    metrics_path = write_table(result.metrics, prefix + "_metrics.tsv")
    profiles_path = write_table(result.profiles, prefix + "_profiles.tsv")
    tests_path = write_table(tests, prefix + "_group_tests.tsv")
    print("simulated %d samples in two arms" % len(samples))
    print("library sizes run from %d to %d reads" % (args.min_depth, args.max_depth))
    print("standardized completeness: %.4f" % result.target_coverage)
    print("")
    _show(
        result.metrics,
        [
            "sample",
            "n_reads",
            "coverage_observed",
            "standardized_depth",
            "richness_std",
            "clonality_std",
            "cei",
        ],
    )
    print("")
    _show(tests, ["metric", "mean_a", "mean_b", "difference", "cliffs_delta", "p_value", "q_value"])
    print("")
    for path in (counts_path, groups_path, metrics_path, profiles_path, tests_path):
        print("written %s" % path)
    if args.plot:
        try:
            for path in _maybe_plot(result, groups, prefix):
                print("written %s" % path)
        except ImportError as exc:
            print("figures skipped: %s" % exc)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clonoscale",
        description=(
            "Depth standardized clonal architecture metrics for immune receptor "
            "repertoires."
        ),
    )
    parser.add_argument("--version", action="version", version="clonoscale %s" % __version__)
    subparsers = parser.add_subparsers(dest="command")

    coverage_parser = subparsers.add_parser(
        "coverage", help="report library size and estimated completeness per sample"
    )
    _add_input_arguments(coverage_parser)
    coverage_parser.add_argument(
        "--min-reads", type=int, default=200, help="skip samples below this library size"
    )
    coverage_parser.add_argument("-o", "--out", default=None, help="optional output table")
    coverage_parser.set_defaults(handler=_command_coverage)

    profile_parser = subparsers.add_parser(
        "profile", help="standardise every sample and write metrics and profiles"
    )
    _add_input_arguments(profile_parser)
    _add_shared_arguments(profile_parser)
    profile_parser.add_argument(
        "-o", "--out", default="clonoscale", help="output path prefix"
    )
    profile_parser.add_argument(
        "--bootstrap", type=int, default=0, help="bootstrap replicates per sample"
    )
    profile_parser.add_argument(
        "--groups", default=None, help="optional sample to group table, used for colours"
    )
    profile_parser.set_defaults(handler=_command_profile)

    compare_parser = subparsers.add_parser(
        "compare", help="standardise every sample then test two groups"
    )
    _add_input_arguments(compare_parser)
    _add_shared_arguments(compare_parser)
    compare_parser.add_argument(
        "--groups", required=True, help="table mapping sample name to group label"
    )
    compare_parser.add_argument(
        "-o", "--out", default="clonoscale", help="output path prefix"
    )
    compare_parser.add_argument(
        "--bootstrap", type=int, default=0, help="bootstrap replicates per sample"
    )
    compare_parser.add_argument(
        "--permutations", type=int, default=10_000, help="label permutations per metric"
    )
    compare_parser.add_argument(
        "--metrics", nargs="*", default=None, help="metric columns to test"
    )
    compare_parser.set_defaults(handler=_command_compare)

    demo_parser = subparsers.add_parser(
        "demo", help="simulate a cohort, run the whole workflow and write every table"
    )
    demo_parser.add_argument("-o", "--out", default="clonoscale_demo", help="output directory")
    demo_parser.add_argument("--n-per-group", type=int, default=6, help="samples per arm")
    demo_parser.add_argument(
        "--n-clones", type=int, default=20_000, help="clones in the source repertoire"
    )
    demo_parser.add_argument("--min-depth", type=int, default=30_000, help="smallest library")
    demo_parser.add_argument("--max-depth", type=int, default=300_000, help="largest library")
    demo_parser.add_argument("--draws", type=int, default=100, help="subsamples per sample")
    demo_parser.add_argument(
        "--permutations", type=int, default=5_000, help="label permutations per metric"
    )
    demo_parser.add_argument("--seed", type=int, default=0, help="random seed")
    demo_parser.add_argument("--plot", action="store_true", help="also write figures")
    demo_parser.set_defaults(handler=_command_demo)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 1
    return int(handler(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
