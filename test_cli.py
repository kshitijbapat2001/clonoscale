from pathlib import Path

import pandas as pd
import pytest

from clonoscale.cli import build_parser, main

SMALL = ["--n-per-group", "2", "--n-clones", "1500", "--draws", "20", "--permutations", "200"]


def _make_demo(tmp_path):
    assert main(["demo", "-o", str(tmp_path)] + SMALL) == 0
    return tmp_path / "cohort_counts.tsv", tmp_path / "cohort_groups.tsv"


def test_parser_exposes_every_subcommand():
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--help"])
    for command in ("coverage", "profile", "compare", "demo"):
        assert command in parser.format_help()


def test_main_without_a_command_prints_help():
    assert main([]) == 1


def test_demo_writes_every_table(tmp_path):
    code = main(["demo", "-o", str(tmp_path), "--n-per-group", "3", "--n-clones",
                 "2000", "--draws", "30", "--permutations", "500"])
    assert code == 0
    for name in (
        "cohort_counts.tsv",
        "cohort_groups.tsv",
        "demo_metrics.tsv",
        "demo_profiles.tsv",
        "demo_group_tests.tsv",
    ):
        assert (tmp_path / name).exists()
    metrics = pd.read_csv(tmp_path / "demo_metrics.tsv", sep="\t")
    assert len(metrics) == 6
    assert "cei" in metrics.columns
    assert metrics["cei"].between(0.0, 1.0).all()
    tests = pd.read_csv(tmp_path / "demo_group_tests.tsv", sep="\t")
    assert "p_value" in tests.columns


def test_coverage_command_reports_a_target(tmp_path, capsys):
    counts_path, _ = _make_demo(tmp_path)
    assert main(["coverage", str(counts_path)]) == 0
    printed = capsys.readouterr().out
    assert "coverage_observed" in printed
    assert "highest completeness every sample can reach" in printed


def test_coverage_command_can_write_a_table(tmp_path):
    counts_path, _ = _make_demo(tmp_path)
    target = tmp_path / "coverage.tsv"
    assert main(["coverage", str(counts_path), "-o", str(target)]) == 0
    assert "coverage_observed" in pd.read_csv(target, sep="\t").columns


def test_profile_command_writes_metrics_and_profiles(tmp_path):
    counts_path, _ = _make_demo(tmp_path)
    prefix = tmp_path / "run"
    assert main(["profile", str(counts_path), "-o", str(prefix), "--draws", "20"]) == 0
    metrics = Path(str(prefix) + "_metrics.tsv")
    profiles = Path(str(prefix) + "_profiles.tsv")
    assert metrics.exists() and profiles.exists()
    frame = pd.read_csv(metrics, sep="\t")
    assert len(frame) == 4
    assert frame["standardized_depth"].le(frame["n_reads"]).all()


def test_profile_command_adds_bootstrap_columns(tmp_path):
    counts_path, _ = _make_demo(tmp_path)
    prefix = tmp_path / "boot"
    assert (
        main(
            [
                "profile",
                str(counts_path),
                "-o",
                str(prefix),
                "--draws",
                "15",
                "--bootstrap",
                "5",
            ]
        )
        == 0
    )
    frame = pd.read_csv(Path(str(prefix) + "_metrics.tsv"), sep="\t")
    assert "cei_low" in frame.columns
    assert "cei_high" in frame.columns


def test_compare_command_writes_group_tests(tmp_path):
    counts_path, groups_path = _make_demo(tmp_path)
    prefix = tmp_path / "cmp"
    assert (
        main(
            [
                "compare",
                str(counts_path),
                "--groups",
                str(groups_path),
                "-o",
                str(prefix),
                "--draws",
                "20",
                "--permutations",
                "300",
            ]
        )
        == 0
    )
    tests = pd.read_csv(Path(str(prefix) + "_group_tests.tsv"), sep="\t")
    assert "cei" in tests["metric"].tolist()
    assert tests["p_value"].notna().any()
