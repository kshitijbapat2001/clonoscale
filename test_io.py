import pandas as pd
import pytest

from clonoscale.io import (
    detect_format,
    load_cohort,
    read_airr,
    read_groups,
    read_long,
    read_wide,
    write_table,
)


def test_long_table_round_trip(tmp_path):
    path = tmp_path / "long.tsv"
    pd.DataFrame(
        {
            "sample": ["a", "a", "a", "b", "b"],
            "clone": ["c1", "c2", "c1", "c1", "c3"],
            "count": [5, 3, 2, 7, 1],
        }
    ).to_csv(path, sep="\t", index=False)
    assert detect_format(path) == "long"
    out = read_long(path)
    assert sorted(out) == ["a", "b"]
    assert sorted(out["a"].tolist()) == [3, 7]
    assert sorted(out["b"].tolist()) == [1, 7]


def test_long_table_accepts_explicit_columns(tmp_path):
    path = tmp_path / "custom.tsv"
    pd.DataFrame(
        {"lib": ["x", "x"], "seq": ["AAA", "BBB"], "nreads": [4, 6]}
    ).to_csv(path, sep="\t", index=False)
    out = read_long(path, sample_col="lib", clone_col="seq", count_col="nreads")
    assert sorted(out["x"].tolist()) == [4, 6]
    with pytest.raises(ValueError):
        read_long(path, sample_col="missing")


def test_wide_matrix_round_trip(tmp_path):
    path = tmp_path / "wide.tsv"
    pd.DataFrame(
        {"clone": ["c1", "c2", "c3"], "s1": [4, 0, 2], "s2": [1, 1, 0]}
    ).to_csv(path, sep="\t", index=False)
    assert detect_format(path) == "wide"
    out = read_wide(path, clone_col="clone")
    assert sorted(out["s1"].tolist()) == [2, 4]
    assert sorted(out["s2"].tolist()) == [1, 1]


def test_airr_table_collapses_duplicate_rearrangements(tmp_path):
    path = tmp_path / "donor1.tsv"
    pd.DataFrame(
        {
            "junction_aa": ["CASSL", "CASSL", "CASSQ"],
            "v_call": ["TRBV1", "TRBV1", "TRBV2"],
            "j_call": ["TRBJ1", "TRBJ1", "TRBJ2"],
            "duplicate_count": [3, 4, 9],
        }
    ).to_csv(path, sep="\t", index=False)
    assert detect_format(path) == "airr"
    out = read_airr(path)
    assert list(out) == ["donor1"]
    assert sorted(out["donor1"].tolist()) == [7, 9]


def test_airr_table_without_counts_treats_rows_as_single_reads(tmp_path):
    path = tmp_path / "donor2.tsv"
    pd.DataFrame(
        {
            "junction_aa": ["CASSL", "CASSL", "CASSQ"],
            "v_call": ["TRBV1", "TRBV1", "TRBV2"],
        }
    ).to_csv(path, sep="\t", index=False)
    out = read_airr(path)
    assert sorted(out["donor2"].tolist()) == [1, 2]


def test_load_cohort_walks_a_directory(tmp_path):
    for name in ("x", "y"):
        pd.DataFrame(
            {"junction_aa": ["A", "B"], "duplicate_count": [2, 3]}
        ).to_csv(tmp_path / ("%s.tsv" % name), sep="\t", index=False)
    (tmp_path / "notes.md").write_text("ignored", encoding="utf-8")
    out = load_cohort(tmp_path)
    assert sorted(out) == ["x", "y"]
    assert sorted(out["x"].tolist()) == [2, 3]


def test_load_cohort_reads_a_csv(tmp_path):
    path = tmp_path / "long.csv"
    pd.DataFrame(
        {"sample": ["a", "a"], "clone": ["c1", "c2"], "count": [2, 5]}
    ).to_csv(path, index=False)
    out = load_cohort(path)
    assert sorted(out["a"].tolist()) == [2, 5]


def test_load_cohort_reports_a_missing_path(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_cohort(tmp_path / "nope.tsv")


def test_read_groups(tmp_path):
    path = tmp_path / "groups.tsv"
    pd.DataFrame({"sample": ["a", "b"], "group": ["pre", "post"]}).to_csv(
        path, sep="\t", index=False
    )
    assert read_groups(path) == {"a": "pre", "b": "post"}


def test_write_table_creates_parent_directories(tmp_path):
    target = write_table(pd.DataFrame({"a": [1, 2]}), tmp_path / "nested" / "out.tsv")
    assert target.exists()
    assert pd.read_csv(target, sep="\t")["a"].tolist() == [1, 2]
