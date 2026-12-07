"""Readers for the table shapes repertoire pipelines usually produce.

Three layouts are handled. A long table with one row per clone per sample, a
wide matrix with one column per sample, and an AIRR rearrangement table with
one row per rearrangement. Gzipped files are read directly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence

import numpy as np
import pandas as pd

__all__ = [
    "SAMPLE_COLUMNS",
    "CLONE_COLUMNS",
    "COUNT_COLUMNS",
    "detect_format",
    "read_long",
    "read_wide",
    "read_airr",
    "read_groups",
    "load_cohort",
    "write_table",
]

SAMPLE_COLUMNS = (
    "sample",
    "sample_id",
    "sample_name",
    "repertoire_id",
    "library",
    "subject",
    "donor",
)
CLONE_COLUMNS = (
    "clone",
    "clone_id",
    "clonotype",
    "clonotype_id",
    "cdr3",
    "cdr3_aa",
    "junction_aa",
    "junction",
    "aminoacid",
    "nucleotide",
    "rearrangement",
)
COUNT_COLUMNS = (
    "count",
    "counts",
    "reads",
    "templates",
    "duplicate_count",
    "reads_count",
    "clone_count",
    "abundance",
    "umi_count",
    "n",
)
GROUP_COLUMNS = (
    "group",
    "class",
    "label",
    "arm",
    "condition",
    "response",
    "status",
    "timepoint",
)
AIRR_MARKERS = ("junction_aa", "junction", "v_call", "j_call", "duplicate_count")
TABLE_SUFFIXES = (".tsv", ".txt", ".csv", ".tab")


def _separator_for(path) -> str:
    name = str(path).lower()
    if name.endswith(".gz"):
        name = name[:-3]
    if name.endswith(".csv"):
        return ","
    return "\t"


def _pick(columns: Iterable[str], candidates: Sequence[str], role: str, override=None) -> str:
    available = list(columns)
    lowered = {str(column).lower(): column for column in available}
    if override is not None:
        if override in available:
            return override
        key = str(override).lower()
        if key in lowered:
            return lowered[key]
        raise ValueError("column '%s' is not in the file" % override)
    for candidate in candidates:
        if candidate in lowered:
            return lowered[candidate]
    raise ValueError(
        "could not find a %s column, pass one explicitly. columns present: %s"
        % (role, ", ".join(str(column) for column in available[:12]))
    )


def _aggregate(frame: pd.DataFrame, clone_columns: Sequence[str], count_column: str) -> np.ndarray:
    work = frame.loc[:, list(clone_columns) + [count_column]].copy()
    work[count_column] = pd.to_numeric(work[count_column], errors="coerce").fillna(0.0)
    for column in clone_columns:
        work[column] = work[column].astype(str)
    grouped = work.groupby(list(clone_columns), dropna=False)[count_column].sum()
    values = np.rint(grouped.to_numpy(dtype=float)).astype(np.int64)
    return values[values > 0]


def _base_name(path) -> str:
    return Path(str(path)).name.split(".")[0]


def detect_format(path) -> str:
    """Guess which reader fits a file from its header row."""
    header = pd.read_csv(path, sep=_separator_for(path), nrows=0)
    lowered = {str(column).lower() for column in header.columns}
    has_sample = any(column in lowered for column in SAMPLE_COLUMNS)
    has_clone = any(column in lowered for column in CLONE_COLUMNS)
    has_count = any(column in lowered for column in COUNT_COLUMNS)
    airr_hits = sum(1 for column in AIRR_MARKERS if column in lowered)
    if has_sample and has_clone and has_count:
        return "long"
    if airr_hits >= 2 or (has_clone and has_count):
        return "airr"
    return "wide"


def read_long(path, sample_col=None, clone_col=None, count_col=None, sep=None) -> Dict[str, np.ndarray]:
    """Read a table with one row per clone per sample."""
    frame = pd.read_csv(path, sep=sep or _separator_for(path), low_memory=False)
    sample_column = _pick(frame.columns, SAMPLE_COLUMNS, "sample", sample_col)
    clone_column = _pick(frame.columns, CLONE_COLUMNS, "clone", clone_col)
    count_column = _pick(frame.columns, COUNT_COLUMNS, "count", count_col)
    out: Dict[str, np.ndarray] = {}
    for name, part in frame.groupby(sample_column, dropna=False):
        values = _aggregate(part, [clone_column], count_column)
        if values.size:
            out[str(name)] = values
    if not out:
        raise ValueError("no sample in %s had any positive counts" % path)
    return out


def read_wide(path, clone_col=None, sep=None) -> Dict[str, np.ndarray]:
    """Read a clone by sample count matrix."""
    frame = pd.read_csv(path, sep=sep or _separator_for(path), low_memory=False)
    if frame.shape[1] < 2:
        raise ValueError("a wide matrix needs a clone column and at least one sample")
    if clone_col is None:
        first = frame.columns[0]
        numeric = pd.to_numeric(frame[first], errors="coerce")
        clone_col = first if bool(numeric.isna().any()) else None
    out: Dict[str, np.ndarray] = {}
    for column in frame.columns:
        if clone_col is not None and column == clone_col:
            continue
        numeric = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
        values = np.rint(numeric.to_numpy(dtype=float)).astype(np.int64)
        values = values[values > 0]
        if values.size:
            out[str(column)] = values
    if not out:
        raise ValueError("no column in %s held positive counts" % path)
    return out


def read_airr(path, sample=None, count_col=None, clone_cols=None, sep=None) -> Dict[str, np.ndarray]:
    """Read an AIRR rearrangement table and collapse it into clone counts.

    Clones are keyed on the junction amino acid sequence together with the V
    and J calls when those columns are present. Rows without a count column are
    treated as one observation each.
    """
    frame = pd.read_csv(path, sep=sep or _separator_for(path), low_memory=False)
    if clone_cols is None:
        preferred = [
            column
            for column in ("junction_aa", "v_call", "j_call")
            if column in frame.columns
        ]
        if not preferred:
            preferred = [_pick(frame.columns, CLONE_COLUMNS, "clone")]
        clone_cols = preferred
    else:
        clone_cols = [
            _pick(frame.columns, CLONE_COLUMNS, "clone", column) for column in clone_cols
        ]
    if count_col is None:
        try:
            count_col = _pick(frame.columns, COUNT_COLUMNS, "count")
        except ValueError:
            count_col = "_clonoscale_count"
            frame = frame.assign(_clonoscale_count=1)
    else:
        count_col = _pick(frame.columns, COUNT_COLUMNS, "count", count_col)
    name = str(sample) if sample is not None else _base_name(path)
    values = _aggregate(frame, clone_cols, count_col)
    if not values.size:
        raise ValueError("no positive counts found in %s" % path)
    return {name: values}


def read_groups(path, sample_col=None, group_col=None, sep=None) -> Dict[str, str]:
    """Read a two column table mapping sample name to group label."""
    frame = pd.read_csv(path, sep=sep or _separator_for(path))
    sample_column = _pick(frame.columns, SAMPLE_COLUMNS, "sample", sample_col)
    group_column = _pick(frame.columns, GROUP_COLUMNS, "group", group_col)
    out: Dict[str, str] = {}
    for sample_name, group_name in zip(frame[sample_column], frame[group_column]):
        if pd.isna(sample_name) or pd.isna(group_name):
            continue
        out[str(sample_name)] = str(group_name)
    if not out:
        raise ValueError("no usable sample to group pairs in %s" % path)
    return out


def load_cohort(
    path,
    fmt: str = "auto",
    sample_col=None,
    clone_col=None,
    count_col=None,
    sep=None,
) -> Dict[str, np.ndarray]:
    """Load every sample from a file or from a directory of per sample files."""
    target = Path(str(path))
    if not target.exists():
        raise FileNotFoundError("no such file or directory: %s" % target)
    if target.is_dir():
        out: Dict[str, np.ndarray] = {}
        for child in sorted(target.iterdir()):
            if child.is_dir() or child.name.startswith("."):
                continue
            stem = child.name[:-3] if child.name.lower().endswith(".gz") else child.name
            if not stem.lower().endswith(TABLE_SUFFIXES):
                continue
            part = load_cohort(
                child,
                fmt=fmt,
                sample_col=sample_col,
                clone_col=clone_col,
                count_col=count_col,
                sep=sep,
            )
            if len(part) == 1:
                out[_base_name(child)] = next(iter(part.values()))
            else:
                out.update(part)
        if not out:
            raise ValueError("no readable count tables found in %s" % target)
        return out
    chosen = detect_format(target) if fmt == "auto" else fmt
    if chosen == "long":
        return read_long(
            target,
            sample_col=sample_col,
            clone_col=clone_col,
            count_col=count_col,
            sep=sep,
        )
    if chosen == "wide":
        return read_wide(target, clone_col=clone_col, sep=sep)
    if chosen == "airr":
        return read_airr(
            target,
            count_col=count_col,
            clone_cols=[clone_col] if clone_col else None,
            sep=sep,
        )
    raise ValueError("format must be 'auto', 'long', 'wide' or 'airr'")


def write_table(frame: pd.DataFrame, path) -> Path:
    """Write a table next to its separator convention and return the path."""
    target = Path(str(path))
    if target.parent and not target.parent.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target, sep=_separator_for(target), index=False)
    return target
