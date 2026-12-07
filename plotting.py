"""Optional figures. Requires matplotlib, which is not a hard dependency."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional

import numpy as np

__all__ = ["plot_profiles", "plot_metric"]

_MISSING = (
    "matplotlib is needed for plotting, install it with "
    "python -m pip install \"clonoscale[plot]\""
)


def _pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError(_MISSING) from exc
    return plt


def _palette(plt):
    colors = plt.rcParams["axes.prop_cycle"].by_key().get("color")
    if not colors:
        colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]
    return list(colors)


def plot_profiles(
    profiles,
    path,
    groups: Optional[Mapping[str, str]] = None,
    value: str = "hill",
    log_y: bool = True,
    title: Optional[str] = None,
) -> Path:
    """One line per sample across diversity orders."""
    plt = _pyplot()
    if value not in profiles.columns:
        raise ValueError("the profiles table has no column named '%s'" % value)
    figure, axes = plt.subplots(figsize=(6.2, 4.2))
    colors = _palette(plt)
    assigned = {}
    for name, part in profiles.groupby("sample"):
        part = part.sort_values("q")
        label = None
        color = colors[0]
        if groups:
            key = str(groups.get(str(name), "unassigned"))
            if key not in assigned:
                assigned[key] = colors[len(assigned) % len(colors)]
                label = key
            color = assigned[key]
        axes.plot(
            part["q"].to_numpy(dtype=float),
            part[value].to_numpy(dtype=float),
            color=color,
            alpha=0.85,
            linewidth=1.3,
            label=label,
        )
    axes.set_xlabel("diversity order q")
    if value == "hill":
        axes.set_ylabel("effective clones at standardized completeness")
        if log_y:
            axes.set_yscale("log")
    else:
        axes.set_ylabel(value)
    if title:
        axes.set_title(title)
    if assigned:
        axes.legend(frameon=False, fontsize=9)
    axes.spines["top"].set_visible(False)
    axes.spines["right"].set_visible(False)
    figure.tight_layout()
    target = Path(str(path))
    if target.parent and not target.parent.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=200)
    plt.close(figure)
    return target


def plot_metric(
    metrics,
    path,
    metric: str = "cei",
    groups: Optional[Mapping[str, str]] = None,
    title: Optional[str] = None,
) -> Path:
    """Per sample values of one metric, split by group."""
    plt = _pyplot()
    if metric not in metrics.columns:
        raise ValueError("the metrics table has no column named '%s'" % metric)
    frame = metrics.copy()
    if groups:
        frame["group"] = frame["sample"].astype(str).map(
            lambda name: str(groups.get(name, "unassigned"))
        )
    else:
        frame["group"] = "all samples"
    labels = sorted(frame["group"].unique())
    data = [
        frame.loc[frame["group"] == label, metric].to_numpy(dtype=float)
        for label in labels
    ]
    figure, axes = plt.subplots(figsize=(1.7 * len(labels) + 2.2, 4.2))
    axes.boxplot(data, widths=0.5, showfliers=False)
    rng = np.random.default_rng(0)
    for position, values in enumerate(data, start=1):
        jitter = position + rng.uniform(-0.12, 0.12, size=values.size)
        axes.plot(jitter, values, "o", markersize=5, alpha=0.8)
    axes.set_xticks(range(1, len(labels) + 1))
    axes.set_xticklabels(labels)
    axes.set_ylabel(metric)
    if title:
        axes.set_title(title)
    axes.spines["top"].set_visible(False)
    axes.spines["right"].set_visible(False)
    figure.tight_layout()
    target = Path(str(path))
    if target.parent and not target.parent.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=200)
    plt.close(figure)
    return target
