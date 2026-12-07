"""clonoscale: depth standardized clonal architecture metrics for immune repertoires.

The problem the package addresses is that repertoire diversity and clonality
numbers move with sequencing depth, which makes them hard to compare across
patients, time points and treatment arms. Every sample is standardised to one
estimated completeness first, and the metrics are reported there.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .bootstrap import (
    BOOTSTRAP_METRICS,
    augmented_probabilities,
    bootstrap_sample_metrics,
)
from .compare import (
    DEFAULT_COMPARISON_METRICS,
    benjamini_hochberg,
    cliffs_delta,
    compare_groups,
    hedges_g,
    permutation_test,
)
from .coverage import (
    chao1,
    coverage_curve,
    expected_coverage,
    frequency_counts,
    sample_coverage,
    size_at_coverage,
)
from .hill import (
    DEFAULT_Q_GRID,
    hill_numbers,
    normalize_q_grid,
    profile_value,
    rarefied_hill_profile,
    rarefied_richness,
    simpson_concentration_unbiased,
    simpson_hill_unbiased,
)
from .index import (
    DEFAULT_Q_MAX,
    SampleResult,
    analyze_sample,
    clonal_expansion_index,
    normalized_shannon_clonality,
)
from .io import (
    detect_format,
    load_cohort,
    read_airr,
    read_groups,
    read_long,
    read_wide,
    write_table,
)
from .pipeline import CohortResult, analyze_cohort, recommend_target_coverage
from .simulate import clone_frequencies, simulate_cohort, simulate_counts

__all__ = [
    "__version__",
    "BOOTSTRAP_METRICS",
    "CohortResult",
    "DEFAULT_COMPARISON_METRICS",
    "DEFAULT_Q_GRID",
    "DEFAULT_Q_MAX",
    "SampleResult",
    "analyze_cohort",
    "analyze_sample",
    "augmented_probabilities",
    "benjamini_hochberg",
    "bootstrap_sample_metrics",
    "chao1",
    "cliffs_delta",
    "clonal_expansion_index",
    "clone_frequencies",
    "compare_groups",
    "coverage_curve",
    "detect_format",
    "expected_coverage",
    "frequency_counts",
    "hedges_g",
    "hill_numbers",
    "load_cohort",
    "normalize_q_grid",
    "normalized_shannon_clonality",
    "permutation_test",
    "profile_value",
    "rarefied_hill_profile",
    "rarefied_richness",
    "read_airr",
    "read_groups",
    "read_long",
    "read_wide",
    "recommend_target_coverage",
    "sample_coverage",
    "simpson_concentration_unbiased",
    "simpson_hill_unbiased",
    "simulate_cohort",
    "simulate_counts",
    "size_at_coverage",
    "write_table",
]
