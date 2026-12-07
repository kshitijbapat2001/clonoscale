# Changelog

## 0.1.0

First release.

- Completeness estimation from singleton and doubleton counts, with the closed form expected completeness of a subsample and bisection to the depth that reaches a target.
- Hill number diversity profiles at a standardized depth, exact at order zero and averaged over subsamples elsewhere.
- Clonal expansion index, normalized Shannon clonality, evenness ratios and the unbiased Simpson estimator.
- Bootstrap intervals with padding for the clones a library missed.
- Permutation tests between two groups, with Cliff's delta, Hedges' g and Benjamini and Hochberg adjustment.
- Readers for long count tables, wide count matrices, AIRR rearrangement tables and directories of per sample files.
- Command line interface with `coverage`, `profile`, `compare` and `demo` subcommands.
- Optional matplotlib figures for profiles and per sample metrics.
