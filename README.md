# clonoscale

Immune repertoire diversity and clonality metrics that stay comparable when sequencing depth does not.

## The problem

Most TCR and BCR repertoire studies report one diversity or clonality number per sample and then compare those numbers across patients, time points or treatment arms. Those numbers move with library size. Two aliquots of the same blood draw, one sequenced to 30,000 templates and one to 300,000, will not give the same observed richness, the same Shannon entropy or the same normalized clonality. The deeper library sees more rare clones, so it looks more diverse, and the apparent difference has nothing to do with biology.

The usual workaround is to subsample every library down to the smallest read count in the cohort. That throws away most of the data in the deep samples and still ties the answer to one arbitrary depth. A single shallow outlier drags the whole cohort down with it.

clonoscale standardizes samples by estimated completeness instead of by read count, then reports a small set of metrics at that shared completeness. Completeness is the fraction of the source repertoire a library actually captured. Two libraries standardized to 80 percent completeness are answering the same question about the same amount of the underlying repertoire, even when one of them needed ten times as many reads to get there.

## What it does

Four steps, in order.

1. Estimate how complete each library is, using the singleton and doubleton counts.
2. Pick the highest completeness every sample in the cohort can reach, which is the completeness of the least complete sample.
3. Work out how many reads each sample needs to hit that completeness, then compute the diversity profile at exactly that depth.
4. Reduce the profile to a few interpretable numbers, with bootstrap intervals and a permutation test between groups.

The headline number is the **clonal expansion index**, written `cei` in the output. It runs from 0 for a perfectly even repertoire towards 1 when a single clone carries the whole library, it is bounded, and because it is read off a standardized profile it can be compared across samples of unequal depth. Normalized Shannon clonality is reported alongside it, computed the same standardized way, so results stay connected to what the field already publishes.

## Install

```powershell
python -m pip install -e .
```

Add the optional plotting dependency if you want figures.

```powershell
python -m pip install -e ".[plot]"
```

Requirements are Python 3.9 or newer, numpy, scipy and pandas. matplotlib is optional and only needed for plots.

## Quick start

Run the built in demo first. It simulates a cohort with a deliberate depth imbalance, runs the whole workflow and writes every table it produced, so you can see the expected output shape before touching your own data.

```powershell
clonoscale demo -o demo_run
```

Then look at your own data. Start with the completeness report, because it tells you what the cohort can support.

```powershell
clonoscale coverage my_counts.tsv
```

Profile every sample at the shared completeness.

```powershell
clonoscale profile my_counts.tsv -o results/cohort --bootstrap 200 --plot
```

Compare two groups.

```powershell
clonoscale compare my_counts.tsv --groups my_groups.tsv -o results/cohort
```

From Python.

```python
import clonoscale

samples = clonoscale.load_cohort("my_counts.tsv")
result = clonoscale.analyze_cohort(samples, n_boot=200)

print(result.target_coverage)
print(result.metrics[["sample", "n_reads", "standardized_depth", "cei", "cei_low", "cei_high"]])

groups = clonoscale.read_groups("my_groups.tsv")
print(clonoscale.compare_groups(result.metrics, groups))
```

A single sample, if that is all you need.

```python
import clonoscale

counts = [1402, 883, 571, 310, 98, 44, 12, 5, 3, 1, 1, 1]
print(clonoscale.sample_coverage(counts))
print(clonoscale.analyze_sample(counts, target_coverage=0.9).metrics["cei"])
```

## Input formats

The reader guesses the layout from the header row. Pass `--format` to override it, and `--sample-col`, `--clone-col` or `--count-col` to name columns yourself.

**Long table.** One row per clone per sample. This is the most reliable layout to supply.

```
sample	clone	count
pt01_pre	CASSLGQAYEQYF	1402
pt01_pre	CASSFSTGTGAYEQYF	883
pt01_post	CASSLGQAYEQYF	9120
```

**Wide matrix.** First column names the clone, every other column is a sample.

```
clone	pt01_pre	pt01_post
CASSLGQAYEQYF	1402	9120
CASSFSTGTGAYEQYF	883	406
```

**AIRR rearrangement table.** One row per rearrangement, following the AIRR Community schema. Rows are collapsed on `junction_aa` together with `v_call` and `j_call` when those columns are present, and `duplicate_count` is used as the count. Rows without any count column are treated as one observation each.

**A directory.** Point the tool at a folder of per sample tables and each file becomes one sample, named after the file. Files ending in `.tsv`, `.txt`, `.csv` or `.tab` are read, optionally gzipped, and everything else is ignored.

Counts must be whole numbers. Relative frequencies are rejected rather than silently rounded, because every estimator here is derived for discrete sampling and frequencies carry no information about depth.

**Group table.** Two columns for the group comparison.

```
sample	group
pt01_pre	pre
pt01_post	post
```

## Output

`*_metrics.tsv` has one row per sample.

| column | meaning |
| --- | --- |
| `n_reads` | library size after dropping zero counts |
| `n_clones_observed` | distinct clones seen |
| `singletons`, `doubletons` | clones seen once and twice, which drive the completeness estimate |
| `coverage_observed` | estimated fraction of the source repertoire this library captured |
| `chao1_richness` | lower bound on the number of clones in the source repertoire |
| `standardized_depth` | reads needed to reach the shared completeness |
| `standardized_coverage` | completeness actually achieved |
| `coverage_shortfall` | true when the sample could not reach the target and was profiled at full depth |
| `richness_std` | clones expected at the standardized depth |
| `hill_q1_std`, `hill_q2_std` | Shannon and Simpson diversity in effective clone units |
| `evenness_q1_std`, `evenness_q2_std` | those diversities divided by richness |
| `clonality_std` | normalized Shannon clonality at the standardized depth |
| `cei` | clonal expansion index |
| `hill_q2_unbiased` | Simpson diversity from the unbiased estimator, which needs no depth correction |
| `top_clone_fraction` | share of the library held by the largest clone |

With `--bootstrap` each of the standardized metrics gains `_low`, `_high` and `_sd` columns.

`*_profiles.tsv` has one row per sample per diversity order, with the Hill number and the evenness ratio. This is the table to plot.

`*_group_tests.tsv` has one row per metric, with group means, the difference, Cliff's delta, Hedges' g, a permutation p value and a Benjamini and Hochberg adjusted q value.

## The method

Write `x_i` for the number of reads assigned to clone `i`, `n` for the library size, `f1` for the number of clones seen exactly once and `f2` for the number seen exactly twice.

**Completeness.** The Good and Turing estimator with the Chao and Jost correction.

```
C = 1 - (f1 / n) * [ (n - 1) * f1 / ( (n - 1) * f1 + 2 * f2 ) ]
```

Singletons are the signal. A library full of clones seen exactly once is still finding new clones, so it has not covered the repertoire. A library with no singletons at all has an estimated completeness of 1.

**Completeness of a subsample.** For a subsample of `m` reads drawn without replacement, the expected completeness is available in closed form.

```
C(m) = 1 - sum_i (x_i / n) * binom(n - x_i, m) / binom(n - 1, m)
```

This is increasing in `m`, so the depth that reaches any target completeness is found by bisection. At `m` equal to one it reduces exactly to the unbiased estimator of the Simpson concentration, which is a useful check and is one of the unit tests.

**Diversity profile.** Hill numbers of order `q` put richness, Shannon diversity and Simpson diversity on one axis, all in units of effective clone number.

```
D(q) = ( sum_i p_i ** q ) ** ( 1 / (1 - q) )     for q other than 1
D(1) = exp( - sum_i p_i * log p_i )
D(0) = number of clones present
```

Low `q` weights rare clones, high `q` weights abundant ones. The profile is computed at the standardized depth. Richness uses the analytic rarefaction curve, so it is exact. The other orders average the underlying sum over subsamples drawn without replacement and then apply the Hill transform, which keeps the `q` equal to 0 end identical to the analytic result.

These are plug in values for a library of the standardized size, not bias corrected estimates of the source repertoire. That choice is deliberate. The aim is a quantity that behaves the same way in every sample, and the plug in value at a shared depth is exactly that. The bias corrected companions are reported next to it, as `chao1_richness` and `hill_q2_unbiased`, so you can see both.

**Clonal expansion index.** Divide the profile by its own richness to get the evenness curve, which starts at 1 by construction and falls as abundance concentrates. The index is one minus the average height of that curve.

```
cei = 1 - (1 / q_max) * integral from 0 to q_max of [ D(q) / D(0) ] dq
```

with `q_max` set to 2 by default and the integral taken by the trapezoid rule on the profiled grid. It is 0 for a perfectly even repertoire, it rises monotonically with dominance, and it stays below 1.

The index is new as a packaged metric. Its ingredients are not. Hill numbers, analytic rarefaction, the Good and Turing completeness estimator, coverage based standardization and evenness ratios are all long established, and the references below are the primary sources. What clonoscale contributes is the composition, a default workflow that applies it correctly to repertoire count tables, and one bounded number that survives the depth imbalance real cohorts have.

**Intervals.** Each bootstrap replicate is a fresh library of the same size, drawn from the observed clone frequencies scaled by the estimated completeness and padded with the estimated number of clones the library missed. Without that padding, richness intervals collapse onto the observed clone list and come out far too narrow. The padding spreads the missing mass evenly rather than tilting it towards the rarest clones, which keeps the construction simple at the cost of a slightly conservative interval at `q` equal to 0.

**Group tests.** Repertoire metrics are skewed and cohorts are small, so the test is a label permutation on the difference in group means, reported with Cliff's delta as a rank effect size and Hedges' g as a standardized mean difference. P values across metrics are adjusted by Benjamini and Hochberg.

## Choosing settings

`--coverage` fixes the standardized completeness. Leave it off and the cohort picks the highest value every sample can reach. Set it explicitly when you want to add samples later and keep the numbers comparable, which matters for a study that accrues over time. Record the value you used.

`--draws` sets how many subsamples are averaged per sample. The default of 200 is smooth enough for publication figures. Drop it to 50 while exploring and raise it if the profiles look ragged.

`--min-reads` drops libraries too small to say anything about. Samples below the threshold are listed as skipped rather than quietly removed.

`--bootstrap` controls the intervals. 200 replicates is a reasonable default and it is the slowest part of the run.

A sample whose own completeness sits far below the rest of the cohort will drag the target down for everyone. The `coverage` subcommand exists so you can see that before it happens, and decide whether to drop the outlier or accept the lower target.

## What this does not do

It does not fix a library that is too shallow to see the repertoire. If every sample has a completeness of 0.3, standardizing them to 0.3 makes them comparable and still leaves you looking at a small and rare biased slice of each repertoire.

It does not know what a clone is. Clone definitions come from whatever produced the count table, and two pipelines that collapse rearrangements differently will give different numbers. Keep the clone definition fixed across a comparison.

It does not correct for PCR amplification bias, sampling of blood versus tissue, or cell input. Counts are treated as a sample of the repertoire the library was built from, and anything upstream of that is your problem.

It does not do sequence level work. There is no clustering, no motif discovery, no HLA binding prediction and no overlap or similarity measure between repertoires. The scope is clonal abundance structure of one sample at a time.

It does not claim the clonal expansion index predicts anything in particular. It is a bounded, depth stable summary of clonal architecture. Whether it associates with response in your cohort is an empirical question for your cohort.

## Reproducibility

Every random step takes a seed and the seeds are threaded through the cohort pipeline, so a rerun with the same inputs and the same `--seed` gives the same numbers. The standardized completeness is written to the console and stored on the result object, so quote it in a methods section along with the package version.

## Tests

```powershell
python -m pip install -e ".[dev]"
python -m pytest -q
```

The suite checks the estimators against their closed forms where closed forms exist, against direct simulation where they do not, and checks that standardization actually shrinks the depth artefact on simulated data where the truth is known.

## References

Hill, M. O. (1973). Diversity and evenness: a unifying notation and its consequences. Ecology 54, 427 to 432.

Hurlbert, S. H. (1971). The nonconcept of species diversity: a critique and alternative parameters. Ecology 52, 577 to 586.

Good, I. J. (1953). The population frequencies of species and the estimation of population parameters. Biometrika 40, 237 to 264.

Chao, A. (1984). Nonparametric estimation of the number of classes in a population. Scandinavian Journal of Statistics 11, 265 to 270.

Jost, L. (2006). Entropy and diversity. Oikos 113, 363 to 375.

Chao, A. and Jost, L. (2012). Coverage based rarefaction and extrapolation: standardizing samples by completeness rather than size. Ecology 93, 2533 to 2547.

Chao, A., Gotelli, N. J., Hsieh, T. C., Sander, E. L., Ma, K. H., Colwell, R. K. and Ellison, A. M. (2014). Rarefaction and extrapolation with Hill numbers: a framework for sampling and estimation in species diversity studies. Ecological Monographs 84, 45 to 67.

Chiu, C. H., Wang, Y. T., Walther, B. A. and Chao, A. (2014). An improved nonparametric lower bound of species richness via a modified Good Turing frequency formula. Biometrics 70, 671 to 682.

Tuomisto, H. (2012). An updated consumer's guide to evenness and related indices. Oikos 121, 1203 to 1218.

Venturi, V., Kedzierska, K., Turner, S. J., Doherty, P. C. and Davenport, M. P. (2007). Methods for comparing the diversity of samples of the T cell receptor repertoire. Journal of Immunological Methods 321, 182 to 195.

Laydon, D. J., Bangham, C. R. M. and Asquith, B. (2015). Estimating T cell repertoire diversity: limitations of classical estimators and a new approach. Philosophical Transactions of the Royal Society B 370, 20140291.

Greiff, V., Bhat, P., Cook, S. C., Menzel, U., Kang, W. and Reddy, S. T. (2015). A bioinformatic framework for immune repertoire diversity profiling enables detection of immunological status. Genome Medicine 7, 49.

Rubelt, F. et al. (2017). AIRR Community recommendations for sharing immune repertoire sequencing data. Nature Immunology 18, 1274 to 1278.

Tumeh, P. C. et al. (2014). PD-1 blockade induces responses by inhibiting adaptive immune resistance. Nature 515, 568 to 571.

## Citation

If clonoscale contributes to work you publish, please cite it. GitHub reads `CITATION.cff` and renders a formatted citation on the repository page, and the same file is understood by most reference managers.

Bapat, K. (2026). clonoscale: depth standardized clonal architecture metrics for immune receptor repertoires. Version 0.1.0. https://github.com/kshitijbapat2001/clonoscale

## License

MIT. See `LICENSE`.
