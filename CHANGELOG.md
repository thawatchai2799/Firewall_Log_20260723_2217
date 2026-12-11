# Changelog

Tags mark the state of the repository used for each version of the paper:
`R1` (first revision, November 2026) and `R2` (second revision, December 2026).
Result files produced by the `R1` code that were superseded in `R2` are kept under
`results/R1/` so that the two can be compared.

## R2

### Corrected: overlap measures (`overlap_analysis.py`, used by `overlap_native_features.py`)

* **N2.** The `R1` implementation searched only the 50 nearest neighbours of each
  point and skipped points for which a same-class or other-class neighbour was not
  found within that list. It now finds the nearest same-class and nearest
  other-class neighbour exactly for every point, with no limit and no exclusion.
* **Self-neighbours.** Each point was removed from its own neighbour list by
  position (`idx[:, 1]`), which is wrong when other records are at distance zero
  (exact duplicates are common in these datasets). It is now removed by index, and
  duplicates of other records count as neighbours.
* **Ties.** N3 resolves ties at the nearest distance by class majority (an even
  split counts as half an error); R includes every point tied with the k-th
  neighbour. Neither depends on the library's ordering of equidistant points any
  more. The library-order N3, the fraction of duplicated points and the fraction of
  points with a mixed-class tie set are written alongside the measures.
* **F1inv.** A feature with zero variance in both groups but different means now
  gives an infinite Fisher ratio (F1inv = 0) instead of 0. The ratio is computed in
  double precision; in single precision, near-constant columns of the native
  feature sets produced a spurious finite ratio from rounding of the column mean.
* `--selftest` compares N2, N3 and R with a brute-force reference on data that
  contains mixed-class duplicates.

Effect: N1 and the common-schema F1inv are unchanged; N2 changes for several
classes; N3 and R change materially only for classes with many cross-class
duplicates (three UNSW-NB15 classes). The composite has Spearman ρ = 0.95 with the
`R1` composite over the 29 classes. The `R1` outputs are in `results/R1/overlap/`
and `results/R1/overlap_native/`.

### Changed: controlled experiments (`controlled_experiment.py`)

* The overlap sweep is run under three partner-pool designs: `disjoint_pool`
  (partners from the same split as the point being moved; now the main design),
  `shared_pool` (the `R1` design: training-split partners for both splits) and
  `self_blend` (partners from the target class itself: a control that contracts the
  class without moving it).
* Overlap is re-measured at every level with the corrected conventions above, and
  F1inv is measured as well as N3 and R.
* Every (experiment, design, class) block is written as soon as it finishes and
  skipped on a re-run.
* Both sweeps were re-run in full. The rarity sweep reproduces the `R1` F1 values to
  three decimals; the shared-pool overlap sweep reproduces them within seed
  variation. The `R1` outputs are in `results/R1/controlled/`.

### Added

* `count_imputed.py` and `results/imputation_audit/`: exact count of the cells that
  median imputation before the fold split touches, per dataset and feature set,
  with the full-data and fold-wise medians of every affected column.
* `regression_sensitivity.py` and `results/overlap/regression/`: the class-level
  regression with confidence intervals and sensitivity analyses (robust and
  clustered standard errors, classes with at least 100 instances, dataset fixed
  effects, leave-one-dataset-out, inverse-variance weighting, ranks, each measure
  in turn).
* `controlled_analysis.py` and `results/controlled/analysis/`: per-level means,
  slopes on seed-averaged conditions and on individual runs, per-seed slopes, the
  overlap × model interaction and the comparison of designs.
* `directional_errors.py` and
  `results/protocol_checks/full_features/directional_errors_cicids2017.csv`: where
  the false negatives go and where the false positives come from, common schema
  against native features, from the released confusion matrices.
* `figures/fig_overlap_controlled.py` gains a third panel (blend against the
  self-blend control).

### Unchanged

The main comparison, the time-block and native-feature protocol checks, the SHAP
profiles, the calibration analysis and the auxiliary analyses were not re-run.
Intervals for the three-seed dataset are now computed over folds with seeds
averaged within each fold (this affects only how the released per-unit metrics are
summarised, not the metrics themselves).

## R1

First revision: common feature schema, seeded re-run with saved predictions,
overlap measures, controlled experiments, protocol checks, SHAP profiles,
calibration.
