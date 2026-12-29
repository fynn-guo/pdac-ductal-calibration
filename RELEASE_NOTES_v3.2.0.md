# HB-MSC v3.2.0

This version evaluates how specimen weighting, shared calibration uncertainty and cohort composition affect interpretation of PDAC biomarkers.

- Compare pooling with matched paired estimators, random effects, mixed REML and hierarchical partial pooling. Evaluate 12 simulation settings and six additional reference-size settings.
- Propagate the uncertainty of an independently estimated slope through a shared covariance term. This extension was evaluated in simulations.
- Audit 19 tumour deletions, external tissue classification, all 227 regulatory contrasts and cohort-stage denominators.
- Compare 16 predictors in five held-out cohorts. Use tied risk sets and 2,000 paired resamples conditional on fitted predictions. Mean concordance was 0.63684 for DeconfSurv and 0.63520 for the nine-module ridge model. The interval for their difference includes zero.
- Provide tests, an installed example, figure scripts and aggregate outputs. The clinical refit requires separate study exports. Raw human data and private training caches are excluded.

The README maps current outputs to the figures and tables. Older benchmarks and scripts are retained in Git history. Use the v3.2.0 results for the revised analysis.
