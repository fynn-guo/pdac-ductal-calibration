# `hbmsc` (`v2.1.0`) — Hierarchical Bayesian Multi-Scale Calibration Protocol

Reusable, deterministic, exact-quadrature Python package, CLI, and PDAC multi-omics benchmark for:

> **HB-MSC: A Hierarchical Bayesian Multi-Scale Calibration Protocol Dissociating Single-Cell Classification from Clinical Prognosis and Myeloid Admixture**  
> Raoqiong Wang†, Mengnan Liu†, Wei Meng†, Linshen Mao, Xiaolin Lai, Houping Xu*, Xuefei Guo*, Chunxiang Zhang*

## Quick Install & Usage

```bash
pip install .
python -m unittest discover -s tests -v
hbmsc demo
```

### Run on Your Own Multi-Omics Dataset (Any Cancer or Disease)
```bash
# Layer 1: Single-cell hierarchical partial pooling (CSV columns: delta, n1, n2)
hbmsc layer1 --csv paired_specimens.csv --prior hn_0.5

# Layer 2: Multi-cohort Bayesian survival meta-analysis + MCID + LOCO check (CSV columns: cohort, beta, se)
hbmsc layer2 --csv cohorts.csv --mcid-hr 1.25 --prior hn_0.5

# Layer 3: Exact Rank-INT Zellner-Siow Bayes-factor confounding attribution (CSV columns: signature, intrinsic, confounder)
hbmsc layer3 --csv bulk_cohort.csv
```

## Protocol Architecture
- **Layer 1 (`hbmsc.fit_layer1_partial_pooling`)**: Exact 2D quadrature Normal–Normal hierarchical partial pooling ($\log_{10}\mathrm{BF}_{\text{hier/pool}}$, ICC, shrinkage weights $B_j$) resolving single-cell Simpson's paradox.
- **Layer 2 (`hbmsc.fit_layer2_survival_meta`, `hbmsc.run_layer2_loco_ppc`)**: Exact 1D quadrature Bayesian random-effects survival meta-analysis, paired superiority, MCID exceedance $P(\mathrm{HR} > \delta)$, future-cohort predictive intervals, and leave-one-cohort-out (LOCO) predictive checks.
- **Layer 3 (`hbmsc.fit_layer3_jzs_attribution`)**: Exact outlier-robust Rank-INT Zellner–Siow Cauchy-$g$ Bayes factors ($\log_{10}\mathrm{BF}_{21}$) and Gelman Bayesian $R^2$ confounding decomposition.

## Repository Contents
- `hbmsc/` — Installable Python package & CLI (`core.py`, `cli.py`)
- `tests/test_hbmsc.py` — Automated unit & PDAC regression tests (4/4 passing in < 0.3 s)
- `scripts/` — Full PDAC multi-omics benchmark scripts (QC, Scrublet, full-atlas 26,608-cell pySCENIC, CellPhoneDB, 5-cohort Moffitt survival & HARE calibration, Figures 1–7)
- `summary_results/` — Verified aggregate CSVs & JSON summaries
