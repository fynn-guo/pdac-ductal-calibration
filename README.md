# `hbmsc` (`v3.0.0`) — HB-MSC & DeconfSurv

Reusable, deterministic, exact-quadrature Python package, CLI, survival machine-learning engine (`DeconfSurv`), and PDAC multi-omics benchmark for:

> **HB-MSC and DeconfSurv: Hierarchical Bayesian Calibration and Orthogonalized Survival Machine Learning Rescue Single-Cell-to-Clinical Translation**  
> Raoqiong Wang†, Mengnan Liu†, Wei Meng†, Linshen Mao, Xiaolin Lai, Houping Xu*, Xuefei Guo*, Chunxiang Zhang*

## Quick Install & Tests

```bash
pip install .
python -m unittest discover -s tests -v
hbmsc demo
```

## Key Capabilities
1. **HB-MSC Layer 1–3 Exact Bayesian Auditing (`hbmsc.core`)**:
   - Single-cell hierarchical partial pooling ($\log_{10}\mathrm{BF}_{\text{hier/pool}} = +4.12$, $\mathrm{ICC} = 0.870$, 3-scenario simulation RMSE −32%–33%, 0% sign reversal).
   - Multi-cohort Bayesian survival meta-analysis, paired superiority ($P = 0.977, \mathrm{BF} = 43.3$), MCID exceedance, 10/10 LOCO predictive checks, and Stage III/IV moderation.
   - Exact Rank-INT Zellner–Siow Bayes-factor confounding decomposition ($\log_{10}\mathrm{BF}_{21} = +15.20$ TCGA, $+5.05$ QCMG).
2. **`DeconfSurv` Orthogonalized Survival Machine Learning (`hbmsc.DeconfSurv`)**:
   - Single-sample percentile-rank biological encoding + training-only compositional orthogonalization + cohort-stratified V-REx invariant Cox optimization with nested inner-LOCO tuning.
   - **Strict 5-Cohort LOCO SOTA ($n = 595$, 374 deaths)**: Mean C-index **`0.637`** (ONLY model > `0.60` and $P < 0.05$ across all `5/5` cohorts; MCID `97.1%`), outperforming Raw PDAC8 (`0.550`), GBoost-Cox (`0.569`), PyTorch DeepSurv (`0.587`), PurIST (`0.595`), Moffitt Basal-like (`0.616`), Lasso-Cox (`0.622`), and ElasticNet-Cox (`0.624`), while orthogonalizing PDAC8 alone rescues CPTAC from `HR = 1.01` to `1.42`.
