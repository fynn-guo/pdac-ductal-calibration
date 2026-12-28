# pdac-ductal-calibration (`v2.0.0`)

Reproducible analysis scripts, exact three-layer Hierarchical Bayesian calibration engine, and verified summary tables for:

> **Hierarchical Bayesian Multi-Scale Calibration Dissociates Single-Cell Ductal Classification from Clinical Prognosis and Myeloid Admixture in Pancreatic Cancer**  
> Raoqiong Wang†, Mengnan Liu†, Wei Meng†, Linshen Mao, Xiaolin Lai, Houping Xu*, Xuefei Guo*, Chunxiang Zhang*

## Key Modules Included
1. **Single-cell QC, Scrublet screening, and strict epithelial gating (`26,608` cells)** — `scripts/qc.py`, `scripts/state.py`, `scripts/cnv.py`
2. **Full-atlas pySCENIC (`26,608` cells × `14,351` genes; `227` verified regulons) & ChIP-Atlas `FOSL1` binding (`115/133`, OR = `2.63`, $P = 1.87 \times 10^{-5}$)** — `scripts/scenic.sh`, `scripts/post_full.py`
3. **Bulk immune deconvolution (ssGSEA, xCell, ESTIMATE, TIDE), CPTAC proteomics, and spatial GSM8641003 audit** — `scripts/bulk.py`, `scripts/immune.R`, `scripts/xCell.R`, `scripts/protein.py`
4. **Specimen-grouped 5-fold ML & zero-retraining GSE155698 transfer** — `scripts/model.py`, `scripts/external.py`
5. **Five-cohort survival benchmark (`n = 595`; `PDAC8` vs. `Moffitt Basal-like`) & warning-free continuous HARE 24-month calibration** — `scripts/run_fig6_clinical_validation.R`, `scripts/run_moffitt_benchmark_and_fix_cal.R`
6. **Three-Layer Hierarchical Bayesian Multi-Scale Calibration Engine (`v2.0.0`)** — `scripts/run_hierarchical_bayesian_calibration.py`, `scripts/make_fig7_bayesian.py`:
   - Layer 1: Single-cell hierarchical partial pooling ($\log_{10}\mathrm{BF}_{\text{hier/pool}} = +4.12$, $\mathrm{ICC} = 0.870$, $P(\mu < 0) = 0.985$)
   - Layer 2: Five-cohort Bayesian random-effects survival meta-analysis, paired superiority ($P = 0.977, \mathrm{BF} = 43.3$), MCID exceedance ($95.0\%$ vs. $46.7\%$ at $\mathrm{HR} > 1.25$), and 10/10 LOCO posterior predictive calibration
   - Layer 3: Exact outlier-robust Rank-INT JZS Bayes factors ($\log_{10}\mathrm{BF}_{21} = +15.20$ TCGA, $+5.05$ QCMG) and Gelman Bayesian $R^2$ decomposition
