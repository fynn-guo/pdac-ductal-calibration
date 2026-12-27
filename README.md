# pdac-ductal-calibration (`v1.0.0`)

Reproducible analysis scripts and aggregate summary tables for:

> **Paired Multi-Cohort Calibration Dissociates Single-Cell Ductal Classification from Clinical Prognosis and Myeloid Admixture in Pancreatic Cancer**  
> Raoqiong Wang†, Mengnan Liu†, Wei Meng†, Linshen Mao, Xiaolin Lai, Houping Xu*, Xuefei Guo*, Chunxiang Zhang*

## Key Analyses Included
1. **Single-cell QC, Scrublet doublet screening, and strict epithelial gating (`26,608` cells)** — `scripts/qc.py`, `scripts/state.py`, `scripts/cnv.py`
2. **Full-atlas pySCENIC (`26,608` cells × `14,351` genes; `227` verified regulons) & ChIP-Atlas `FOSL1` binding overlap (`115/133`, OR = `2.63`, $P = 1.87 \times 10^{-5}$)** — `scripts/scenic.sh`, `scripts/post_full.py`, `summary_results/full_regulons*.csv`
3. **Bulk immune deconvolution (ssGSEA, xCell, ESTIMATE, TIDE), CPTAC proteomics, and spatial GSM8641003 audit** — `scripts/bulk.py`, `scripts/immune.R`, `scripts/xCell.R`, `scripts/protein.py`
4. **Specimen-grouped 5-fold ML & zero-retraining GSE155698 external transfer** — `scripts/model.py`, `scripts/external.py`
5. **Five-cohort survival benchmark (`n = 595`; `PDAC8` vs. `Moffitt Basal-like`), REML Knapp–Hartung meta-analysis, incremental LRT, and warning-free continuous HARE 24-month calibration** — `scripts/run_fig6_clinical_validation.R`, `scripts/run_moffitt_benchmark_and_fix_cal.R`, `summary_results/moffitt_*.csv`
6. **Publication figure generation** — `scripts/figures.py`, `scripts/update_fig3_fig6.py`

## Public Data Sources
- Single-cell discovery atlas: CRA001160 (Genome Sequence Archive)
- Single-cell external validation: GSE155698 (NCBI GEO)
- Spatial transcriptomics: GSE282302 / GSM8641003 (NCBI GEO)
- Bulk clinical survival & proteomics: TCGA-PAAD, QCMG, CPTAC-PDAC (cBioPortal / pdacR), GSE71729, GSE57495 (NCBI GEO)
- Transcription factor binding: ChIP-Atlas 3.0 (`FOSL1`, ±10 kb)
