# PDAC8-DuctalEvolution

Reproducible analysis package for the manuscript:

**A single-cell-defined molecular signature captures malignant ductal evolution and predicts prognosis in pancreatic ductal adenocarcinoma**

## Repository Scope

This repository is intended for code and derived results that support the submitted manuscript. It contains:

- manuscript source and reporting checklists;
- selected workflow scripts supporting Figures 1-5;
- clinical validation code for the PDAC8 score;
- derived clinical-validation summary tables;
- figure panels and audit notes used for submission assembly.

Large single-cell matrices (`*.h5ad`, `*.rds`, `*.rda`) and raw public database downloads are not redistributed in this repository. They should be obtained from the public accessioned resources listed in `DATA_AVAILABILITY.md`.

## Data Sources

- Single-cell RNA-seq: GSA accession `CRA001160`, BioProject `PRJCA001063`.
- Bulk clinical validation: TCGA-PAAD PanCancer Atlas and QCMG/ICGC PDAC RNA-seq cohorts accessed through cBioPortal.
- Legacy GEO exploration files are not used as the current single-cell input for this manuscript.

## Main Reproducible Analysis

Selected single-cell, regulatory, cell-communication, and machine-learning workflow scripts supporting Figures 1-5 are provided under:

```text
02_code/figure_workflow/
```

The cross-cohort clinical validation of the PDAC8 score for Figure 6 can be rerun with:

```bash
Rscript 02_code/clinical_validation/run_fig6_clinical_validation.R --outdir=03_results/clinical_validation
```

The script retrieves expression and clinical data from cBioPortal, calculates the predefined PDAC8 score as the mean of cohort-wise per-gene z-scored expression values for `SPP1`, `B2M`, `CD74`, `IFI44L`, `CXCL6`, `SLCO2A1`, `CXCL11`, and `CXCL10`, and writes Cox models, C-index tables, Kaplan-Meier plots, 24-month ROC plots, calibration plots, and decision-curve plots.

The Figure 1-5 workflow code is provided for transparency and method review. Full reruns require large public scRNA-seq-derived matrices and local intermediate files that are not redistributed in this GitHub repository.

## Current Validation Summary

- TCGA-PAAD: `n = 176`, events `= 92`; adjusted HR for PDAC8 score `= 1.28`, 95% CI `1.06-1.56`, `P = 0.012`; C-index `0.584` for score-only and `0.635` for the combined model.
- QCMG/ICGC: `n = 96`, events `= 64`; adjusted HR `= 1.43`, 95% CI `1.09-1.87`, `P = 0.0091`; C-index `0.605` for score-only and `0.621` for the combined model.

CA19-9 was not available in these public cohorts; comparisons are therefore against stage-only, clinical-only, score-only, and combined models.
