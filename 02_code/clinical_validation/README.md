# PDAC8 Clinical Validation

This folder contains the R script used to reproduce the Figure 6 bulk RNA-seq validation of the PDAC8 prognostic score.

## Run

```bash
Rscript run_fig6_clinical_validation.R --outdir=../../03_results/clinical_validation
```

## Inputs

The script retrieves TCGA-PAAD PanCancer Atlas and QCMG/ICGC PDAC RNA-seq data through the cBioPortal public API. It does not require bundled patient-level input files.

## Score Definition

The PDAC8 score is the arithmetic mean of cohort-wise per-gene z-scored expression values for:

`SPP1`, `B2M`, `CD74`, `IFI44L`, `CXCL6`, `SLCO2A1`, `CXCL11`, `CXCL10`.

The score is not the Random Forest probability from the single-cell classifier. The Random Forest model was used for candidate gene prioritization and single-cell state classification only.

## Outputs

The script writes:

- `tables/Fig6_*_cox_models.csv`
- `tables/Fig6_*_cindex.csv`
- `tables/Fig6_dataset_summary.csv`
- Kaplan-Meier PDF panels
- 24-month ROC PDF panels
- calibration PDF panels
- decision-curve PDF panels

## Optional Sensitivity Analysis

A useful future supplement is to compare cohort-wise z-score standardization with TCGA-fixed z-score parameters applied to QCMG/ICGC. This analysis has not been written into the manuscript unless explicitly run and verified.
