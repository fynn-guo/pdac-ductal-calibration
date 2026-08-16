# Analysis Code

This directory contains the code assets intended for public manuscript reproducibility.

## Clinical Validation

`clinical_validation/run_fig6_clinical_validation.R` reruns the TCGA-PAAD and QCMG/ICGC bulk validation of the PDAC8 score.

```bash
Rscript 02_code/clinical_validation/run_fig6_clinical_validation.R --outdir=03_results/clinical_validation
```

The script:

- retrieves expression and clinical data from cBioPortal;
- computes the predefined PDAC8 score as the mean of cohort-wise per-gene z-scored expression values for the eight panel genes;
- fits univariable and multivariable Cox models;
- writes C-index, 24-month ROC, calibration, and decision-curve outputs.

The PDAC8 score is not the Random Forest probability from the single-cell classifier. Random Forest was used for candidate feature prioritization and cell-state classification only.

## Figure Workflow

Selected scripts supporting Figures 1-5 are provided in `figure_workflow/`.
