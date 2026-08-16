# PDAC8-DuctalEvolution v0.1.0

This release is the manuscript-supporting code and derived-results package for the PDAC8-DuctalEvolution study.

## Contents

- Selected workflow scripts supporting Figures 1-5.
- Portable Figure 6 clinical validation script using cBioPortal-accessed TCGA-PAAD and QCMG/ICGC cohorts.
- Derived Figure 6 Cox, C-index, Kaplan-Meier, time-dependent ROC, calibration, and decision-curve outputs.
- Data availability documentation, reporting checklists, and derived figure outputs.

## Data Sources

- Single-cell RNA-seq: GSA `CRA001160`, BioProject `PRJCA001063`.
- Bulk validation: TCGA-PAAD PanCancer Atlas and QCMG/ICGC PDAC RNA-seq cohorts accessed through cBioPortal.

## Boundary

Large matrices, raw public-database downloads, and private local intermediate files are not redistributed in this repository. The PDAC8 clinical validation score is a cohort-wise z-score prognostic score and should not be described as a fixed-scale clinical assay or the original Random Forest probability.
