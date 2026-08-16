# Data Availability

This project uses public, de-identified transcriptomic and clinical datasets.

## Single-cell RNA-seq

- Repository: Genome Sequence Archive (GSA), China National Center for Bioinformation.
- Accession: `CRA001160`.
- BioProject: `PRJCA001063`.
- Original study: Peng J, Sun BF, Chen CY, et al. Single-cell RNA-seq highlights intra-tumoral heterogeneity and malignant progression in pancreatic ductal adenocarcinoma. Cell Research. 2019;29:725-738. doi:10.1038/s41422-019-0195-y.
- Samples analyzed in this project: PDAC tumor samples `T1-T24` and normal pancreatic samples `N1-N11`.
- Project matrix note: the current project imported 96,063 cells and retained 80,671 cells after quality-control filtering. The original publication reported 57,530 cells; manuscript cell counts refer to the reprocessed project matrices.

## Bulk RNA-seq and Clinical Validation

- TCGA-PAAD PanCancer Atlas cohort: accessed through cBioPortal.
- QCMG/ICGC PDAC RNA-seq cohort: accessed through cBioPortal.
- The clinical validation script retrieves the required gene-level expression and clinical metadata from the cBioPortal public API.

## Code Availability

- Public repository: https://github.com/fynn-guo/PDAC8-DuctalEvolution
- Figure 1-5 workflow scripts: `02_code/figure_workflow/`
- Figure 6 clinical validation script: `02_code/clinical_validation/run_fig6_clinical_validation.R`
- Derived Figure 6 outputs and summary tables: `03_results/clinical_validation/`

The repository is intended to provide versioned analysis code and non-identifiable derived outputs for manuscript review. A GitHub release should be cited in the final manuscript after release creation; if a Zenodo DOI is minted for the release, the DOI should replace or supplement the GitHub URL in the final Data Availability statement.

## Data Not Redistributed Here

Large matrices and raw public database downloads are not committed to this repository:

- `*.h5ad`
- `*.rds`
- `*.rda`
- `01_data/raw/`
- patient-level analysis caches unless explicitly approved for release

These files should be regenerated from the public accessioned resources or stored in a controlled archive if required by the journal.

## Derived Results Included

The repository may include derived, non-identifiable summary outputs, including:

- Cox regression summary tables;
- C-index summary tables;
- dataset-level sample/event summary tables;
- selected analysis scripts supporting Figures 1-6;
- reporting checklists;
- figure panels generated from public data.

## Historical Configuration Note

Legacy GEO exploration files are not used as the current single-cell source for this manuscript. The current single-cell analysis is based on GSA `CRA001160` / BioProject `PRJCA001063`.
