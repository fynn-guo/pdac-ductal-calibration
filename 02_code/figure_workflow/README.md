# Workflow Code for Figures 1-5

This directory contains selected analysis scripts documenting the computational workflow supporting Figures 1-5 of the manuscript.

## Scope

The scripts are provided for transparency and method review. They are not a complete raw-data archive and do not include large intermediate objects such as `*.h5ad`, raw count matrices, CellPhoneDB databases, or SCENIC intermediate files.

The current manuscript single-cell analysis is based on public GSA `CRA001160` / BioProject `PRJCA001063` matrices corresponding to PDAC tumor samples `T1-T24` and normal pancreatic samples `N1-N11`. Legacy GEO configuration files from earlier workspace exploration were intentionally excluded from this public package.

## Figure-to-Code Map

- Figure 1: single-cell quality control, integration, clustering, annotation, and marker visualization.
  - `workflow/scripts/scRNA_step1_qc.py`
  - `workflow/scripts/scRNA_step2_scvi.py`
  - `workflow/scripts/scRNA_step3_clustering_markers.py`
  - `workflow/scripts/scRNA_step4_find_markers.py`
  - `workflow/rules/scanpy_qc.smk`
  - `workflow/rules/sc_analysis.smk`
  - `workflow/rules/sc_visualization.smk`

- Figure 2: malignant ductal-state differential programs and supporting single-cell visualization.
  - `workflow/scripts/differential_expression.py`
  - `workflow/rules/sc_analysis.smk`
  - `workflow/rules/sc_visualization.smk`

- Figure 3: transcription-factor and regulatory-program helper analysis.
  - `figure_specific/Fig3/TF_test.py`

- Figure 4: cell-cell communication and cell-type comparison helper analyses.
  - `figure_specific/Fig4/cell_cpdb.py`
  - `figure_specific/Fig4/cellTest.py`

- Figure 5: candidate-gene selection, machine-learning classifier support, and survival plotting.
  - `workflow/scripts/train_ml.py`
  - `workflow/rules/model.smk`
  - `workflow/scripts/survival_analysis.py`
  - `workflow/scripts/survival_plots.py`
  - `workflow/rules/clinical.smk`
  - `workflow/rules/bulk_analysis.smk`

- Figure 6: independent bulk-cohort clinical validation of the PDAC8 score.
  - `../clinical_validation/run_fig6_clinical_validation.R`

## Reproducibility Notes

The Figure 6 script is the most portable component and can retrieve TCGA-PAAD and QCMG/ICGC data through cBioPortal. The Figure 1-5 scripts require the large public scRNA-seq-derived matrices and local intermediate files described in `docs/scRNA_cell_counts_summary.md`.

The PDAC8 bulk-validation score is calculated as the mean of cohort-wise per-gene z-scored expression values for `SPP1`, `B2M`, `CD74`, `IFI44L`, `CXCL6`, `SLCO2A1`, `CXCL11`, and `CXCL10`. It should not be described as the original Random Forest probability.
