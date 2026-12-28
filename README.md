# PDAC8 ductal evolution and calibration

This repository brings together two analyses of pancreatic ductal adenocarcinoma (PDAC). The original study developed the PDAC8 signature. The calibration study examines how single-cell classification, specimen-level contrasts and survival associations compare across cohorts.

## Choose a workflow

| Version | Analysis | Code | Included outputs |
| --- | --- | --- | --- |
| [v0.1.0](README_v0.1.0.md) | Original single-cell workflow and two-cohort PDAC8 validation | [Figures 1–5](02_code/figure_workflow/) and [Figure 6](02_code/clinical_validation/) | [Clinical tables](03_results/tables/clinical_validation/) and [panels](03_results/figures/clinical_validation/) |
| v1.0.0 | Paired ductal analysis, regulatory inference and five-cohort comparison with Moffitt Basal-like | [Calibration scripts](scripts/) | [Cohort estimates](summary_results/moffitt_benchmark_cohorts.csv) and [meta-analysis](summary_results/moffitt_benchmark_meta.csv) |
| [v2.0.0](README_v2.0.0.md) | Adds hierarchical Bayesian analyses of single-cell contrasts, survival and admixture | [Bayesian models](scripts/run_hierarchical_bayesian_calibration.py) and [Figure 7](scripts/make_fig7_bayesian.py) | [Model summaries](summary_results/bayes_master_summary.json) and [tables](summary_results/) |

Each tag points to its original snapshot. The [manuscript](manuscript_PDAC.md), reporting checklists, [data availability statement](DATA_AVAILABILITY.md) and [audit](08_audit/) in the original release describe v0.1.0. Use the [calibration study notes](README_v2.0.0.md) for the later study.

## Running the analyses

The two Figure 6 scripts have the same filename and different inputs.

- **Original two-cohort analysis** retrieves TCGA-PAAD and QCMG data through cBioPortal. From the repository root, run the following command with R, survival and jsonlite installed.

  ```sh
  Rscript 02_code/clinical_validation/run_fig6_clinical_validation.R --outdir=03_results/clinical_validation
  ```

- **Five-cohort calibration** uses [the revised Figure 6 script](scripts/run_fig6_clinical_validation.R) with prepared TCGA and QCMG tables under `out/` and RDS files for GSE71729, GSE57495 and CPTAC under `input/`. See the [cohort inputs](summary_results/bayes_layer2_cohort_inputs.csv) for the estimates used in the Bayesian survival analysis.

The calibration scripts retain their original working-directory assumptions. Before running them, set the paths for your analysis workspace, including `REV` in the Bayesian and Figure 7 scripts. The scripts also depend on external files such as the single-cell matrices, `irm_cfg` for the immune workflow, and sample-level inputs for Bayesian layers 1 and 3. The summary tables alone cannot reproduce the full analysis.

## Licensing

The original project [MIT license](LICENSE) is retained. The bundled [xCell.R](scripts/xCell.R) by Dvir Aran is an unmodified copy from [xCell 1.1.0](https://github.com/dviraran/xCell/blob/20e2919eefd37e15af35f29f4944e30697098a28/R/xCell.R). Its [upstream license](https://github.com/dviraran/xCell/blob/20e2919eefd37e15af35f29f4944e30697098a28/DESCRIPTION) is [GPL-3](LICENSES/GPL-3.0.txt).
