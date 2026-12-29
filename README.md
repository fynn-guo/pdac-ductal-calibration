# HB-MSC v3.2.0

Hierarchical Bayesian multi-scale calibration for single-cell biomarker studies. This software separates specimen weighting, cohort-level survival prediction and tissue composition. A matched survival benchmark evaluates added predictive value.

The authoritative input and output files are listed in SHA256SUMS. Run the commands below from the directory containing this README. The release ZIP and the manuscript code supplement contain the same analysis files. Cite the software using CITATION.cff. The software authors follow the package metadata. See RELEASE_NOTES_v3.2.0.md for changes.

Project code is covered by the MIT license. Study summaries retain their source terms. The historical xCell implementation in the Git repository retains its GPL-3.0 license. No individual survival records, raw expression matrices or cell barcodes are included in this release.

## Result map

| Manuscript | Files |
|---|---|
| Figures 1–3, S2, S7 and Tables 2, S3 | panels.py, results/simulation.csv, results/reference_size.csv |
| Figures 4, S1, S3, S4 and Table 3 | results/specimens.csv, summary_results/bayes_layer1_tumor_shrinkage.csv, all_sample.csv, strict_sample.csv |
| Figure 5 and Table S4 | results/regulons.csv, results/external_precision.csv, summary_results/cv.csv |
| Figures 6–7, S5–S6 and Tables 1, 4, S5 | results/meta.csv, predictive.csv, stage.csv, bulk.csv, summary_results/bayes_layer3_models.csv, Table1_wide.csv |
| Figures 8, S8 and Tables 5, S6 | results/loco_recheck.csv, auc.csv, paired_fixed_oof.csv, tuning.csv, neural_tuning.csv |

Use the top-level analysis scripts and results directory for this version. Legacy scripts, the original manuscript and earlier tables visible in the repository are historical material. They are excluded from the release bundle. The audit fields log10_BF_hier_vs_pool and P_HR_gt_MCID refer respectively to heterogeneity against a common paired effect and an illustrative HR threshold.

## Quick start

From this directory, create a fresh virtual environment. Use Python 3.8 with the tested versions in environment.txt, or compatible versions. Install PyTorch for the local CPU if necessary. The core models require only the dependencies in pyproject.toml. The simulations and extended tests also use torch. For the tested environment, install the pinned packages in environment.txt together with setuptools and wheel.

    python -m pip install -r requirements.txt
    python -m pip install .
    python -m unittest discover -s tests -v
    hbmsc demo
    python example.py

The demo uses published specimen labels and cohort summaries. Expect a Layer 1 posterior median near −0.226 and log10 BF near 4.12. The example adds synthetic Layer 3 and survival inputs. The historical MCID field name denotes a user-defined HR threshold. It has no established clinical interpretation.

## Reproduce results without external files

Run these in a working copy. Scripts overwrite derived results in results/. Use CPU for the closest match to the revision. Different random-number libraries or hardware may change simulation summaries.

    python audits.py
    python external_precision.py
    python simulation.py
    python stress.py
    python panels.py plots

The first command reconstructs contrasts from all_sample and strict_sample, repeats tumour deletions and cohort checks, refits stage sensitivity models and controls FDR in the external summary. The external precision script resamples tumour and adjacent units separately and omits each of the three controls. Simulation runs 12 settings with an extra matched adjustment arm on the same S3 replicates. Stress runs six additional settings. Panels uses included aggregate results for all figures. Panel 7 uses archived posterior R² intervals. The reimplementation in bulk.py returns medians with independent Monte Carlo draws. Use Arial or substitute an available sans-serif typeface. Script outputs are separate PDF, SVG and TIFF files.

### Reproduce upgraded Figure 8 & fair classical baselines

To reproduce the 1,000-replicate fair S1–S3 classical statistical baseline table (`summary_results/fair_s1_s3_statistical_baselines.csv`, giving all paired/hierarchical methods identical leakage-adjusted contrasts in S3) and the 6-panel composite Figure 8 (`Figure_8.pdf` and `Figure_8.png`):

    python scripts/run_fair_baselines_sim.py
    python scripts/make_fig8_upgraded.py --out-dir reproduced_fig8

## Refit patient models from prepared inputs

Start with an empty private work directory. Do not package work or input. HB_INPUT must point to the local study exports described below. Run the following from this folder.

    export HB_INPUT=/path/to/inputs
    export HB_WORK=/path/to/private/work
    mkdir -p "$HB_WORK"
    Rscript cohorts.R "$HB_INPUT" "$HB_WORK"
    Rscript coefficients.R "$HB_WORK"
    Rscript ranks.R "$HB_INPUT" "$HB_WORK"
    python features.py
    python bulk.py
    python classical.py
    python deep.py
    python evaluate.py

The R scripts require base R and survival. They assemble the two fixed scores, check Efron univariable Cox fits against the frozen cohort estimates and compute average ranks on 12,188 common symbols. The patient model scripts use Breslow losses. The supplementary benchmark used 60 epochs, four hyperparameter candidates per neural family and five final initialisations. The old A100 leaderboard is not an input. The file prefix evo_a100 in deep.py is retained for compatibility. The revised results were computed on CPU.

Required exports under HB_INPUT follow the original study layout.

* TCGA.tsv.gz and QCMG.tsv.gz contain genes by sample with a first column of unique symbols. Study IDs are paad_tcga_pan_can_atlas_2018 and paad_qcmg_uq_2016. Under out/ provide TCGA_patient_master.csv and QCMG_patient_master.csv with patientId, sampleId, event, time_months, stage, grade and PDAC8_z. Also provide the matching cohort_expr_panel.csv files with sampleId and eight genes. The fixed panel uses log2(1+expression) for linear TCGA values and the provided log scale for QCMG.
* Under input/ provide Moffitt_GEO_array.rds (GSE71729), Chen_GEO_array.rds (GSE57495) and CPTAC_exp.rds in the pdacR layout with ex, sampInfo and featInfo. See cohorts.R for exact clinical fields and inclusion logic. Probe duplicates are averaged by symbol. The fixed score and machine-learning gene intersection have different availability rules.
* For bulk.py supply TCGA_xcell.csv and QCMG_xcell.csv with sample IDs in the first column and Macrophages, and TCGA_estimate.csv and QCMG_estimate.csv with sample and immune. These are derived xCell and ESTIMATE exports.
* Clinical endpoints and expression are aligned by identifier. For each patient features.py divides midranks by 12,188 and averages available genes in the named modules. The seven-pair PurIST adaptation omits C16orf74 versus DDC. The coefficient source is Rashid et al. (doi 10.1158/1078-0432.CCR-19-1467) and the published pair table at https://patents.google.com/patent/US20220170109A1/en. It is a modified score.

## Scope and provenance

The release archive starts at specimen summaries, frozen regulatory contrasts and prepared bulk exports. Project ductal labels, primary cell matrices, xCell reference data, raw sequencing, pySCENIC resources and public portal harmonisation caches are not packaged. It does not recreate the legacy annotation atlas from reads. Additional source scripts for the archived single-cell procedures are under upstream/ and require their original external inputs. The original tumour sampling units come from CRA001160. GSE155698 uses 16 tumour and 3 adjacent units after combining 11A and 11B. Distinguish tumour-versus-adjacent contrasts from cell-state labels.

Tables S3–S6 are compact views. Full numerical files include results/simulation.csv, reference_size.csv, specimens.csv, stage.csv, regulons.csv, meta.csv, predictive.csv, bulk.csv, loco_recheck.csv, paired_fixed_oof.csv, auc.csv and tuning.csv. Confidence limits for paired C-index differences condition on fixed predictions. The labels full, noInv and noOrth indicate the residualised model, removal of the risk variance penalty and removal of residualisation. ridge9 and ridge12 use programme scores alone or with the three composition proxies. The two eight-gene models differ only in residualisation.

These are secondary research analyses. Neither treatment selection nor a locked patient risk calculator is supported.
