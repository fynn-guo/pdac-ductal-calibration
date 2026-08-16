# Figure and panel audit

Audit date: 2026-08-16

## Verified files

The following PDFs are present both in the project root and in `07_submission/latest/figures/`:

- `Figure1.pdf` through `Figure6.pdf`
- `SFigure1.pdf` through `SFigure5.pdf`

The root and `07_submission/latest/figures/` copies should still be checksummed again immediately before submission.

## Findings requiring action

1. `Figure6.pdf` is now present in the project root and `07_submission/latest/figures/`. It is a single-page 2×4 composite assembled in the order A–D (TCGA-PAAD) and E–H (QCMG/ICGC). The Cox panels were redrawn from the versioned `Fig6_*cox_models.csv` outputs; rerun the final pipeline and compare the resulting panel values before submission.
2. `Figure1.pdf` contains panels A–F, while an older Results sentence referred to Figure 1G–H. The manuscript was corrected to Figure 1E–F.
3. `Figure3.pdf` contains panels A–F, while an older Results sentence referred to Figure 3G. The manuscript was corrected to Figure 3F.
4. `Figure5.pdf` panel D contains the internal title “ROC Curve: Early Detection of EMT-like Ductal cells”. The manuscript wording now treats this as computational ductal-state classification; the source figure must be regenerated with a non-clinical label before submission.
5. The Supplementary Figure PDFs contain S1 A–D, S2 A–E, S3 A–F, S4 A–I, and S5 A–F. Legends were generated to match these observed panels.
