#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reproduce the Upgraded 6-Panel Figure 8 (Panels A–F) Directly From Repository CSVs.
-----------------------------------------------------------------------------------
Run from the repository root:
    python scripts/make_fig8_upgraded.py

Inputs (all under summary_results/):
  - fair_s1_s3_statistical_baselines.csv
  - deconfsurv_loco_leaderboard_v31.csv
  - deconfsurv_loco_leaderboard.csv
  - deconfsurv_loco_by_cohort_v31.csv
  - route1_stage_moderation.csv

Outputs (written to ./reproduced_fig8/ or --out-dir):
  - Figure_8.pdf  (composite 2x3 vector PDF)
  - Figure_8.png  (300 DPI preview PNG)
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
SUMMARY_DIR = REPO_ROOT / "summary_results"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.default": "regular",
    "font.size": 9.8,
    "axes.titlesize": 11.2,
    "axes.titleweight": "normal",
    "axes.labelsize": 10.2,
    "axes.labelcolor": "#334155",
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "xtick.color": "#475569",
    "ytick.color": "#475569",
    "xtick.direction": "out",
    "ytick.direction": "out",
    "text.color": "#1E293B",
    "legend.fontsize": 8.0,
    "legend.frameon": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

BLUE = "#3B6E9C"
TEAL = "#1D7874"
RED = "#C85348"
AMBER = "#C8842B"
PURPLE = "#7463A6"
GREY = "#94A3B8"
GRID = "#E2E8F0"


def build_fig8(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    fair = pd.read_csv(SUMMARY_DIR / "fair_s1_s3_statistical_baselines.csv")
    lb_v31 = pd.read_csv(SUMMARY_DIR / "deconfsurv_loco_leaderboard_v31.csv").set_index("model")
    lb_abl = pd.read_csv(SUMMARY_DIR / "deconfsurv_loco_leaderboard.csv").set_index("model")
    byc_v31 = pd.read_csv(SUMMARY_DIR / "deconfsurv_loco_by_cohort_v31.csv")
    st_mod = pd.read_csv(SUMMARY_DIR / "route1_stage_moderation.csv").set_index("marker")

    fig, axes = plt.subplots(2, 3, figsize=(15.2, 9.6), gridspec_kw={"wspace": 0.34, "hspace": 0.56})
    (axA, axB, axC), (axD, axE, axF) = axes

    scens = [
        ("S1_Confounded_Null_Gauss", "S1\nNull"),
        ("S2_Masked_Neg_Gauss", "S2\nMasked Neg."),
        ("S3_Pos_MyeloidLeak_Fair", "S3 (Fair Adj.)\nMyeloid Leak"),
    ]
    methods = [
        ("Naive_Pooled_Normal", "Naive Pooled", RED),
        ("Paired_Wilcoxon_Fair", "Paired Wilcoxon", AMBER),
        ("IVW_FixedEffect_Fair", "IVW (τ = 0)", GREY),
        ("REML_Meta_KH_Fair", "REML Meta (KH)", BLUE),
        ("LMM_REML_Fair", "REML LMM", PURPLE),
        ("HBMSC_Layer1_Fair", "HB-MSC Layer 1", TEAL),
    ]

    # ── Panel A: Fair S1-S3 RMSE ──
    axA.set_axisbelow(True); axA.grid(axis="y", color=GRID, lw=0.6)
    x = np.arange(len(scens))
    w = 0.135
    for mi, (mk, lbl, col) in enumerate(methods):
        vals = [fair[(fair.scenario == sk) & (fair.method == mk)]["rmse"].iloc[0] for sk, _ in scens]
        pos = x + (mi - 2.5) * w
        axA.bar(pos, vals, width=w * 0.94, color=col, alpha=0.92, label=lbl, zorder=3)
        if mk == "HBMSC_Layer1_Fair":
            for xi, v in zip(pos, vals):
                axA.text(xi, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, color=TEAL)
    axA.set_xticks(x); axA.set_xticklabels([s[1] for s in scens])
    axA.set_ylabel("Root mean squared error (RMSE)")
    axA.set_ylim(0, 0.84)
    axA.set_title("Fair simulation RMSE (1,000 reps/scen.)", loc="left", pad=8)
    axA.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, columnspacing=1.0)

    # ── Panel B: Type I error, sign reversal, power & 95% coverage ──
    axB.set_axisbelow(True); axB.grid(axis="y", color=GRID, lw=0.6)
    metrics_spec = [
        ("S1_Confounded_Null_Gauss", "type1_error", "Type I Error\n(S1 Null)"),
        ("S2_Masked_Neg_Gauss", "sign_reversal", "Sign Reversal\n(S2 Neg.)"),
        ("S2_Masked_Neg_Gauss", "power", "Power\n(S2 Neg.)"),
        ("S3_Pos_MyeloidLeak_Fair", "coverage_95", "95% Coverage\n(S3 Fair)"),
    ]
    x = np.arange(len(metrics_spec))
    for mi, (mk, lbl, col) in enumerate(methods):
        vals = [100.0 * fair[(fair.scenario == sk) & (fair.method == mk)][colk].iloc[0] for sk, colk, _ in metrics_spec]
        pos = x + (mi - 2.5) * w
        axB.bar(pos, vals, width=w * 0.94, color=col, alpha=0.92, label=lbl, zorder=3)
        if mk == "HBMSC_Layer1_Fair":
            for xi, v in zip(pos, vals):
                dy_txt = 4.6 if v < 5 else 1.8
                axB.text(xi + (0.04 if v < 5 else 0.0), v + dy_txt, f"{v:.1f}%" if v < 10 else f"{v:.0f}%",
                         ha="center", va="bottom", fontsize=7.4, color=TEAL)
    axB.axhline(5.0, color="#64748B", lw=0.75, ls=":", zorder=2)
    axB.axhline(95.0, color="#64748B", lw=0.75, ls=":", zorder=2)
    axB.set_xticks(x); axB.set_xticklabels([m[2] for m in metrics_spec], fontsize=8.4)
    axB.set_ylabel("Rate across 1,000 replicates (%)")
    axB.set_ylim(0, 112)
    axB.set_title("Type I error, sign error, power & coverage", loc="left", pad=8)
    axB.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, columnspacing=1.0)

    # ── Panel C: Exploratory Stage-Mix Moderation (K = 4) ──
    axC.set_axisbelow(True); axC.grid(axis="y", color=GRID, lw=0.6)
    stage_pct = {"GSE57495": 0.0, "TCGA": 4.5, "QCMG": 7.3, "CPTAC": 30.7}
    p8_rows = byc_v31[byc_v31.model == "Raw_PDAC8"].set_index("cohort")
    ds_rows = byc_v31[byc_v31.model == "DeconfSurv"].set_index("cohort")
    axC.axhline(1.0, color="#475569", lw=0.9, ls="--", zorder=2)
    xg = np.linspace(-1.0, 33.0, 100)
    eta_med = st_mod.loc["PDAC8", "eta_per_10pct_stage34_med"]
    eta_lo = st_mod.loc["PDAC8", "eta_low"]
    eta_hi = st_mod.loc["PDAC8", "eta_high"]
    anchor_x = 10.6
    anchor_log_hr = np.mean([np.log(p8_rows.loc[c, "HR"]) for c in stage_pct])
    yg_med = np.exp(anchor_log_hr + eta_med * (xg - anchor_x) / 10.0)
    yg_lo = np.exp(anchor_log_hr + eta_lo * (xg - anchor_x) / 10.0)
    yg_hi = np.exp(anchor_log_hr + eta_hi * (xg - anchor_x) / 10.0)
    axC.fill_between(xg, np.minimum(yg_lo, yg_hi), np.maximum(yg_lo, yg_hi), color=BLUE, alpha=0.12, zorder=1,
                     label="Exploratory slope 95% CrI")
    axC.plot(xg, yg_med, color=BLUE, lw=1.4, ls=":", zorder=2)
    for idx_c, (cname, sp) in enumerate(stage_pct.items()):
        r_p8 = p8_rows.loc[cname]
        r_ds = ds_rows.loc[cname]
        p8_lo, p8_hi = np.exp(r_p8.beta - 1.96 * r_p8.se), np.exp(r_p8.beta + 1.96 * r_p8.se)
        ds_lo, ds_hi = np.exp(r_ds.beta - 1.96 * r_ds.se), np.exp(r_ds.beta + 1.96 * r_ds.se)
        axC.errorbar(sp - 0.4, r_p8.HR, yerr=[[r_p8.HR - p8_lo], [p8_hi - r_p8.HR]],
                     fmt="o", color=BLUE, capsize=3, ms=5.5, lw=1.25, zorder=4,
                     label="Raw PDAC8 (η = −0.116, 95% CrI −0.301 to +0.099)" if idx_c == 0 else None)
        axC.errorbar(sp + 0.4, r_ds.HR, yerr=[[r_ds.HR - ds_lo], [ds_hi - r_ds.HR]],
                     fmt="s", color=TEAL, capsize=3, ms=5.5, lw=1.25, zorder=4,
                     label="DeconfSurv LOCO (CPTAC HR = 1.52)" if idx_c == 0 else None)
        hi_top = max(p8_hi, ds_hi)
        dx = -0.5 if cname == "GSE57495" else (0.6 if cname == "TCGA" else 0.0)
        dy = 0.08 if cname == "GSE57495" else 0.04
        axC.text(sp + dx, hi_top + dy, cname, ha="center", va="bottom", fontsize=7.8, color="#334155")
    axC.text(18.5, 2.38, "Exploratory (K = 4)\nP(η < 0) = 0.909\n95% CrI crosses 0",
             fontsize=7.6, color="#475569", ha="center", va="top",
             bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1", lw=0.7))
    axC.set_xlim(-3.0, 35.0); axC.set_ylim(0.72, 2.68)
    axC.set_xlabel("Cohort Stage III/IV proportion (%)")
    axC.set_ylabel("Univariable hazard ratio per SD (95% CI)")
    axC.set_title("Exploratory stage-mix moderation (K = 4)", loc="left", pad=8)
    axC.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=1, fontsize=7.7)

    # ── Panel D: 13-Model Strict 5-Cohort LOCO Leaderboard ──
    axD.set_axisbelow(True); axD.grid(axis="x", color=GRID, lw=0.6)
    lb_all = pd.concat([lb_v31, lb_abl.loc[["Ablation_NoInv", "Ablation_NoOrth"]]])
    order_d = [
        ("Ablation_NoInv", "DeconfSurv (No V-REx)", "#2E8B7E"),
        ("DeconfSurv", "DeconfSurv (Orth. + V-REx)", TEAL),
        ("Ablation_NoOrth", "9-Mod. Ridge-Cox (No Orth.)", "#4E82B4"),
        ("Attention_Surv", "Attention-Surv (A100)", "#5B9BD5"),
        ("ElasticNet_Cox", "ElasticNet-Cox (129g)", BLUE),
        ("Lasso_Cox", "Lasso-Cox (129g)", "#7AAAD4"),
        ("Moffitt_Basal", "Moffitt Basal-like", RED),
        ("PurIST", "PurIST (Clinical Ref.)", PURPLE),
        ("Deconf_PDAC8_Only", "Deconf-PDAC8 Only", "#5EA99B"),
        ("DeepSurv_Tuned", "DeepSurv-Tuned (A100)", AMBER),
        ("GBoost_Cox", "GBoost-Cox (Trees)", "#A67C52"),
        ("ResNet_Surv", "ResNet-Surv (A100)", "#B86B52"),
        ("Raw_PDAC8", "Raw PDAC8", GREY),
    ]
    y = np.arange(len(order_d))
    means = [lb_all.loc[m, "mean_C_index"] for m, _, _ in order_d]
    mins = [lb_all.loc[m, "min_C_index"] for m, _, _ in order_d]
    sigs = [int(lb_all.loc[m, "sig_cohorts_of_5"]) for m, _, _ in order_d]
    cols = [c for _, _, c in order_d]
    axD.axvline(0.60, color=TEAL, lw=0.9, ls=":", alpha=0.85, zorder=2)
    axD.axvline(0.50, color="#475569", lw=0.8, ls="--", zorder=2)
    axD.barh(y, means, height=0.68, color=cols, alpha=0.90, zorder=3)
    axD.scatter(mins, y, color="white", edgecolor="#1E293B", s=22, zorder=5, lw=0.85, label="Worst-cohort min C-index")
    for yi, mv, sv in zip(y, means, sigs):
        axD.text(mv + 0.004, yi, f"{mv:.3f} ({sv}/5)", va="center", ha="left", fontsize=7.2, color="#1E293B")
    axD.set_yticks(y); axD.set_yticklabels([lbl for _, lbl, _ in order_d], fontsize=8.0)
    axD.invert_yaxis()
    axD.set_xlim(0.43, 0.745)
    axD.set_xlabel("5-cohort LOCO Harrell's C-index (mean bar; min dot)")
    axD.set_title("Strict 5-cohort LOCO benchmark & ablations", loc="left", pad=8)
    axD.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)

    # ── Panel E: Per-Cohort LOCO Transfer & CPTAC Rescue ──
    axE.set_axisbelow(True); axE.grid(axis="y", color=GRID, lw=0.6)
    cohorts = ["TCGA", "QCMG", "GSE71729", "GSE57495", "CPTAC"]
    x = np.arange(len(cohorts))
    w_e = 0.19
    comp_e = [
        ("Raw_PDAC8", "Raw PDAC8", GREY),
        ("Deconf_PDAC8_Only", "Deconf-PDAC8", AMBER),
        ("Moffitt_Basal", "Moffitt Basal-like", RED),
        ("DeconfSurv", "DeconfSurv", TEAL),
    ]
    axE.axhline(0.60, color=TEAL, lw=0.9, ls=":", alpha=0.8, zorder=2)
    axE.axhline(0.50, color="#475569", lw=0.8, ls="--", zorder=2)
    for ci, (mk, lbl, col) in enumerate(comp_e):
        sub_m = byc_v31[byc_v31.model == mk].set_index("cohort")
        vals = [sub_m.loc[c, "C_index"] for c in cohorts]
        pos = x + (ci - 1.5) * w_e
        axE.bar(pos, vals, width=w_e * 0.94, color=col, alpha=0.92, label=lbl, zorder=3)
        if mk == "DeconfSurv":
            for xi, v in zip(pos, vals):
                axE.text(xi, v + 0.008, f"{v:.2f}", ha="center", va="bottom", fontsize=7.4, color=TEAL)
    axE.set_xticks(x); axE.set_xticklabels(cohorts, fontsize=8.6)
    axE.set_ylim(0.45, 0.75)
    axE.set_ylabel("Held-out cohort Harrell's C-index")
    axE.set_title("Per-cohort LOCO transfer & CPTAC rescue", loc="left", pad=8)
    axE.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)

    # ── Panel F: Independent Ablation Ladder ──
    axF.set_axisbelow(True); axF.grid(axis="x", color=GRID, lw=0.6)
    ladder = [
        ("Raw_PDAC8", "Raw PDAC8\n(baseline panel)", GREY),
        ("Deconf_PDAC8_Only", "+ PDAC8 orth.\n(8 genes deconf.)", AMBER),
        ("Ablation_NoOrth", "9-Mod. Ridge-Cox\n(rank encoding only)", BLUE),
        ("Ablation_NoInv", "+ Orthogonalization\n(No V-REx penalty)", "#2E8B7E"),
        ("DeconfSurv", "+ V-REx penalty\n(Full DeconfSurv)", TEAL),
    ]
    y = np.arange(len(ladder))
    h_b = 0.34
    mean_v = [lb_all.loc[m, "mean_C_index"] for m, _, _ in ladder]
    min_v = [lb_all.loc[m, "min_C_index"] for m, _, _ in ladder]
    cptac_v = [lb_all.loc[m, "CPTAC_C"] for m, _, _ in ladder]
    axF.axvline(0.60, color=TEAL, lw=0.9, ls=":", alpha=0.85, zorder=2)
    axF.barh(y - h_b / 2, mean_v, height=h_b, color=TEAL, alpha=0.90, label="Mean LOCO C-index", zorder=3)
    axF.barh(y + h_b / 2, min_v, height=h_b, color=BLUE, alpha=0.78, label="Worst-cohort min C-index", zorder=3)
    axF.scatter(cptac_v, y, color=RED, edgecolor="white", s=34, lw=0.7, zorder=5, label="CPTAC held-out C-index")
    for yi, mv, mn, cv in zip(y, mean_v, min_v, cptac_v):
        dx_m = 0.009 if abs(cv - mv) < 0.012 else 0.004
        dx_n = 0.009 if abs(cv - mn) < 0.012 else 0.004
        axF.text(mv + dx_m, yi - h_b / 2, f"{mv:.3f}", va="center", ha="left", fontsize=7.3, color="#1E293B")
        axF.text(mn + dx_n, yi + h_b / 2, f"{mn:.3f}", va="center", ha="left", fontsize=7.3, color="#334155")
    axF.set_yticks(y); axF.set_yticklabels([lbl for _, lbl, _ in ladder], fontsize=8.0)
    axF.invert_yaxis()
    axF.set_xlim(0.45, 0.705)
    axF.set_xlabel("Held-out Harrell's C-index across 5 LOCO folds")
    axF.set_title("Independent ablation: modules, orth. & V-REx", loc="left", pad=8)
    axF.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.6)

    for ax, letter in zip([axA, axB, axC, axD, axE, axF], ["A", "B", "C", "D", "E", "F"]):
        ax.text(-0.18, 1.12, letter, transform=ax.transAxes, fontsize=16, fontweight="normal",
                color="#0F172A", va="top", ha="left")

    out_pdf = out_dir / "Figure_8.pdf"
    out_png = out_dir / "Figure_8.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.14, facecolor="white")
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.14, facecolor="white")
    plt.close(fig)
    print(f"Reproduced Figure 8 -> {out_pdf} and {out_png}")


def main():
    parser = argparse.ArgumentParser(description="Reproduce upgraded 6-panel Figure 8 from repository CSVs.")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "reproduced_fig8", help="Output directory")
    args = parser.parse_args()
    build_fig8(args.out_dir)


if __name__ == "__main__":
    main()
