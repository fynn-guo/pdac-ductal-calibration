#!/Users/fenn/anaconda3/bin/python
# -*- coding: utf-8 -*-
"""
Generate Publication-Grade 4-Panel Supplementary Figure S8:
  (A) 12,000-rep A100 CUDA Phase-Transition Stress Curve (Rare-cell concentration & cohort size J)
  (B) Heavy-Tail Student-t3 Robustness (S1-S5: 5,000 reps)
  (C) External Single-Cell GSE155698 (6,792 epithelial cells) 227-Regulon Cross-Cohort Replication
  (D) Core Regulon Specimen-Level Replication AUCs in GSE155698 (16 Tumor vs 3 Adjacent Units)
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import fitz
from PIL import Image, ImageDraw, ImageFont

REV = Path("/Users/fenn/Documents/博士后/清华大学自动化系/ML/PDAC/PDAC_Biomarker_Project_2026/Revision_2026-12-26")
PANELS = REV / "Panels"
PANELS.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 8.4,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.0,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})

BLUE   = "#2B5C8F"
TEAL   = "#1B7A63"
RED    = "#C0392B"
AMBER  = "#D68910"
PURPLE = "#6C4A8E"
GREY   = "#7F8C8D"

sim = pd.read_csv(REV / "evo_a100_sim_12k_summary.csv")
rep = pd.read_csv(REV / "evo_gse155698_regulon_replication.csv")

def save_p(fig, name):
    fig.savefig(PANELS / f"{name}.pdf", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)

# ── Panel A: Phase-Transition Curve (Concentration 20%-80% at J=19 + J=10/40) ──
fig, ax = plt.subplots(figsize=(4.6, 3.6))
ph_j19 = sim[sim["scenario"].isin(["P1_J19_Conc20", "P2_J19_Conc40", "P3_J19_Conc60", "P4_J19_Conc80"])]
concs = [20, 40, 60, 80]
for mk, lbl, col, ls, mkr in [
    ("Pooled_Test", "Naive Pooled (J = 19): false-sign %", RED, "-", "o"),
    ("HBMSC_Layer1", "HB-MSC Layer 1 (J = 19): false-sign %", TEAL, "-", "s"),
]:
    ys = [100 * ph_j19[(ph_j19["top2_conc"] == c / 100.0) & (ph_j19["method"] == mk)]["false_sign_rate"].iloc[0] for c in concs]
    ax.plot(concs, ys, color=col, lw=2.0, ls=ls, marker=mkr, ms=5.5, label=lbl)

# Overlay J = 40 (60%, 80%) showing pooling inconsistency worsens with larger J!
p6_p = 100 * sim[(sim.scenario == "P6_J40_Conc60") & (sim.method == "Pooled_Test")]["false_sign_rate"].iloc[0]
p7_p = 100 * sim[(sim.scenario == "P7_J40_Conc80") & (sim.method == "Pooled_Test")]["false_sign_rate"].iloc[0]
ax.plot([60, 80], [p6_p, p7_p], color=RED, lw=1.6, ls="--", marker="^", ms=6.0, label="Naive Pooled (J = 40): worsens to 92%!")

# Secondary curve: HB-MSC Power across concentration at J=19 and J=40
ys_pow19 = [100 * ph_j19[(ph_j19["top2_conc"] == c / 100.0) & (ph_j19["method"] == "HBMSC_Layer1")]["reject_rate"].iloc[0] for c in concs]
ax.plot(concs, ys_pow19, color=BLUE, lw=1.6, ls=":", marker="D", ms=4.8, label="HB-MSC Layer 1 Power (J = 19)")
p6_b = 100 * sim[(sim.scenario == "P6_J40_Conc60") & (sim.method == "HBMSC_Layer1")]["reject_rate"].iloc[0]
p7_b = 100 * sim[(sim.scenario == "P7_J40_Conc80") & (sim.method == "HBMSC_Layer1")]["reject_rate"].iloc[0]
ax.plot([60, 80], [p6_b, p7_b], color=TEAL, lw=1.6, ls=":", marker="*", ms=7.5, label="HB-MSC Power (J = 40: 99.0% / 94.8%)")

ax.set_xticks(concs); ax.set_xticklabels([f"{c}%" for c in concs])
ax.set_ylim(-4, 106)
ax.set_xlabel("Top-2 tumor concentration of rare cells (%)")
ax.set_ylabel("Rate across 1,000 A100 replicates (%)")
ax.set_title("A100 phase-transition stress test (7,000 reps)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, frameon=False, fontsize=6.7)
save_p(fig, "SFigure8A")

# ── Panel B: Gaussian vs. Heavy-Tail Student-t3 Robustness (S1-S5) ──
fig, ax = plt.subplots(figsize=(4.6, 3.6))
sc_b = [
    ("S1_Confounded_Null_Gauss", "Null\n(Gauss)"),
    ("S4_Confounded_Null_T3",    "Null\n(Heavy $t_3$)"),
    ("S2_Masked_Neg_Gauss",      "Neg.\n(Gauss)"),
    ("S5_Masked_Neg_T3",         "Neg.\n(Heavy $t_3$)"),
    ("S3_Pos_MyeloidLeak_Gauss", "Myeloid\nLeakage"),
]
x = np.arange(len(sc_b)); w = 0.24
for mi, (mk, lbl, col) in enumerate([
    ("Pooled_Test", "Naive Pooled", RED),
    ("Paired_Wilcoxon", "Paired Wilcoxon", AMBER),
    ("HBMSC_Layer1", "HB-MSC Layer 1", TEAL),
]):
    vals = [sim[(sim.scenario == s[0]) & (sim.method == mk)]["rmse"].iloc[0] for s in sc_b]
    pos = x + (mi - 1) * w
    ax.bar(pos, vals, width=w, color=col, alpha=0.90, label=lbl)
    if mk == "HBMSC_Layer1":
        for xi, v in zip(pos, vals):
            ax.text(xi, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=TEAL)
ax.set_xticks(x); ax.set_xticklabels([s[1] for s in sc_b], fontsize=7.2)
ax.set_ylim(0, 0.80)
ax.set_ylabel("RMSE across 1,000 A100 replicates")
ax.set_title("Gaussian vs. heavy-tail Student-$t_3$ stress (5,000 reps)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False, fontsize=7.0)
save_p(fig, "SFigure8B")

# ── Panel C: External GSE155698 227-Regulon Cross-Cohort Scatter ──
fig, ax = plt.subplots(figsize=(4.6, 3.6))
sig = rep["CRA_q"] < 0.01
ax.axhline(0, color="#555555", lw=0.7, ls="--")
ax.axvline(0, color="#555555", lw=0.7, ls="--")
ax.scatter(rep.loc[~sig, "CRA_mal_vs_norm_delta"], rep.loc[~sig, "GSE155698_unit_median_delta"],
           color=GREY, alpha=0.45, s=16, label="CRA q >= 0.01 (n = 63)")
ax.scatter(rep.loc[sig, "CRA_mal_vs_norm_delta"], rep.loc[sig, "GSE155698_unit_median_delta"],
           color=BLUE, alpha=0.65, s=22, label="CRA q < 0.01 (n = 164)")

hl_regs = {
    "FOSL1(+)": (0.005, 0.047),
    "PPARG(+)": (0.025, 0.050),
    "SPDEF(+)": (0.028, 0.021),
    "KLF5(+)":  (0.002, 0.036),
    "KLF2(+)":  (0.029, 0.006),
    "CDX2(+)":  (-0.015, -0.044),
    "ATF1(+)":  (-0.036, -0.010),
}
for rname, (tx, ty) in hl_regs.items():
    rr = rep[rep["regulon"] == rname].iloc[0]
    col_h = RED if rr.CRA_mal_vs_norm_delta > 0 else PURPLE
    ax.scatter([rr.CRA_mal_vs_norm_delta], [rr.GSE155698_unit_median_delta], color=col_h, s=36, edgecolor="black", lw=0.6, zorder=6)
    ax.annotate(rname.replace("(+)", ""), xy=(rr.CRA_mal_vs_norm_delta, rr.GSE155698_unit_median_delta),
                xytext=(tx, ty), fontsize=6.6, fontweight="bold", color=col_h, zorder=7,
                arrowprops=dict(arrowstyle="-", color=col_h, lw=0.7, alpha=0.8))
ax.set_xlim(-0.042, 0.040); ax.set_ylim(-0.135, 0.058)

ax.text(0.03, 0.96, "All 227 regulons:\n" + r"$\rho = +0.547,\; P = 3.9 \times 10^{-19}$" + "\nCRA q < 0.01 (n = 164):\n" + r"$\rho = +0.638,\; P = 4.2 \times 10^{-20}$" + "\nDirection match: 78.0%",
        transform=ax.transAxes, va="top", ha="left", fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", alpha=0.92))
ax.set_xlabel("CRA001160 Malignant − Normal-like AUCell Δ")
ax.set_ylabel("External GSE155698 Tumor − Adjacent AUCell Δ")
ax.set_title("External scRNA-seq replication (6,792 cells; 227 regulons)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=7.0)
save_p(fig, "SFigure8C")

# ── Panel D: Core Regulon Specimen-Level Replication AUCs in GSE155698 ──
fig, ax = plt.subplots(figsize=(4.6, 3.6))
key_order = ["SPDEF(+)", "PPARG(+)", "FOSL1(+)", "KLF2(+)", "KLF5(+)", "KLF3(+)", "BATF(+)", "HNF4A(+)", "MYC(+)", "ATF1(+)", "CDX2(+)"]
sub_d = rep.set_index("regulon").loc[key_order].reset_index()
y = np.arange(len(key_order))[::-1]
cols_d = []
for _, r in sub_d.iterrows():
    if not r["same_direction"]:
        cols_d.append(GREY)
    elif r["CRA_mal_vs_norm_delta"] > 0:
        cols_d.append(TEAL)
    else:
        cols_d.append(PURPLE)
ax.axvline(0.5, color="#333333", lw=0.9, ls="--")
ax.barh(y, sub_d["GSE155698_unit_AUC"], height=0.64, color=cols_d, alpha=0.88)
for yi, (_, r) in zip(y, sub_d.iterrows()):
    v = r["GSE155698_unit_AUC"]
    tag = " (replicated)" if r["same_direction"] else " (not repl.)"
    ax.text(min(v + 0.02, 1.02), yi, f"{v:.3f}", va="center", ha="left", fontsize=6.7, fontweight="bold" if r["same_direction"] else "normal")
ax.set_yticks(y); ax.set_yticklabels([k.replace("(+)", "(+)") for k in key_order], fontsize=7.3)
ax.set_xlim(0, 1.15)
ax.set_xlabel("External GSE155698 specimen-level ROC-AUC (16 Tumor vs. 3 Adj.)")
ax.set_title("Core regulon replication (10/11 directionally confirmed)")
# Legend patches
from matplotlib.patches import Patch
ax.legend(handles=[
    Patch(fc=TEAL, label="Malignant-activated (replicated)"),
    Patch(fc=PURPLE, label="Malignant-suppressed (replicated)"),
    Patch(fc=GREY, label="Not replicated (MYC)"),
], loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=6.6)
save_p(fig, "SFigure8D")

# Assemble SFigure8.pdf and QA preview
out_pdf = fitz.open()
for p in ["SFigure8A", "SFigure8B", "SFigure8C", "SFigure8D"]:
    src = fitz.open(str(PANELS / f"{p}.pdf"))
    out_pdf.insert_pdf(src)
    src.close()
out_pdf.save(str(REV / "SFigure8.pdf"))
out_pdf.close()

font = None
for fp in ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/Library/Fonts/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc"]:
    if os.path.exists(fp):
        try:
            font = ImageFont.truetype(fp, 62); break
        except Exception: pass
if font is None: font = ImageFont.load_default()

doc = fitz.open(str(REV / "SFigure8.pdf"))
imgs = [Image.frombytes("RGB", [p.get_pixmap(matrix=fitz.Matrix(300/72.0, 300/72.0), alpha=False).width, p.get_pixmap(matrix=fitz.Matrix(300/72.0, 300/72.0), alpha=False).height], p.get_pixmap(matrix=fitz.Matrix(300/72.0, 300/72.0), alpha=False).samples) for p in doc]
doc.close()
cols_n, rows_n = 2, 2
pad_x, pad_y = 70, 95
cw = max(im.width for im in imgs) + pad_x
ch = max(im.height for im in imgs) + pad_y
canvas = Image.new("RGB", (cols_n * cw + 60, rows_n * ch + 60), (255, 255, 255))
draw = ImageDraw.Draw(canvas)
for idx, im in enumerate(imgs):
    r, c = divmod(idx, cols_n)
    canvas.paste(im, (30 + c * cw + (cw - im.width) // 2, 30 + r * ch + 75))
    draw.text((30 + c * cw + 12, 30 + r * ch + 10), chr(65 + idx), fill=(15, 15, 15), font=font)
canvas.save(str(REV / "QA_SFigure8_preview.png"))
print("SFIGURE 8 BUILT! Canvas px:", canvas.size)
