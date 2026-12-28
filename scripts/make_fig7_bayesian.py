#!/Users/fenn/anaconda3/bin/python
# -*- coding: utf-8 -*-
"""Generate publication-grade 6-panel Figure 7 for the 3-Layer Hierarchical Bayesian Calibration Framework."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy import stats

REV = Path("/Users/fenn/Documents/博士后/清华大学自动化系/ML/PDAC/PDAC_Biomarker_Project_2026/Revision_2026-12-26")
PANELS = REV / "Panels"
PANELS.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})

BLUE = "#2B5C8F"
RED = "#C0392B"
TEAL = "#1F8A70"
PURPLE = "#6C4A8E"
AMBER = "#D68910"
GREY = "#7F8C8D"

l1 = pd.read_csv(REV / "bayes_layer1_single_cell.csv")
sh = pd.read_csv(REV / "bayes_layer1_tumor_shrinkage.csv")
l2_meta = pd.read_csv(REV / "bayes_layer2_meta.csv")
l2_mcid = pd.read_csv(REV / "bayes_layer2_mcid_curve.csv")
l2_loco = pd.read_csv(REV / "bayes_layer2_loco_ppc.csv")
l2_draws = pd.read_csv(REV / "bayes_layer2_posterior_draws.csv")
l3_cmp = pd.read_csv(REV / "bayes_layer3_comparison.csv")

def save_panel(fig, name):
    fig.savefig(PANELS / f"{name}.pdf", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)

# ── Panel A: Layer 1 Partial-Pooling Shrinkage across 19 Paired Tumors ──
fig, ax = plt.subplots(figsize=(4.4, 3.6))
sh_s = sh.sort_values("shrunk_theta_mean").reset_index(drop=True)
y = np.arange(len(sh_s))
ax.axvline(0.0, color="#333333", lw=0.9, ls="--", zorder=1)
ax.axvline(0.0795, color=RED, lw=1.2, ls=":", zorder=1, label="Naive cell pooling (+0.079)")
b_row = l1[(l1.tier == "all_doublet_filtered") & (l1.contrast == "EMT_vs_Mal") & (l1.program == "Moffitt.Basal.25") & (l1.prior == "hn_0.5")].iloc[0]
ax.axvspan(b_row.bayes_mu_ci_low, b_row.bayes_mu_ci_high, color=BLUE, alpha=0.14, zorder=0)
ax.axvline(b_row.bayes_mu_median, color=BLUE, lw=1.4, zorder=2, label=f"Hier. Bayes mean ({b_row.bayes_mu_median:.3f})")

ax.scatter(sh_s["raw_delta"], y, color=GREY, marker="o", s=18, alpha=0.65, zorder=3, label="Raw tumor Δ (EMT − Mal)")
for i, r in sh_s.iterrows():
    col = AMBER if r["sample"] in ("T12", "T19") else BLUE
    ax.plot([r["shrunk_theta_low"], r["shrunk_theta_high"]], [i, i], color=col, lw=1.1, alpha=0.85, zorder=3)
    ax.scatter([r["shrunk_theta_mean"]], [i], color=col, s=26 if r["sample"] in ("T12", "T19") else 20, zorder=4,
               edgecolor="black" if r["sample"] in ("T12", "T19") else "none", lw=0.6)

ylabels = [f"{r['sample']} (n={r['n_EMT']})" if r["sample"] in ("T12", "T19") else f"{r['sample']} ({r['n_EMT']})" for _, r in sh_s.iterrows()]
ax.scatter([], [], color=AMBER, s=26, edgecolor="black", lw=0.6, label="High-leverage tumors (T12, T19)")
ax.set_yticks(y)
ax.set_yticklabels(ylabels, fontsize=6.6)
ax.set_xlim(-1.32, 0.86)
ax.set_xlabel("Moffitt Basal-like Δ (EMT-like − Malignant)")
ax.set_title("Layer 1: Partial pooling reverses Simpson's paradox")
ax.text(0.03, 0.96, "P(μ < 0) = 0.985\n" + r"$\log_{10}\mathrm{BF}_{\mathrm{hier/pool}} = +4.12$" + "\nICC = 0.870",
        transform=ax.transAxes, va="top", ha="left", fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", alpha=0.92))
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=6.6)
save_panel(fig, "Figure7A")

# ── Panel B: Layer 1 Cross-Program Comparison (Naive Pooling vs Hier Bayes) ──
fig, ax = plt.subplots(figsize=(4.4, 3.6))
sub1 = l1[(l1.tier == "all_doublet_filtered") & (l1.contrast == "EMT_vs_Mal") & (l1.prior == "hn_0.5")].copy()
order_p = ["Moffitt.Basal.25", "ISR", "ICGC.Squamous.Up", "Moffitt.Classical.25", "IFN"]
lbl_p = ["Moffitt Basal-like", "ISR (Stress)", "Bailey Squamous", "Moffitt Classical", "Interferon (IFN)"]
sub1 = sub1.set_index("program").loc[order_p].reset_index()
y = np.arange(len(order_p))[::-1]
ax.axvline(0.0, color="#333333", lw=0.9, ls="--")
ax.errorbar(sub1["bayes_mu_median"], y,
            xerr=[sub1["bayes_mu_median"] - sub1["bayes_mu_ci_low"], sub1["bayes_mu_ci_high"] - sub1["bayes_mu_median"]],
            fmt="o", color=BLUE, ecolor=BLUE, capsize=3, lw=1.4, ms=5.5, label="Hierarchical Bayes (95% CrI)")
ax.scatter(sub1["pooled_diff_all_cells"], y + 0.16, marker="^", s=40, facecolor="white", edgecolor=RED, lw=1.2,
           zorder=5, label="Naive cell-level pooling")
for yi, (_, r) in zip(y, sub1.iterrows()):
    p_txt = f"P(<0)={r['P_mu_lt_0']:.3f}" if r["bayes_mu_median"] < 0 else f"P(>0)={r['P_mu_gt_0']:.3f}"
    ax.text(0.41, yi, p_txt, va="center", ha="left", fontsize=7.0, color="#222222")
ax.set_yticks(y)
ax.set_yticklabels(lbl_p)
ax.set_xlim(-0.48, 0.65)
ax.set_xlabel("State difference Δ (EMT-like − Malignant)")
ax.set_title("Layer 1: Posterior state contrasts (19 paired tumors)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, frameon=False, fontsize=7.2)
save_panel(fig, "Figure7B")

# ── Panel C: Layer 2 Posterior & Future-Cohort Predictive HR Distributions ──
fig, ax = plt.subplots(figsize=(4.4, 3.6))
x_hr = np.linspace(0.65, 2.45, 400)
for col_mu, col_pr, clr, nm in [
    ("PDAC8_mu", "PDAC8_pred", BLUE, "PDAC8"),
    ("Moffitt_mu", "Moffitt_pred", RED, "Moffitt Basal-like"),
]:
    kde_mu = stats.gaussian_kde(np.exp(l2_draws[col_mu]))
    kde_pr = stats.gaussian_kde(np.exp(l2_draws[col_pr]))
    ax.plot(x_hr, kde_mu(x_hr), color=clr, lw=1.8, label=f"{nm}: pooled posterior")
    ax.fill_between(x_hr, 0, kde_mu(x_hr), color=clr, alpha=0.18)
    ax.plot(x_hr, kde_pr(x_hr), color=clr, lw=1.2, ls="--", label=f"{nm}: future 6th-cohort predictive")
ax.axvline(1.00, color="#333333", lw=0.9, ls="--")
ax.axvline(1.25, color=TEAL, lw=1.1, ls=":")
ax.set_ylim(0, 4.35)
ax.text(1.275, 4.18, "MCID (HR=1.25)", color=TEAL, fontsize=7.0, va="top", fontweight="bold")
ax.text(0.97, 0.96, "Paired superiority:\nP(Moffitt > PDAC8) = 0.977\nDirectional BF = 43.3",
        transform=ax.transAxes, va="top", ha="right", fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", alpha=0.92))
ax.set_xlim(0.65, 2.45)
ax.set_xlabel("Hazard ratio per SD (5 cohorts, n = 595)")
ax.set_ylabel("Posterior density")
ax.set_title("Layer 2: Pooled vs. future-cohort HR posteriors")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, frameon=False, fontsize=6.9)
save_panel(fig, "Figure7C")

# ── Panel D: Layer 2 MCID Exceedance Probability Curves ──
fig, ax = plt.subplots(figsize=(4.4, 3.6))
ax.plot(l2_mcid["HR_threshold"], l2_mcid["Moffitt_pool_prob"], color=RED, lw=2.0, label="Moffitt Basal-like (pooled)")
ax.plot(l2_mcid["HR_threshold"], l2_mcid["PDAC8_pool_prob"], color=BLUE, lw=2.0, label="PDAC8 (pooled)")
ax.plot(l2_mcid["HR_threshold"], l2_mcid["Moffitt_pred_prob"], color=RED, lw=1.3, ls="--", label="Moffitt Basal-like (new cohort)")
ax.plot(l2_mcid["HR_threshold"], l2_mcid["PDAC8_pred_prob"], color=BLUE, lw=1.3, ls="--", label="PDAC8 (new cohort)")
ax.axvline(1.25, color=TEAL, lw=1.1, ls=":")
ax.scatter([1.25, 1.25], [0.9504, 0.4675], color=[RED, BLUE], s=34, zorder=5, edgecolor="black", lw=0.6)
ax.annotate("95.0%", xy=(1.25, 0.9504), xytext=(1.33, 0.93), fontsize=7.5, fontweight="bold", color=RED,
            arrowprops=dict(arrowstyle="->", color=RED, lw=0.8))
ax.annotate("46.7%", xy=(1.25, 0.4675), xytext=(1.35, 0.44), fontsize=7.5, fontweight="bold", color=BLUE,
            arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.8))
ax.set_xlim(1.00, 1.80)
ax.set_ylim(-0.02, 1.05)
ax.set_xlabel("Clinical relevance threshold δ (HR per SD)")
ax.set_ylabel("Posterior probability P(HR > δ | data)")
ax.set_title("Layer 2: Clinical threshold (MCID) exceedance")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=6.9)
save_panel(fig, "Figure7D")

# ── Panel E: Layer 2 Leave-One-Cohort-Out (LOCO) Posterior Predictive Check ──
fig, ax = plt.subplots(figsize=(4.4, 3.6))
cohs = ["TCGA", "QCMG", "GSE71729", "GSE57495", "CPTAC"]
y_base = np.arange(len(cohs))[::-1]
ax.axvline(1.0, color="#333333", lw=0.9, ls="--")
for m_idx, (mk, clr, off, mkr, lbl) in enumerate([
    ("PDAC8", BLUE, 0.16, "o", "PDAC8"),
    ("Moffitt_Basal", RED, -0.16, "s", "Moffitt Basal-like"),
]):
    sub = l2_loco[l2_loco.marker == mk].set_index("held_out_cohort").loc[cohs]
    yy = y_base + off
    ax.hlines(yy, sub["pred_HR_low"], sub["pred_HR_high"], color=clr, lw=2.2, alpha=0.35,
              label=f"{lbl} 95% LOCO PrI")
    ax.scatter(sub["obs_HR"], yy, color=clr, marker=mkr, s=36, zorder=5, edgecolor="black", lw=0.5,
               label=f"{lbl} observed HR")
ax.set_yticks(y_base)
ax.set_yticklabels(cohs)
ax.set_xlim(0.55, 3.30)
ax.set_xlabel("Held-out cohort HR (observed vs. 4-cohort 95% PrI)")
ax.set_title("Layer 2: LOCO posterior predictive check (10/10 covered)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=6.9)
save_panel(fig, "Figure7E")

# ── Panel F: Layer 3 Mechanistic Attribution (Bayesian R^2 & Exact JZS Bayes Factors) ──
fig, ax = plt.subplots(figsize=(4.4, 3.6))
sub3 = l3_cmp[(l3_cmp["transform"] == "RankINT_primary") & (l3_cmp["prior"] == "JZS_default_0.707")].copy()
groups = ["TCGA-PAAD\n(n = 176)", "QCMG\n(n = 96)"]
x = np.arange(2)
w = 0.24

# Extract R2 medians & CIs for M1 Basal, M2 xCell Macrophages, M2' ESTIMATE Immune
vals = {"M1": [], "M2_mac": [], "M2_est": []}
errs = {"M1": [[], []], "M2_mac": [[], []], "M2_est": [[], []]}
bfs_mac, bfs_est = [], []
for c in ["TCGA", "QCMG"]:
    rm = sub3[(sub3.cohort == c) & (sub3.myeloid_proxy == "xCell_Macrophages")].iloc[0]
    re_ = sub3[(sub3.cohort == c) & (sub3.myeloid_proxy == "ESTIMATE_Immune")].iloc[0]
    vals["M1"].append(rm.R2_M1_Basal_med)
    errs["M1"][0].append(rm.R2_M1_Basal_med - rm.R2_M1_Basal_low)
    errs["M1"][1].append(rm.R2_M1_Basal_high - rm.R2_M1_Basal_med)
    vals["M2_mac"].append(rm.R2_M2_Myeloid_med)
    errs["M2_mac"][0].append(rm.R2_M2_Myeloid_med - rm.R2_M2_Myeloid_low)
    errs["M2_mac"][1].append(rm.R2_M2_Myeloid_high - rm.R2_M2_Myeloid_med)
    vals["M2_est"].append(re_.R2_M2_Myeloid_med)
    errs["M2_est"][0].append(re_.R2_M2_Myeloid_med - re_.R2_M2_Myeloid_low)
    errs["M2_est"][1].append(re_.R2_M2_Myeloid_high - re_.R2_M2_Myeloid_med)
    bfs_mac.append(rm.log10_BF_Myeloid_vs_Basal)
    bfs_est.append(re_.log10_BF_Myeloid_vs_Basal)

b1 = ax.bar(x - w, vals["M1"], width=w, yerr=errs["M1"], color=RED, alpha=0.85, capsize=3, error_kw={"lw": 1.0}, label=r"$M_1$: Tumor Basal-like")
b2 = ax.bar(x, vals["M2_mac"], width=w, yerr=errs["M2_mac"], color=BLUE, alpha=0.88, capsize=3, error_kw={"lw": 1.0}, label=r"$M_2$: xCell Macrophages")
b3 = ax.bar(x + w, vals["M2_est"], width=w, yerr=errs["M2_est"], color=PURPLE, alpha=0.88, capsize=3, error_kw={"lw": 1.0}, label=r"$M_2'$: ESTIMATE Immune")

for i in range(2):
    ax.text(x[i] - w, vals["M1"][i] + errs["M1"][1][i] + 0.018, f"{vals['M1'][i]:.3f}", ha="center", va="bottom", fontsize=6.8, color=RED, fontweight="bold")
    ax.text(x[i], vals["M2_mac"][i] + errs["M2_mac"][1][i] + 0.018, f"{vals['M2_mac'][i]:.2f}\n" + r"$\mathrm{BF}=10^{" + f"{bfs_mac[i]:.1f}" + r"}$", ha="center", va="bottom", fontsize=6.6, color=BLUE, fontweight="bold")
    ax.text(x[i] + w, vals["M2_est"][i] + errs["M2_est"][1][i] + 0.018, f"{vals['M2_est'][i]:.2f}\n" + r"$\mathrm{BF}=10^{" + f"{bfs_est[i]:.1f}" + r"}$", ha="center", va="bottom", fontsize=6.6, color=PURPLE, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(groups)
ax.set_ylim(0, 0.70)
ax.set_ylabel("Gelman Bayesian R² for bulk PDAC8 (95% CrI)")
ax.set_title("Layer 3: Myeloid admixture vs. basal plasticity")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=6.9)
save_panel(fig, "Figure7F")

# Assemble multi-page Figure7.pdf using PyMuPDF (fitz)
import fitz
from PIL import Image, ImageDraw, ImageFont
import os

out_pdf = fitz.open()
for p in ["Figure7A", "Figure7B", "Figure7C", "Figure7D", "Figure7E", "Figure7F"]:
    src = fitz.open(str(PANELS / f"{p}.pdf"))
    out_pdf.insert_pdf(src)
    src.close()
out_pdf.save(str(REV / "Figure7.pdf"))
out_pdf.close()

font = None
for fp in ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/Library/Fonts/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc"]:
    if os.path.exists(fp):
        try:
            font = ImageFont.truetype(fp, 62); break
        except Exception: pass
if font is None: font = ImageFont.load_default()

doc = fitz.open(str(REV / "Figure7.pdf"))
imgs = []
for page in doc:
    pix = page.get_pixmap(matrix=fitz.Matrix(300 / 72.0, 300 / 72.0), alpha=False)
    imgs.append(Image.frombytes("RGB", [pix.width, pix.height], pix.samples))
doc.close()

cols, rows = 3, 2
pad_x, pad_y = 70, 95
cw = max(im.width for im in imgs) + pad_x
ch = max(im.height for im in imgs) + pad_y
canvas = Image.new("RGB", (cols * cw + 60, rows * ch + 60), (255, 255, 255))
draw = ImageDraw.Draw(canvas)
for idx, im in enumerate(imgs):
    r, c = divmod(idx, cols)
    x0 = 30 + c * cw + (cw - im.width) // 2
    y0 = 30 + r * ch + 75
    canvas.paste(im, (x0, y0))
    draw.text((30 + c * cw + 12, 30 + r * ch + 10), chr(65 + idx), fill=(15, 15, 15), font=font)
canvas.save(str(REV / "QA_Figure7_preview.png"))
print("FIGURE 7 BUILT! Canvas px:", canvas.size)
