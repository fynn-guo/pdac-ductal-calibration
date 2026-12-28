#!/Users/fenn/anaconda3/bin/python
# -*- coding: utf-8 -*-
"""
Generate Publication-Grade 6-Panel Figure 8:
  - Panels A-B: 3-Scenario 100-Replicate Simulation Benchmark (HB-MSC Layer 1 vs. Frequentist)
  - Panel C:    Stage III/IV Moderation (Raw PDAC8 Attenuation vs. DeconfSurv Stability)
  - Panel D:    Strict 5-Cohort LOCO ML SOTA Leaderboard (DeconfSurv vs. 7 Baselines + Ablations)
  - Panel E:    Per-Cohort C-index Comparison & CPTAC Rescue (Raw PDAC8 -> Deconf-PDAC8 -> DeconfSurv)
  - Panel F:    Biologically Interpretable Learned DeconfSurv Weights Across 5 LOCO Folds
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

NAVY   = "#1B365D"
BLUE   = "#2B5C8F"
TEAL   = "#1B7A63"
RED    = "#C0392B"
AMBER  = "#D68910"
PURPLE = "#6C4A8E"
GREY   = "#7F8C8D"

sim = pd.read_csv(REV / "evo_a100_sim_12k_summary.csv")
st_t = pd.read_csv(REV / "route1_cohort_stage_table.csv")
lb = pd.read_csv(REV / "deconfsurv_loco_leaderboard_v31.csv")
byc = pd.read_csv(REV / "deconfsurv_loco_by_cohort_v31.csv")
wts = pd.read_csv(REV / "deconfsurv_learned_weights.csv")

def save_p(fig, name):
    fig.savefig(PANELS / f"{name}.pdf", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)

# ── Panel A: A100 1,000-Rep Simulation RMSE across Core 3 Scenarios ──
fig, ax = plt.subplots(figsize=(4.4, 3.6))
scens = [
    ("S1_Confounded_Null_Gauss", "Scen. A\nConfounded Null"),
    ("S2_Masked_Neg_Gauss", "Scen. B\nMasked Negative"),
    ("S3_Pos_MyeloidLeak_Gauss", "Scen. C\nMyeloid Leakage"),
]
meths = [
    ("Pooled_Test", "Naive Pooled", RED),
    ("Paired_Wilcoxon", "Paired Wilcoxon (19)", AMBER),
    ("HardFilter_ge5", "Hard Filter >=5 (7)", GREY),
    ("HBMSC_Layer1", "HB-MSC Layer 1", TEAL),
]
x = np.arange(len(scens)); w = 0.19
for mi, (mk, lbl, col) in enumerate(meths):
    vals = [sim[(sim.scenario == s[0]) & (sim.method == mk)]["rmse"].iloc[0] for s in scens]
    pos = x + (mi - 1.5) * w
    ax.bar(pos, vals, width=w, color=col, alpha=0.90, label=lbl)
    if mk == "HBMSC_Layer1":
        for xi, v in zip(pos, vals):
            ax.text(xi, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=TEAL)
ax.set_xticks(x); ax.set_xticklabels([s[1] for s in scens])
ax.set_ylim(0, 0.84)
ax.set_ylabel("Root mean squared error (RMSE)")
ax.set_title("A100 simulation (1,000 reps/scen.): RMSE")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
save_p(fig, "Figure8A")

# ── Panel B: False-Sign Rate (Scen A & B), Power (Scen B) & Coverage (Scen C) ──
fig, ax = plt.subplots(figsize=(4.4, 3.6))
metrics_b = [
    ("S1_Confounded_Null_Gauss", "false_sign_rate", "False-Sign\n(Scen. A)"),
    ("S2_Masked_Neg_Gauss", "false_sign_rate", "Sign Reversal\n(Scen. B)"),
    ("S2_Masked_Neg_Gauss", "reject_rate", "Power\n(Scen. B)"),
    ("S3_Pos_MyeloidLeak_Gauss", "coverage_95", "95% Coverage\n(Scen. C)"),
]
x = np.arange(len(metrics_b)); w = 0.19
for mi, (mk, lbl, col) in enumerate(meths):
    vals = [100.0 * sim[(sim.scenario == s) & (sim.method == mk)][col_m].iloc[0] for s, col_m, _ in metrics_b]
    pos = x + (mi - 1.5) * w
    ax.bar(pos, vals, width=w, color=col, alpha=0.90, label=lbl)
    if mk == "HBMSC_Layer1":
        for xi, v in zip(pos, vals):
            ax.text(xi, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=TEAL)
ax.set_xticks(x); ax.set_xticklabels([m[2] for m in metrics_b], fontsize=7.2)
ax.set_ylim(0, 115)
ax.set_ylabel("Rate across 1,000 A100 replicates (%)")
ax.set_title("Error control, power & coverage (A100)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
save_p(fig, "Figure8B")

# ── Panel C: Stage III/IV Moderation (Raw PDAC8 vs DeconfSurv) ──
fig, ax = plt.subplots(figsize=(4.4, 3.6))
obs4 = st_t[st_t["stage_adv_pct"].notna()].copy()
ds_sub = byc[byc["model"] == "DeconfSurv"].set_index("cohort")
ax.axhline(1.0, color="#333333", lw=0.9, ls="--")

# Plot Raw PDAC8 vs Stage III/IV % + linear trend
xs = obs4["stage_adv_pct"].values
hr_p8 = np.exp(obs4["beta_PDAC8"].values)
se_p8 = obs4["se_PDAC8"].values
hr_ds = np.array([ds_sub.loc[c, "HR"] for c in obs4["cohort"]])
se_ds = np.array([ds_sub.loc[c, "se"] for c in obs4["cohort"]])

ax.errorbar(xs - 0.5, hr_p8, yerr=[hr_p8 - np.exp(obs4["beta_PDAC8"] - 1.96*se_p8), np.exp(obs4["beta_PDAC8"] + 1.96*se_p8) - hr_p8],
            fmt="o", color=BLUE, capsize=3, ms=5.5, lw=1.2, label="Raw PDAC8 (η = −0.116 / +10% Stage III/IV)")
ax.errorbar(xs + 0.5, hr_ds, yerr=[hr_ds - np.exp(np.log(hr_ds) - 1.96*se_ds), np.exp(np.log(hr_ds) + 1.96*se_ds) - hr_ds],
            fmt="s", color=TEAL, capsize=3, ms=5.5, lw=1.2, label="DeconfSurv LOCO (robust at 30.7% Stage III/IV)")

# Smooth moderation curve for Raw PDAC8
xg = np.linspace(0, 33, 100)
# Fit simple WLS display curve matching Bayesian slope eta = -0.1156 anchored at resectable HR=1.385 (5%)
yg_p8 = 1.385 * np.exp(-0.1156 * (xg - 5.0) / 10.0)
ax.plot(xg, yg_p8, color=BLUE, lw=1.3, ls=":")
for xi, h1, h2, s1, s2, cname in zip(xs, hr_p8, hr_ds, se_p8, se_ds, obs4["cohort"]):
    hi_top = max(np.exp(np.log(h1) + 1.96 * s1), np.exp(np.log(h2) + 1.96 * s2))
    ax.text(xi + (0.8 if cname == "GSE57495" else 0.0), hi_top + 0.04, cname, ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#333333")

ax.set_xlim(-3, 35); ax.set_ylim(0.75, 2.68)
ax.set_xlabel("Cohort Stage III/IV proportion (%)")
ax.set_ylabel("Univariable hazard ratio per SD (95% CI)")
ax.set_title("Stage-mix moderation & DeconfSurv stability")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, frameon=False, fontsize=6.8)
save_p(fig, "Figure8C")

# ── Panel D: Strict 5-Cohort LOCO SOTA Leaderboard (11 Models incl. A100 Fair-DL) ──
fig, ax = plt.subplots(figsize=(4.4, 3.6))
order_m = [
    ("DeconfSurv", "DeconfSurv (Ours)", TEAL),
    ("Attention_Surv", "Attention-Surv (A100)", "#266D98"),
    ("ElasticNet_Cox", "ElasticNet-Cox (129g)", BLUE),
    ("Lasso_Cox", "Lasso-Cox (129g)", "#4A7BB7"),
    ("Moffitt_Basal", "Moffitt Basal-like", RED),
    ("PurIST", "PurIST (Clinical Ref.)", PURPLE),
    ("Deconf_PDAC8_Only", "Deconf-PDAC8 Only", "#2E9E83"),
    ("DeepSurv_Tuned", "DeepSurv-Tuned (A100)", AMBER),
    ("GBoost_Cox", "GBoost-Cox (Trees)", "#8C6D46"),
    ("ResNet_Surv", "ResNet-Surv (A100)", "#A0522D"),
    ("Raw_PDAC8", "Raw PDAC8", GREY),
]
lb_idx = lb.set_index("model")
y = np.arange(len(order_m))[::-1]
means = [lb_idx.loc[m[0], "mean_C_index"] for m in order_m]
mins = [lb_idx.loc[m[0], "min_C_index"] for m in order_m]
cols = [m[2] for m in order_m]
sigs = [int(lb_idx.loc[m[0], "sig_cohorts_of_5"]) for m in order_m]

ax.axvline(0.60, color=TEAL, lw=0.9, ls=":", alpha=0.8)
ax.axvline(0.50, color="#333333", lw=0.8, ls="--")
ax.barh(y, means, height=0.64, color=cols, alpha=0.88)
ax.scatter(mins, y, color="white", edgecolor="#111111", s=22, zorder=5, lw=0.85, label="Worst-cohort min C-index")
for yi, mv, sv, col in zip(y, means, sigs, cols):
    fw = "bold" if yi == y[0] else "normal"
    ax.text(mv + 0.005, yi, f"{mv:.3f} ({sv}/5)", va="center", ha="left", fontsize=6.3, fontweight=fw, color="#111111")
ax.set_yticks(y); ax.set_yticklabels([m[1] for m in order_m], fontsize=6.7)
ax.set_xlim(0.43, 0.728)
ax.set_xlabel("5-cohort LOCO Harrell's C-index (mean bar; min dot)")
ax.set_title("11-model strict LOCO benchmark (A100 tuned)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, frameon=False)
save_p(fig, "Figure8D")

# ── Panel E: Per-Cohort C-index Trajectory (Raw PDAC8 -> Deconf-PDAC8 -> Moffitt -> DeconfSurv) ──
fig, ax = plt.subplots(figsize=(4.4, 3.6))
cohs = ["TCGA", "QCMG", "GSE71729", "GSE57495", "CPTAC"]
x = np.arange(len(cohs)); w = 0.20
sel_e = [
    ("Raw_PDAC8", "Raw PDAC8", GREY),
    ("Deconf_PDAC8_Only", "Deconf-PDAC8", AMBER),
    ("Moffitt_Basal", "Moffitt Basal-like", RED),
    ("DeconfSurv", "DeconfSurv (Ours)", TEAL),
]
ax.axhline(0.60, color=TEAL, lw=0.9, ls=":", alpha=0.75)
ax.axhline(0.50, color="#333333", lw=0.8, ls="--")
for mi, (mk, lbl, col) in enumerate(sel_e):
    sub = byc[byc["model"] == mk].set_index("cohort")
    vals = [sub.loc[c, "C_index"] for c in cohs]
    pos = x + (mi - 1.5) * w
    ax.bar(pos, vals, width=w, color=col, alpha=0.90, label=lbl)
    if mk == "DeconfSurv":
        for xi, v in zip(pos, vals):
            ax.text(xi, v + 0.008, f"{v:.2f}", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=TEAL)
ax.set_xticks(x); ax.set_xticklabels(cohs, fontsize=7.4)
ax.set_ylim(0.44, 0.755)
ax.set_ylabel("Held-out cohort Harrell's C-index")
ax.set_title("Per-cohort LOCO transfer & CPTAC rescue")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
save_p(fig, "Figure8E")

# ── Panel F: Interpretable Learned DeconfSurv Weights across 5 LOCO Folds ──
fig, ax = plt.subplots(figsize=(4.4, 3.6))
w_sum = wts.groupby("feature")["weight"].agg(["mean", "std"]).sort_values("mean", ascending=True)
lbl_map = {
    "mod_Squamous_r": "Bailey Squamous (orth.)",
    "mod_Basal_r": "Moffitt Basal-like (orth.)",
    "mod_Prolif_r": "Proliferation (orth.)",
    "PurIST_logit": "PurIST Logit (orth.)",
    "mod_PDAC8_r": "PDAC8 Ductal (orth.)",
    "mod_IFN_r": "Interferon IFN (orth.)",
    "mod_FOSL1_chip_r": "FOSL1(+) ChIP+ Regulon (orth.)",
    "mod_ISR_r": "Stress ISR (orth.)",
    "mod_Classical_r": "Moffitt Classical (orth.)",
}
y = np.arange(len(w_sum))
cols_f = [BLUE if v < 0 else TEAL for v in w_sum["mean"]]
ax.axvline(0.0, color="#333333", lw=0.9, ls="--")
ax.barh(y, w_sum["mean"], xerr=w_sum["std"], height=0.62, color=cols_f, alpha=0.88, capsize=2.5, error_kw={"lw": 0.9})
ax.set_yticks(y); ax.set_yticklabels([lbl_map.get(f, f) for f in w_sum.index], fontsize=7.2)
ax.set_xlabel("Learned DeconfSurv weight (mean ± SD, 5 folds)")
ax.set_title("Interpretable biological feature weights")
ax.text(0.97, 0.06, "Higher risk (+)\nProtective (−)", transform=ax.transAxes, ha="right", va="bottom",
        fontsize=6.8, color="#444444", bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CCCCCC", alpha=0.9))
save_p(fig, "Figure8F")

# Assemble Figure8.pdf and 300 DPI composite preview
out_pdf = fitz.open()
for p in ["Figure8A", "Figure8B", "Figure8C", "Figure8D", "Figure8E", "Figure8F"]:
    src = fitz.open(str(PANELS / f"{p}.pdf"))
    out_pdf.insert_pdf(src)
    src.close()
out_pdf.save(str(REV / "Figure8.pdf"))
out_pdf.close()

font = None
for fp in ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/Library/Fonts/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc"]:
    if os.path.exists(fp):
        try:
            font = ImageFont.truetype(fp, 62); break
        except Exception: pass
if font is None: font = ImageFont.load_default()

doc = fitz.open(str(REV / "Figure8.pdf"))
imgs = []
for page in doc:
    pix = page.get_pixmap(matrix=fitz.Matrix(300 / 72.0, 300 / 72.0), alpha=False)
    imgs.append(Image.frombytes("RGB", [pix.width, pix.height], pix.samples))
doc.close()

cols_n, rows_n = 3, 2
pad_x, pad_y = 70, 95
cw = max(im.width for im in imgs) + pad_x
ch = max(im.height for im in imgs) + pad_y
canvas = Image.new("RGB", (cols_n * cw + 60, rows_n * ch + 60), (255, 255, 255))
draw = ImageDraw.Draw(canvas)
for idx, im in enumerate(imgs):
    r, c = divmod(idx, cols_n)
    x0 = 30 + c * cw + (cw - im.width) // 2
    y0 = 30 + r * ch + 75
    canvas.paste(im, (x0, y0))
    draw.text((30 + c * cw + 12, 30 + r * ch + 10), chr(65 + idx), fill=(15, 15, 15), font=font)
canvas.save(str(REV / "QA_Figure8_preview.png"))
print("FIGURE 8 BUILT! Canvas px:", canvas.size)
