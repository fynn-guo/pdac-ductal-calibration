#!/Users/fenn/anaconda3/bin/python
# -*- coding: utf-8 -*-
"""Regenerate Figure 3, SFigure 3 (FULL 26,608-cell pySCENIC) and Figure 6, SFigure 6 (Moffitt Basal-like benchmark + continuous HARE calibration)."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from lifelines import KaplanMeierFitter
from pypdf import PdfReader, PdfWriter

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.default": "regular",
    "font.size": 8,
    "axes.labelsize": 9.5,
    "axes.titlesize": 10.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.linewidth": 0.9,
    "pdf.fonttype": 42,
    "figure.dpi": 300,
    "savefig.dpi": 600,
    "legend.frameon": False,
})

red, blue, purple, teal, gray = "#C74D55", "#3977AD", "#835FA8", "#1D7874", "#737983"
seq = LinearSegmentedColormap.from_list("s", ["#f4f5fa", purple])
root = Path("Panels")
root.mkdir(exist_ok=True)
files = {"Figure3": [], "SFigure3": [], "Figure6": [], "SFigure6": []}

def save_panel(fig, name, key):
    f = root / f"{name}.pdf"
    fig.savefig(f, bbox_inches="tight", pad_inches=0.12)
    files[key].append(f)
    plt.close(fig)

# ──────────────── FIGURE 3 & SFIGURE 3 (FULL 26,608-CELL PYSCENIC) ────────────────
d = pd.read_csv("programs.csv.gz", index_col=0).join(pd.read_csv("cnv.csv.gz", index_col=0))
d["cell_type"] = d["cell_type"].str[8:-1]
v = d[d.epi & ~d.immune]
order = ["Normal-like", "Malignant", "EMT-like"]

for pname, xdf, title in [
    ("Figure3A", d, "Ductal marker detection (all)"),
    ("Figure3B", v, "Strict epithelial subset (n = 26,608)"),
]:
    mat = xdf.assign(**{g: xdf[g].gt(0) for g in ["SPI1", "SPIB", "FOSL1", "PTPRC"]}).groupby("cell_type")[["SPI1", "SPIB", "FOSL1", "PTPRC"]].mean().T[order] * 100
    fig, ax = plt.subplots(figsize=(3.3, 2.2))
    im = ax.imshow(mat, cmap=seq, vmin=0, vmax=max(50, np.nanmax(mat.values)), aspect="auto", interpolation="none")
    ax.set_xticks(range(3), order, rotation=32, ha="right")
    ax.set_yticks(range(len(mat)), mat.index)
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            val = mat.values[r, c]
            ax.text(c, r, f"{val:.1f}%", ha="center", va="center", fontsize=7.2, color="white" if val > 30 else "#222222")
    ax.set_title(title, loc="left", pad=8, fontweight="bold")
    plt.colorbar(im, ax=ax, shrink=0.8, label="Positive (%)")
    save_panel(fig, pname, "Figure3")

# Figure 3C: FULL pySCENIC FOSL1 ChIP-Atlas top 12 targets (115/133 overlap, OR=2.63, P=1.87e-5)
f_full = pd.read_csv("full_FOSL1.csv", index_col=0)
top12 = f_full["FOSL1|Average"].dropna().nlargest(12)
fig, ax = plt.subplots(figsize=(3.55, 2.85))
ax.barh(top12.index, top12.values, color=purple, alpha=0.9)
ax.invert_yaxis()
ax.set_xlabel("Mean ChIP-Atlas score")
ax.set_title("Full-atlas FOSL1 targets (115/133 ChIP+, P = 1.9e-5)", loc="left", pad=8, fontsize=9.2, fontweight="bold")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
save_panel(fig, "Figure3C", "Figure3")

# Figure 3D: FULL 26,608-cell pySCENIC key regulons heatmap
z_full = pd.read_csv("full_regulon_summary.csv", index_col=0)
key_show = [r for r in ["FOSL1(+)", "KLF2(+)", "KLF3(+)", "KLF5(+)", "MYC(+)", "BATF(+)", "ATF4(+)", "CEBPG(+)", "BACH1(+)", "SPI1(+)", "SPIB(+)", "CDX2(+)", "ATF1(+)"] if r in z_full.index]
zm = z_full.loc[key_show, order]
fig, ax = plt.subplots(figsize=(3.45, 3.4))
im = ax.imshow(zm, cmap=seq, vmin=0, vmax=np.nanmax(zm.values), aspect="auto", interpolation="none")
ax.set_xticks(range(3), order, rotation=32, ha="right")
ax.set_yticks(range(len(zm)), zm.index)
ax.set_title("Full-atlas pySCENIC (26,608 cells, 227 regulons)", loc="left", pad=8, fontsize=9.2, fontweight="bold")
plt.colorbar(im, ax=ax, shrink=0.75, label="Mean AUCell")
save_panel(fig, "Figure3D", "Figure3")

# SFigure 3A, 3B: CPTAC protein
paired_prot = pd.read_csv("paired.csv", index_col=0)
fig, ax = plt.subplots(figsize=(3.3, 2.5))
s_rho = paired_prot["rho"].dropna().sort_values(ascending=False)
ax.barh(s_rho.index, s_rho.values, color=blue)
ax.invert_yaxis(); ax.set_xlabel("Spearman ρ"); ax.set_title("CPTAC RNA–protein agreement", loc="left", fontweight="bold")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
save_panel(fig, "SFigure3A", "SFigure3")

fig, ax = plt.subplots(figsize=(3.3, 2.5))
s_n = paired_prot["n"].sort_values(ascending=False)
ax.barh(s_n.index, s_n.values, color=gray)
ax.invert_yaxis(); ax.set_xlabel("Tumors with protein measurements"); ax.set_title("CPTAC protein availability", loc="left", fontweight="bold")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
save_panel(fig, "SFigure3B", "SFigure3")

# SFigure 3C: FULL 26,608-cell pySCENIC paired Malignant vs Normal-like (n=23 tumors, key + top regulons)
fr = pd.read_csv("full_regulons.csv").set_index("regulon")
show_bar = fr.loc[key_show].sort_values("delta")
fig, ax = plt.subplots(figsize=(3.65, 3.4))
cols = [red if d > 0 else blue for d in show_bar["delta"]]
ax.barh(show_bar.index, show_bar["delta"], color=cols, alpha=0.9)
ax.axvline(0, color="#333333", ls="--", lw=0.8)
ax.set_xlabel("Median paired AUCell Δ (Malignant − Normal-like)")
ax.set_title("Full-atlas paired regulons (n = 23 tumors)", loc="left", fontweight="bold", fontsize=9.5)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
save_panel(fig, "SFigure3C", "SFigure3")

# SFigure 3D: FULL 26,608-cell pySCENIC paired EMT-like vs Malignant (n=17 tumors)
frem = pd.read_csv("full_regulons_emt_vs_mal.csv").set_index("regulon")
show_em = frem.loc[key_show].sort_values("delta_emt_minus_mal")
fig, ax = plt.subplots(figsize=(3.65, 3.4))
cols_em = [purple if d > 0 else teal for d in show_em["delta_emt_minus_mal"]]
ax.barh(show_em.index, show_em["delta_emt_minus_mal"], color=cols_em, alpha=0.9)
ax.axvline(0, color="#333333", ls="--", lw=0.8)
ax.set_xlabel("Median paired AUCell Δ (EMT-like − Malignant)")
ax.set_title("Full-atlas EMT-like vs. Malignant (n = 17 tumors)", loc="left", fontweight="bold", fontsize=9.5)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
save_panel(fig, "SFigure3D", "SFigure3")

# ──────────────── FIGURE 6 & SFIGURE 6 (MOFFITT BASAL-LIKE BENCHMARK + HARE CALIBRATION) ────────────────
bench = pd.read_csv("moffitt_benchmark_cohorts.csv")
meta_b = pd.read_csv("moffitt_benchmark_meta.csv").set_index("marker")
cohorts = ["TCGA", "QCMG", "GSE71729", "GSE57495", "CPTAC"]

# Figure 6A: Side-by-side Forest plot (PDAC8 vs Moffitt Basal-like across 5 cohorts + REML Pooled)
fig, ax = plt.subplots(figsize=(4.6, 3.3))
y_pos = np.arange(len(cohorts) + 1)
ax.axvline(1.0, ls="--", lw=0.9, color=gray)
ax.axhspan(len(cohorts) - 0.45, len(cohorts) + 0.45, color="#F8F9F9", zorder=0)

for i, k in enumerate(cohorts):
    r_p = bench[(bench.cohort == k) & (bench.marker == "PDAC8")].iloc[0]
    r_m = bench[(bench.cohort == k) & (bench.marker == "Moffitt_Basal")].iloc[0]
    ax.errorbar(r_p.HR, i - 0.16, xerr=[[r_p.HR - r_p.low], [r_p.high - r_p.HR]], fmt="o", c=blue, ms=4.5, lw=1.2, capsize=2.2,
                label="PDAC8 (inflammatory panel)" if i == 0 else None)
    ax.errorbar(r_m.HR, i + 0.16, xerr=[[r_m.HR - r_m.low], [r_m.high - r_m.HR]], fmt="s", c=red, ms=4.5, lw=1.2, capsize=2.2,
                label="Moffitt Basal-like (benchmark)" if i == 0 else None)
# Pooled REML
rp_m = meta_b.loc["PDAC8"]; rm_m = meta_b.loc["Moffitt_Basal"]
ax.errorbar(rp_m.HR, len(cohorts) - 0.16, xerr=[[rp_m.HR - rp_m.low], [rp_m.high - rp_m.HR]], fmt="D", c=blue, ms=5.5, lw=1.5, capsize=2.5)
ax.errorbar(rm_m.HR, len(cohorts) + 0.16, xerr=[[rm_m.HR - rm_m.low], [rm_m.high - rm_m.HR]], fmt="D", c=red, ms=5.5, lw=1.5, capsize=2.5)

ax.set_yticks(y_pos, cohorts + ["Pooled (REML)"])
ax.invert_yaxis()
ax.set_xlabel("Univariable hazard ratio per SD (95% CI)")
ax.set_title("Overall survival: PDAC8 vs. Moffitt Basal-like (n = 595)", loc="left", fontweight="bold", fontsize=9.5)
ax.set_xlim(0.72, 2.75)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=2, frameon=True, facecolor="white", edgecolor="#D0D7DE", fontsize=7.3)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
save_panel(fig, "Figure6A", "Figure6")

# Figure 6B, 6C & SFigure 6A, 6B, 6C: KM curves
for i, k in enumerate(cohorts):
    x = pd.read_csv(f"{k}_os.csv")
    fig, ax = plt.subplots(figsize=(3.7, 2.8))
    times = np.arange(0, 61, 12)
    for bflag, col, lbl in [(True, red, "High"), (False, blue, "Low")]:
        y = x[(x.z >= x.z.median()) == bflag]
        km = KaplanMeierFitter().fit(y.time_months, y.event, label=lbl)
        km.plot_survival_function(ax=ax, ci_show=False, show_censors=True, censor_styles={"ms": 3}, color=col)
        for t in times:
            ax.text(t, -0.37 - 0.1 * int(bflag), str((y.time_months >= t).sum()), transform=ax.get_xaxis_transform(), ha="center", color=col, fontsize=7.5)
        ax.text(-0.08, -0.37 - 0.1 * int(bflag), lbl, transform=ax.transAxes, ha="right", color=col, fontsize=7.5)
    ax.text(-0.08, -0.27, "At risk", transform=ax.transAxes, ha="right", fontsize=7.5)
    ax.set(xlim=(0, 60), ylim=(0, 1.03), xticks=times, xlabel="Months", ylabel="Survival probability")
    ax.set_title(f"{k} overall survival (PDAC8)", loc="left", fontweight="bold")
    ax.legend(title="PDAC8", loc="upper right")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    if i < 2:
        save_panel(fig, ["Figure6B", "Figure6C"][i], "Figure6")
    else:
        save_panel(fig, ["SFigure6A", "SFigure6B", "SFigure6C"][i - 2], "SFigure6")

# Figure 6D, 6E & SFigure 6D, 6E, 6F: Continuous HARE 24-month calibration (PDAC8 vs Moffitt Basal-like, ZERO empty-bin warnings!)
for i, k in enumerate(cohorts):
    hp = pd.read_csv(f"{k}_PDAC8_cal_hare.csv")
    hm = pd.read_csv(f"{k}_Moffitt_Basal_cal_hare.csv")
    fig, ax = plt.subplots(figsize=(3.45, 2.75))
    ax.plot([0, 1], [0, 1], ls="--", lw=0.9, color=gray, label="Ideal")
    ax.plot(hp["pred"], hp["calibrated.corrected"], color=blue, lw=1.6, label="PDAC8 (HARE)")
    ax.plot(hm["pred"], hm["calibrated.corrected"], color=red, lw=1.6, ls="-.", label="Moffitt Basal-like")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Predicted 24-month survival", ylabel="Bootstrap-corrected survival (HARE)")
    ax.set_title(f"{k} 24-month calibration (B = 500)", loc="left", fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.2)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    if i < 2:
        save_panel(fig, ["Figure6D", "Figure6E"][i], "Figure6")
    else:
        save_panel(fig, ["SFigure6D", "SFigure6E", "SFigure6F"][i - 2], "SFigure6")

# Figure 6F, 6G & SFigure 6G, 6H, 6I: DCA
for i, k in enumerate(cohorts):
    fig, ax = plt.subplots(figsize=(3.45, 2.75))
    dca = pd.read_csv(f"{k}_dca.csv")
    for (g, t), c in zip(dca.groupby("variable"), [gray, blue, red]):
        ax.plot(t.threshold, t.net_benefit, label="PDAC8" if g == "risk" else g, color=c, lw=1.3)
    ax.set(xlim=(0, 1), ylim=(-0.1, 1), xlabel="Risk threshold", ylabel="Net benefit")
    ax.set_title(f"{k} decision curve (24 months)", loc="left", fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.5)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    if i < 2:
        save_panel(fig, ["Figure6F", "Figure6G"][i], "Figure6")
    else:
        save_panel(fig, ["SFigure6G", "SFigure6H", "SFigure6I"][i - 2], "SFigure6")

# Figure 6H: Side-by-side Discrimination (Harrell's C & 24m IPCW AUC: PDAC8 vs Moffitt Basal-like across all 5 cohorts!)
fig, ax = plt.subplots(figsize=(4.6, 3.1))
ax.axvline(0.5, ls="--", lw=0.9, color=gray)
for i, k in enumerate(cohorts):
    rp = bench[(bench.cohort == k) & (bench.marker == "PDAC8")].iloc[0]
    rm = bench[(bench.cohort == k) & (bench.marker == "Moffitt_Basal")].iloc[0]
    ax.errorbar(rp.C_est, i - 0.18, xerr=[[rp.C_est - rp.C_low], [rp.C_high - rp.C_est]], fmt="o", c=blue, ms=4.2, lw=1.1, capsize=2,
                label="PDAC8 C-index" if i == 0 else None)
    ax.errorbar(rm.C_est, i + 0.02, xerr=[[rm.C_est - rm.C_low], [rm.C_high - rm.C_est]], fmt="s", c=red, ms=4.2, lw=1.1, capsize=2,
                label="Moffitt Basal C-index" if i == 0 else None)
    ax.errorbar(rp.AUC24_est, i + 0.18, xerr=[[rp.AUC24_est - rp.AUC24_low], [rp.AUC24_high - rp.AUC24_est]], fmt="^", c=teal, ms=4.2, lw=1.1, capsize=2, alpha=0.85,
                label="PDAC8 24m AUC" if i == 0 else None)
    ax.errorbar(rm.AUC24_est, i + 0.34, xerr=[[rm.AUC24_est - rm.AUC24_low], [rm.AUC24_high - rm.AUC24_est]], fmt="D", c=purple, ms=4.0, lw=1.1, capsize=2, alpha=0.9,
                label="Moffitt Basal 24m AUC" if i == 0 else None)
ax.set_yticks(np.arange(len(cohorts)) + 0.08, cohorts)
ax.invert_yaxis()
ax.set_xlim(0.40, 0.88)
ax.set_xlabel("Discrimination estimate (500-bootstrap 95% CI)")
ax.set_title("Discrimination benchmark: PDAC8 vs. Moffitt Basal-like", loc="left", fontweight="bold", fontsize=9.5)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.36), ncol=2, frameon=True, facecolor="white", edgecolor="#D0D7DE", fontsize=6.9)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
save_panel(fig, "Figure6H", "Figure6")

# Assemble multi-page Figure3.pdf, SFigure3.pdf, Figure6.pdf, SFigure6.pdf with bookmarks
for name, plist in files.items():
    w = PdfWriter()
    for p in sorted(plist):
        w.add_page(PdfReader(p).pages[0])
        w.add_outline_item(title=p.stem, page_number=len(w.pages) - 1)
    w.write(f"{name}.pdf")
    print(f"UPDATED {name}.pdf ({len(plist)} panels)")
