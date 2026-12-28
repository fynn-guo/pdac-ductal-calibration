#!/Users/fenn/anaconda3/bin/python
# -*- coding: utf-8 -*-
"""
Generate Publication-Grade Vector Figure 1:
  HB-MSC Three-Layer Hierarchical Bayesian Multi-Scale Calibration Theoretical Architecture
  and PDAC Benchmark Decision Protocol (Briefings in Bioinformatics centerpiece).
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

REV = Path("/Users/fenn/Documents/博士后/清华大学自动化系/ML/PDAC/PDAC_Biomarker_Project_2026/Revision_2026-12-26")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

NAVY   = "#1B365D"
BLUE   = "#2B5C8F"
TEAL   = "#1B7A63"
PURPLE = "#5C4385"
RED    = "#B33939"
AMBER  = "#B9770E"
DARK   = "#1F2933"
MUTED  = "#52606D"

fig, ax = plt.subplots(figsize=(13.5, 8.2))
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")

def box(x, y, w, h, fc, ec, lw=1.3, r=1.2, z=2):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.2,rounding_size={r}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z)
    ax.add_patch(p)
    return p

def arrow(x1, y1, x2, y2, col=NAVY, lw=1.6, rad=0.0):
    a = FancyArrowPatch((x1, y1), (x2, y2),
                        arrowstyle="-|>,head_length=6.5,head_width=3.8",
                        color=col, lw=lw, connectionstyle=f"arc3,rad={rad}", zorder=6)
    ax.add_patch(a)

# ── TOP BANNER: TITLE & PROBLEM STATEMENT ──
box(1.5, 88.0, 97.0, 10.2, "#EEF3F8", NAVY, lw=1.6, r=1.4)
ax.text(50.0, 95.1, "HB-MSC + DeconfSurv: Bayesian Calibration & Deconfounded Survival ML Protocol",
        ha="center", va="center", fontsize=13.0, fontweight="bold", color=NAVY, zorder=5)
ax.text(50.0, 90.8,
        "Core Problem: Why do near-ceiling single-cell classifiers (ROC-AUC > 0.97) fail in clinical cohorts — and how can we rescue them?\n"
        "Solution: Three-layer exact Hierarchical Bayesian auditing + learned compositional orthogonalization (DeconfSurv) achieving 5/5-cohort LOCO SOTA.",
        ha="center", va="center", fontsize=8.6, color=DARK, linespacing=1.35, zorder=5)

# ── THREE LAYER COLUMNS (y = 33.5 to 84.0) ──
cols = [
    dict(
        x=1.5, w=30.6, col=BLUE, bg="#F4F8FC", hdr="LAYER 1: Single-Cell Scale",
        sub="Hierarchical Partial Pooling & Network Anchoring",
        pitfall="Failure Mode 1 — Specimen Pooling Bias\nNaive pooling forces τ = 0; high-count\nspecimens induce Simpson's paradox",
        eq=(
            r"$\Delta_j \mid \theta_j, \sigma_w \sim \mathcal{N}(\theta_j,\; \sigma_w^2 v_j),\; v_j = \frac{1}{n_{j1}}+\frac{1}{n_{j2}}$"
            "\n"
            r"$\theta_j \mid \mu, \tau \sim \mathcal{N}(\mu,\; \tau^2),\quad B_j = \frac{\sigma_w^2 v_j}{\sigma_w^2 v_j + \tau^2}$"
        ),
        metrics=(
            "• Exact 2D quadrature marginalization ($Z_{\\mathrm{hier}}$ vs. $Z_{\\mathrm{pool}}$)\n"
            "• Bayes factor rejecting pooling: $\\log_{10}\\mathrm{BF}_{\\mathrm{hier/pool}}$\n"
            "• Intraclass variance ICC & posterior $P(\\mu > 0 \\mid \\mathrm{data})$\n"
            "• Orthogonal gate: full-atlas pySCENIC + ChIP-seq"
        ),
        gate="Decision Gate 1: Reject rare-state artifacts\nwhen $P(\\mu > 0) < 0.05$; anchor conserved regulons",
    ),
    dict(
        x=34.7, w=30.6, col=TEAL, bg="#F2FAF7", hdr="LAYER 2: Clinical Cohort Scale",
        sub="Bayesian Survival Meta-Analysis & Predictive Check",
        pitfall="Failure Mode 2 — Uncalibrated Clinical Utility\nBorderline pooled P < 0.05 masks sub-MCID\neffects & poor future-cohort replication",
        eq=(
            r"$\hat{\beta}_k \mid \theta_k \sim \mathcal{N}(\theta_k,\; \mathrm{SE}_k^2),\quad \theta_k \sim \mathcal{N}(\mu, \tau^2)$"
            "\n"
            r"$\theta_{\mathrm{new}} \sim \mathcal{N}(\mu,\; \tau^2),\quad \mathrm{MCID}:\; P(\mathrm{HR} > \delta \mid \mathrm{data})$"
        ),
        metrics=(
            "• Exact 1D quadrature (100k draws, 3 τ priors)\n"
            "• Paired head-to-head superiority vs. reference\n"
            "• Future-cohort 95% predictive interval (PrI)\n"
            "• Leave-one-cohort-out (LOCO) + HARE calibration"
        ),
        gate="Decision Gate 2: Require P(HR > MCID) ≥ 0.80\n& positive superiority vs. clinical benchmark",
    ),
    dict(
        x=67.9, w=30.6, col=PURPLE, bg="#F7F4FB", hdr="LAYER 3: Bulk Mechanism Scale",
        sub="Exact JZS Bayes-Factor Confounding Attribution",
        pitfall="Failure Mode 3 — Compositional Admixture\nImmune/stromal transcripts and non-target\ntail outliers distort bulk linear correlations",
        eq=(
            r"$y_{\mathrm{INT}} \sim 1 + X\beta,\quad \beta \mid g,\sigma^2 \sim \mathcal{N}(0, g\sigma^2 (X^\top X)^{-1})$"
            "\n"
            r"$g \sim \mathrm{InvGamma}(\frac{1}{2}, \frac{r^2}{2}),\quad \mathrm{BF}_{21} = \frac{p(y\mid M_2)}{p(y\mid M_1)}$"
        ),
        metrics=(
            "• Outlier-robust Rank-INT + raw-scale sensitivity\n"
            "• Exact 4-model JZS comparison ($M_0, M_1, M_2, M_3$)\n"
            "• Posterior model probabilities $P(M_m \\mid \\mathrm{data})$\n"
            "• Gelman Bayesian $R^2$ & unique/shared variance"
        ),
        gate="Decision Gate 3: Flag compositional confounding\nif $\\log_{10}\\mathrm{BF}$(Admixture vs. Intrinsic) > +2.0",
    ),
]

for c in cols:
    x, w, col, bg = c["x"], c["w"], c["col"], c["bg"]
    # Outer card
    box(x, 32.5, w, 51.5, bg, col, lw=1.4, r=1.4)
    # Header pill
    box(x + 0.6, 77.6, w - 1.2, 5.8, col, col, lw=0.8, r=1.0, z=3)
    ax.text(x + w / 2, 81.3, c["hdr"], ha="center", va="center", fontsize=10.2, fontweight="bold", color="white", zorder=5)
    ax.text(x + w / 2, 78.9, c["sub"], ha="center", va="center", fontsize=7.6, color="#E8EEF5", zorder=5)

    # Pitfall sub-box
    box(x + 1.1, 67.2, w - 2.2, 8.8, "#FFF5F5", "#D98880", lw=0.9, r=0.8, z=3)
    ax.text(x + w / 2, 71.6, c["pitfall"], ha="center", va="center", fontsize=7.5, color="#78281F", linespacing=1.3, zorder=5)

    # Equations sub-box
    box(x + 1.1, 54.6, w - 2.2, 11.2, "white", "#CBD5E1", lw=0.9, r=0.8, z=3)
    ax.text(x + w / 2, 60.2, c["eq"], ha="center", va="center", fontsize=8.1, color=DARK, linespacing=1.55, zorder=5)

    # Metrics text
    ax.text(x + 1.5, 46.8, c["metrics"], ha="left", va="center", fontsize=7.5, color=DARK, linespacing=1.42, zorder=5)

    # Decision gate bar
    box(x + 1.1, 33.8, w - 2.2, 6.2, "#FFFFFF", col, lw=1.1, r=0.8, z=3)
    ax.text(x + w / 2, 36.9, c["gate"], ha="center", va="center", fontsize=7.3, fontweight="bold", color=col, linespacing=1.3, zorder=5)

# Arrows connecting layers horizontally and from top banner
arrow(16.8, 88.0, 16.8, 84.3, BLUE, lw=1.6)
arrow(50.0, 88.0, 50.0, 84.3, TEAL, lw=1.6)
arrow(83.2, 88.0, 83.2, 84.3, PURPLE, lw=1.6)
arrow(32.3, 60.2, 34.5, 60.2, NAVY, lw=1.8)
arrow(65.5, 60.2, 67.7, 60.2, NAVY, lw=1.8)

# Arrows down to PDAC benchmark triage strip
arrow(16.8, 32.5, 16.8, 28.0, BLUE, lw=1.6)
arrow(50.0, 32.5, 50.0, 28.0, TEAL, lw=1.6)
arrow(83.2, 32.5, 83.2, 28.0, PURPLE, lw=1.6)

# ── BOTTOM STRIP: PDAC MULTI-OMICS BENCHMARK TRIAGE OUTCOMES ──
box(1.5, 2.0, 97.0, 25.5, "#F9FAFB", NAVY, lw=1.5, r=1.4)
box(2.2, 22.4, 95.6, 4.3, NAVY, NAVY, lw=0.6, r=0.8, z=3)
ax.text(50.0, 24.55,
        "PDAC Multi-Omics Benchmark Demonstration (80,671 scRNA-seq Cells • 26,608 Full-Atlas pySCENIC • 5 Cohorts, n = 595 • Spatial & Proteomics)",
        ha="center", va="center", fontsize=8.8, fontweight="bold", color="white", zorder=5)

outcomes = [
    dict(
        x=2.6, w=30.0, badge="ARTIFACT REJECTED", bcol=RED, bg="#FDF2F2",
        title="Rare EMT-like Ductal Annotation",
        body=(
            "• 56.1% from 2 tumors (T12, T19); 40.2% CD68+\n"
            "• Naive pooling: +0.079 → Hier. Bayes: −0.226\n"
            "• $P(\\mu < 0) = 0.985$; $\\log_{10}\\mathrm{BF}_{\\mathrm{hier/pool}} = +4.12$\n"
            "• ICC = 0.870; lower FOSL1(+) & MYC(+) activity"
        ),
    ),
    dict(
        x=35.0, w=30.0, badge="MECHANISM VALIDATED", bcol=TEAL, bg="#EFFAF5",
        title="Conserved Malignant Regulon Core",
        body=(
            "• Full-atlas pySCENIC (26,608 cells; 227 regulons)\n"
            "• FOSL1(+), KLF2/3/5(+), MYC(+): $q = 1.08 \\times 10^{-6}$\n"
            "• ChIP-Atlas FOSL1 binding: 115/133 ($P = 1.87 \\times 10^{-5}$)\n"
            "• Prioritized for experimental perturbation"
        ),
    ),
    dict(
        x=67.4, w=30.0, badge="DECONFSURV ML SOTA", bcol=BLUE, bg="#EFF6FD",
        title="Orthogonalized Survival ML Rescue (n = 595)",
        body=(
            "• Raw PDAC8 fails (C = 0.550; CPTAC HR = 1.01)\n"
            "• Myeloid-driven: $\\log_{10}\\mathrm{BF}_{21} = +15.20$ (TCGA)\n"
            "• Deconf-PDAC8 rescues CPTAC (HR = 1.42, C = 0.60)\n"
            "• DeconfSurv SOTA: C = 0.637 (5/5 > 0.60; MCID 97.1%)"
        ),
    ),
]

for o in outcomes:
    box(o["x"], 3.4, o["w"], 17.8, o["bg"], o["bcol"], lw=1.2, r=1.0, z=3)
    box(o["x"] + 0.8, 17.5, 15.6, 2.9, o["bcol"], o["bcol"], lw=0.4, r=0.6, z=4)
    ax.text(o["x"] + 8.6, 18.95, o["badge"], ha="center", va="center", fontsize=6.9, fontweight="bold", color="white", zorder=5)
    ax.text(o["x"] + 1.0, 15.1, o["title"], ha="left", va="center", fontsize=8.4, fontweight="bold", color=DARK, zorder=5)
    ax.text(o["x"] + 1.0, 8.8, o["body"], ha="left", va="center", fontsize=7.3, color=DARK, linespacing=1.42, zorder=5)

# Footer note with package name
ax.text(98.5, 0.7, "Open-source deterministic Python package & ML engine: hbmsc v3.0.0 (HB-MSC + DeconfSurv; pip installable CLI & API; automated unit tests)",
        ha="right", va="center", fontsize=7.0, style="italic", color=MUTED)

out_pdf = REV / "Figure1_HBMSC_Architecture.pdf"
out_png = REV / "QA_Figure1_architecture.png"
fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.10)
fig.savefig(out_png, bbox_inches="tight", pad_inches=0.10, dpi=300)
plt.close(fig)
print("NEW FIGURE 1 ARCHITECTURE SAVED:", out_pdf, out_png)
