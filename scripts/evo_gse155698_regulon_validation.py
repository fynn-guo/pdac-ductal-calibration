#!/usr/bin/env python3
"""
External Single-Cell Cohort GSE155698 (6,792 Strictly Gated Epithelial Cells, 20 Specimens)
Independent Cross-Cohort Replication of Full-Atlas pySCENIC Regulons (227 Regulons).
"""
import ast
import glob
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import stats
from sklearn.metrics import roc_auc_score

REV = Path("/data3/FynnGuo/projects/pancreatic_biomarker_project_2026-02-24/Revision_2026-12-26")

def parse_regulons(reg_csv):
    """Parse pySCENIC reg.csv (3-row multi-header) into dict: 'TF(+)' -> set of target genes."""
    df = pd.read_csv(reg_csv, header=[0, 1], index_col=[0, 1])
    # TargetGenes column holds stringified list of (gene, weight) tuples
    tg_col = [c for c in df.columns if "TargetGenes" in str(c)][0]
    regs = {}
    for (tf, _), row in df.iterrows():
        key = f"{tf}(+)"
        try:
            pairs = ast.literal_eval(str(row[tg_col]))
            genes = [g for g, _ in pairs]
        except Exception:
            genes = []
        if key not in regs:
            regs[key] = set()
        regs[key].update(genes)
        regs[key].add(tf)
    return regs

def fast_aucell_score(X_dense, var_to_idx, reg_genes_list, top_frac=0.05):
    """
    Exact pySCENIC-style AUCell recovery score (top 5% expressed genes per cell)
    vectorized across cells. Returns matrix (n_cells, n_regulons).
    """
    n_cells, n_genes = X_dense.shape
    n_top = max(int(round(n_genes * top_frac)), 50)
    # Rank genes descending per cell (argsorted top n_top indices)
    # Using argpartition for speed, then sort top n_top
    top_idx = np.argpartition(-X_dense, n_top, axis=1)[:, :n_top]
    top_vals = np.take_along_axis(X_dense, top_idx, axis=1)
    ord_local = np.argsort(-top_vals, axis=1)
    ranked_top = np.take_along_axis(top_idx, ord_local, axis=1)  # (n_cells, n_top)

    # For each cell, weight of rank r (0..n_top-1) in recovery AUC is (n_top - r) / (n_top * min(|G|, n_top))
    weights_pos = (n_top - np.arange(n_top, dtype=np.float32))  # (n_top,)
    # Build cell x gene sparse weight matrix implicitly via lookup
    # Faster: map each regulon to boolean membership vector of length n_genes
    scores = np.zeros((n_cells, len(reg_genes_list)), dtype=np.float32)
    for r_i, g_idxs in enumerate(reg_genes_list):
        if len(g_idxs) == 0:
            continue
        mask_g = np.zeros(n_genes, dtype=np.bool_)
        mask_g[g_idxs] = True
        hits = mask_g[ranked_top]  # (n_cells, n_top)
        denom = float(n_top * min(len(g_idxs), n_top))
        scores[:, r_i] = (hits @ weights_pos) / denom
    return scores

def main():
    os.chdir(REV)
    full_regs = pd.read_csv(REV / "full_regulons.csv").set_index("regulon")
    reg_dict = parse_regulons(REV / "reg.csv")
    reg_names = [r for r in full_regs.index if r in reg_dict]
    print(f"Matched {len(reg_names)} / {len(full_regs)} full-atlas pySCENIC regulons from reg.csv", flush=True)

    # Load all 20 GSE155698 specimens with exact strict epithelial/leukocyte gating
    adatas = []
    for folder in sorted(glob.glob("ext/*TISSUE*/")):
        f = folder.rstrip("/")
        dirs = [u for u in glob.glob(folder + "*") if os.path.isdir(u)]
        a = sc.read_10x_mtx(dirs[0]) if dirs else sc.read_10x_h5(glob.glob(folder + "*.h5")[0])
        a.var_names_make_unique()
        sc.pp.filter_cells(a, min_genes=201)
        mt = a[:, a.var_names.str.startswith("MT-")].X.sum(1).A1 / np.maximum(a.X.sum(1).A1, 1.0)
        epi = a[:, [g for g in ["EPCAM", "KRT19", "KRT8", "KRT18"] if g in a.var_names]].X.getnnz(1) >= 2
        imm = a[:, [g for g in ["PTPRC", "CD68", "CD3D"] if g in a.var_names]].X.getnnz(1) > 0
        a = a[epi & (~imm) & (mt < 0.20)].copy()
        if len(a) == 0:
            continue
        sc.pp.normalize_total(a, target_sum=1e4)
        sc.pp.log1p(a)
        a.obs["sample"] = f.split("/")[1]
        adatas.append(a)

    adata = sc.concat(adatas, join="inner")
    print(f"GSE155698 strictly gated epithelial matrix: {adata.shape}", flush=True)
    var_to_idx = {g: i for i, g in enumerate(adata.var_names)}
    reg_gene_idxs = [[var_to_idx[g] for g in reg_dict[r] if g in var_to_idx] for r in reg_names]

    X_dense = adata.X.toarray().astype(np.float32) if hasattr(adata.X, "toarray") else np.asarray(adata.X, dtype=np.float32)
    auc_mat = fast_aucell_score(X_dense, var_to_idx, reg_gene_idxs, top_frac=0.05)

    auc_df = pd.DataFrame(auc_mat, index=adata.obs_names, columns=reg_names)
    auc_df["sample"] = adata.obs["sample"].values
    # Merge paired 11A/11B unit identically to external.py -> 16 PDAC tumor units vs 3 Adjacent Normal units
    auc_df["unit"] = auc_df["sample"].str.replace("11[AB]", "11", regex=True)
    unit_means = auc_df.drop(columns=["sample"]).groupby("unit").mean()
    is_tumor = unit_means.index.str.startswith("PDAC").values

    # Evaluate all 227 regulons: specimen-level Tumor vs Adjacent + cell-level + cross-cohort concordance!
    rows = []
    cell_is_tum = adata.obs["sample"].str.startswith("PDAC").values
    for r in reg_names:
        vt = unit_means.loc[is_tumor, r].values
        vn = unit_means.loc[~is_tumor, r].values
        delta_unit = float(np.median(vt) - np.median(vn))
        mean_diff = float(np.mean(vt) - np.mean(vn))
        auc_sep = float(roc_auc_score(is_tumor.astype(int), unit_means[r].values))
        _, p_u = stats.mannwhitneyu(vt, vn, alternative="two-sided")
        # Cell-level Mann-Whitney & Cohen d
        ct = auc_df.loc[cell_is_tum, r].values
        cn = auc_df.loc[~cell_is_tum, r].values
        _, p_cell = stats.mannwhitneyu(ct, cn, alternative="two-sided")
        cra_delta = float(full_regs.loc[r, "delta"])
        cra_q = float(full_regs.loc[r, "q"])
        rows.append({
            "regulon": r,
            "n_targets_matched": len(reg_gene_idxs[reg_names.index(r)]),
            "CRA_mal_vs_norm_delta": cra_delta,
            "CRA_q": cra_q,
            "GSE155698_unit_median_delta": delta_unit,
            "GSE155698_unit_mean_delta": mean_diff,
            "GSE155698_unit_AUC": auc_sep,
            "GSE155698_unit_p": float(p_u),
            "GSE155698_cell_delta": float(np.mean(ct) - np.mean(cn)),
            "GSE155698_cell_p": float(p_cell),
            "same_direction": bool(np.sign(cra_delta) == np.sign(delta_unit)),
        })

    rep_df = pd.DataFrame(rows)
    rep_df.to_csv(REV / "evo_gse155698_regulon_replication.csv", index=False)

    # Global cross-cohort concordance across all 227 regulons & significant regulons (CRA q < 0.01)
    rho_all, p_all = stats.spearmanr(rep_df["CRA_mal_vs_norm_delta"], rep_df["GSE155698_unit_median_delta"])
    sig_sub = rep_df[rep_df["CRA_q"] < 0.01]
    rho_sig, p_sig = stats.spearmanr(sig_sub["CRA_mal_vs_norm_delta"], sig_sub["GSE155698_unit_median_delta"])
    dir_agree_sig = float(sig_sub["same_direction"].mean())

    key_regs = ["FOSL1(+)", "KLF2(+)", "KLF3(+)", "KLF5(+)", "MYC(+)", "BATF(+)", "PPARG(+)", "SPDEF(+)", "HNF4A(+)", "ATF1(+)", "CDX2(+)"]
    print(f"\n=== GSE155698 EXTERNAL REGULON REPLICATION ({len(adata)} epithelial cells; 16 tumor vs 3 adj units) ===")
    print(f"All 227 regulons cross-cohort Spearman rho = {rho_all:+.3f} (P = {p_all:.2e})")
    print(f"CRA q<0.01 regulons (n={len(sig_sub)}): Spearman rho = {rho_sig:+.3f} (P = {p_sig:.2e}), directional agreement = {100*dir_agree_sig:.1f}%")
    print(rep_df[rep_df["regulon"].isin(key_regs)][
        ["regulon", "CRA_mal_vs_norm_delta", "GSE155698_unit_median_delta", "GSE155698_unit_AUC", "GSE155698_cell_p", "same_direction"]
    ].to_string(index=False))

    summary = {
        "n_cells_gse155698": int(len(adata)),
        "n_tumor_units": int(is_tumor.sum()),
        "n_adj_units": int((~is_tumor).sum()),
        "n_regulons_tested": len(rep_df),
        "spearman_rho_all": float(rho_all), "spearman_p_all": float(p_all),
        "n_cra_sig_q001": int(len(sig_sub)),
        "spearman_rho_sig": float(rho_sig), "spearman_p_sig": float(p_sig),
        "directional_agreement_sig": dir_agree_sig,
    }
    (REV / "evo_gse155698_replication_summary.json").write_text(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
