# -*- coding: utf-8 -*-
"""05 - Single-sample immune-state enrichment (ssGSEA) and IR x immune associations.

Runs after 04 (needs {cohort}_patient_master.csv).  For each evaluable patient a
per-sample ssGSEA enrichment is computed for each curated immune-state gene set,
ranking that cohort's FULL transcriptome:

  * TCGA : local matrix results/Fig6/PAAD/TCGA.PAAD.sampleMap_HiSeqV2.gz
  * QCMG : full matrix fetched from cBioPortal (attempted once, cached); on failure
    the cohort degrades to mean-z program scores and is flagged in ssgsea_status.csv.

ssGSEA closed form (Barbie 2009 two-walk enrichment): with r_i the ascending rank
(1..N) of gene i among N expressed genes and S the set (size L),
    W = sum_{i in S} r_i
    ES = sum_{i in S}(r_i)^2 / W  -  (N(N+1)/2 - W) / (N - L)

Outputs: immune_state_gene_sets.csv, {c}_ssgsea_immune_scores.csv,
{c}_ssgsea_gene_presence.csv, ssgsea_status.csv, ssgsea_correlations.csv,
ssgsea_cox.csv
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "config"))
import irm_cfg
import bulk_cohort as BC

CACHE = os.path.join(irm_cfg.RUN, "cache_cbio")
MIN_SET_PRESENT = 5
MIN_N_GENES = 8000


def dump_gene_sets():
    rows = []
    for name, (genes, ref, pool) in irm_cfg.IMMUNE_GENE_SETS.items():
        for g in genes:
            rows.append({"set": name, "gene": g, "reference": ref,
                         "singlecell_pool": pool})
    pd.DataFrame(rows).to_csv(os.path.join(irm_cfg.OUT, "immune_state_gene_sets.csv"),
                              index=False)
    return {name: list(genes) for name, (genes, _, _) in irm_cfg.IMMUNE_GENE_SETS.items()}


# ------------------------------------------------------------- matrix loads
def read_tcga_matrix():
    df = pd.read_csv(irm_cfg.TCGA_MATRIX, sep="\t", compression="gzip")
    df = df.set_index(df.columns[0])
    df.columns = [str(c) for c in df.columns]
    return df[~df.index.duplicated(keep="first")]


def fetch_qcmg_full_matrix():
    """Full QCMG transcriptome (gene x sample), cached as float32 npz after one fetch."""
    cache_mat = os.path.join(CACHE, "qcmg_full_matrix.npz")
    cache_genes = os.path.join(CACHE, "qcmg_full_matrix.genes.json")
    if os.path.exists(cache_mat) and os.path.exists(cache_genes):
        z = np.load(cache_mat)
        genes = json.load(open(cache_genes))
        samples = list(z["samples"])
        return pd.DataFrame(z["mat"], index=genes, columns=samples)
    try:
        import requests
        profile = BC.COHORTS["QCMG"]["profile"]
        sample_list = BC.COHORTS["QCMG"]["sample_list"]
        url = f"molecular-profiles/{profile}/molecular-data/fetch?projection=DETAILED"
        # no molecularProfileId key and no gene list -> full-profile dump (this cBio
        # portal rejects molecularProfileId in the body with a 400).
        r = requests.post(f"{BC.CBIO}/{url}",
                          json={"sampleListId": sample_list}, timeout=1200)
        if r.status_code != 200:
            print("  [QCMG] full fetch failed:", r.status_code, r.text[:150])
            return None
        obj = r.json()
    except Exception as exc:                    # noqa: BLE001
        print("  [QCMG] full fetch failed:", exc)
        return None
    rows = []
    for d in obj:
        g = d.get("gene")
        sym = g.get("hugoGeneSymbol") if isinstance(g, dict) else None
        rows.append({"sampleId": d.get("sampleId"), "gene": sym,
                     "value": pd.to_numeric(d.get("value"), errors="coerce")})
    df = pd.DataFrame(rows).dropna(subset=["gene", "sampleId", "value"])
    if df.empty or df["gene"].nunique() < MIN_N_GENES:
        print(f"  [QCMG] full fetch returned too few genes "
              f"({df['gene'].nunique() if not df.empty else 0}); degrading")
        return None
    wide = df.pivot(index="gene", columns="sampleId", values="value").sort_index()
    mat = wide.to_numpy(dtype="float32")
    os.makedirs(CACHE, exist_ok=True)
    np.savez_compressed(cache_mat, mat=mat,
                        samples=np.asarray(wide.columns, dtype=str))
    with open(cache_genes, "w") as fh:
        json.dump(list(wide.index), fh)
    print(f"  [QCMG] cached full matrix: {wide.shape[0]} genes x {wide.shape[1]} samples")
    return wide


def subset_to_patients(expr_gene_x_sample, master):
    """Keep columns whose sampleId is in the master; return samples x genes (index=sampleId)."""
    avail = set(expr_gene_x_sample.columns.astype(str))
    keep = master[["patientId", "sampleId"]].copy()
    keep["sampleId"] = keep["sampleId"].astype(str)
    keep = keep[keep["sampleId"].isin(avail)].drop_duplicates("sampleId")
    sub = expr_gene_x_sample[keep["sampleId"]]
    out = sub.T
    out = out.loc[~out.index.duplicated(keep="first")]
    return out, keep.set_index("sampleId")["patientId"].to_dict()


def ssgsea_scores(samp_x_gene, gene_names, sets, need=MIN_SET_PRESENT):
    N = samp_x_gene.shape[1]
    vals = samp_x_gene.to_numpy(dtype=float)
    # rank each sample once (ascending 1..N); reuse across all gene sets
    ranks = np.empty_like(vals)
    for s, row in enumerate(vals):
        ranks[s] = stats.rankdata(row, method="average")
    r_up = ranks                     # (samples, N)
    scores = {}
    for set_name, genes in sets.items():
        present = list(dict.fromkeys(g for g in genes if g in gene_names))
        if len(present) < need:
            scores[set_name] = np.full(samp_x_gene.shape[0], np.nan)
            continue
        col = [gene_names.index(g) for g in present]
        R = r_up[:, col]
        w = R.sum(axis=1)
        L = len(present)
        es = np.full(samp_x_gene.shape[0], np.nan)
        ok = (w > 0) & (N - L > 0)
        es[ok] = ((R[ok] ** 2).sum(axis=1) / w[ok] -
                  (N * (N + 1) / 2.0 - w[ok]) / (N - L))
        scores[set_name] = es
    return pd.DataFrame(scores, index=samp_x_gene.index)


def per_cohort(key, master, sets):
    if key == "TCGA":
        m = read_tcga_matrix()
        mode = "full_matrix"
    else:
        m = fetch_qcmg_full_matrix()
        if m is None:
            return None, dict(cohort=key, mode="degraded", ok=False)
        mode = "cbio_full"
    gene_names = list(m.index)
    sxg, pid_map = subset_to_patients(m, master)
    if sxg.shape[1] < MIN_N_GENES or sxg.shape[0] == 0:
        return None, dict(cohort=key, mode="degraded",
                          n_genes=int(sxg.shape[1]), n_patients=int(sxg.shape[0]), ok=False)
    sc = ssgsea_scores(sxg, gene_names, sets)
    sc = sc.reset_index().rename(columns={"index": "sampleId"})
    sc["patientId"] = sc["sampleId"].map(pid_map)
    merged = sc[["patientId", "sampleId"] + [c for c in sc.columns if c in sets]]
    merged.to_csv(os.path.join(irm_cfg.OUT, f"{key}_ssgsea_immune_scores.csv"), index=False)
    pd.DataFrame([{"set": s, "n_set": len(g),
                   "n_present": int(sum(x in gene_names for x in g))}
                  for s, g in sets.items()]).to_csv(
        os.path.join(irm_cfg.OUT, f"{key}_ssgsea_gene_presence.csv"), index=False)
    print(f"  {key}: ssGSEA over {len(gene_names)} genes, {len(merged)} patients")
    return merged, dict(cohort=key, mode=mode, n_genes=int(sxg.shape[1]),
                        n_patients=int(len(merged)), ok=True)


def cox_adj_ir(master, merged, score_col, key):
    from lifelines import CoxPHFitter
    d = master[["patientId", "time_months", "event", "IR_z"]].merge(
        merged[["patientId", score_col]], on="patientId", how="inner").dropna().copy()
    if len(d) < 20 or d["event"].sum() < 5 or d[score_col].nunique() < 3:
        return []
    for c in ("IR_z", score_col):
        d[c] = (d[c] - d[c].mean()) / (d[c].std(ddof=1))
    X = d[["IR_z", score_col, "time_months", "event"]]
    cph = CoxPHFitter().fit(X, duration_col="time_months", event_col="event")
    summ = cph.summary
    rows = []
    for term in cph.params_.index:
        rows.append({"cohort": key, "model": "adj_IR", "immune_state": score_col,
                     "term": term, "n": int(len(X)), "events": int(X["event"].sum()),
                     "HR": float(np.exp(cph.params_[term])),
                     "CI_low": float(np.exp(cph.confidence_intervals_.loc[term, "95% lower-bound"])),
                     "CI_high": float(np.exp(cph.confidence_intervals_.loc[term, "95% upper-bound"])),
                     "P": float(summ.loc[term, "p"])})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="both", choices=["TCGA", "QCMG", "both"])
    args = ap.parse_args()
    sets = dump_gene_sets()
    cohorts = ["TCGA", "QCMG"] if args.cohort == "both" else [args.cohort]

    status_rows, cor_rows, cox_rows = [], [], []
    for key in cohorts:
        mp = os.path.join(irm_cfg.OUT, f"{key}_patient_master.csv")
        if not os.path.exists(mp):
            print(f"  [skip] {key}: run 04 first (no {os.path.basename(mp)})")
            continue
        master = pd.read_csv(mp)
        merged, st = per_cohort(key, master, sets)
        status_rows.append(st)
        if not st["ok"]:
            continue
        for sname in [c for c in merged.columns if c in sets]:
            s = merged[["patientId", sname]].merge(
                master[["patientId", "IR_z", "PDAC8_z"]], on="patientId").dropna()
            for base in ("IR_z", "PDAC8_z"):
                if len(s) >= 8 and s[sname].nunique() > 3:
                    rho, p = stats.spearmanr(s[base], s[sname])
                    cor_rows.append({"cohort": key, "immune_state": sname, "vs": base,
                                     "n": int(len(s)), "spearman_rho": rho, "pvalue": p})
            cox_rows += cox_adj_ir(master, merged, sname, key)

    pd.DataFrame(status_rows).to_csv(os.path.join(irm_cfg.OUT, "ssgsea_status.csv"), index=False)
    if cor_rows:
        pd.DataFrame(cor_rows).to_csv(os.path.join(irm_cfg.OUT, "ssgsea_correlations.csv"),
                                      index=False)
    if cox_rows:
        pd.DataFrame(cox_rows).to_csv(os.path.join(irm_cfg.OUT, "ssgsea_cox.csv"), index=False)
    print("\n=== ssGSEA status ===")
    print(pd.DataFrame(status_rows).to_string(index=False))
    print("\nWrote outputs to", irm_cfg.OUT)


if __name__ == "__main__":
    main()
