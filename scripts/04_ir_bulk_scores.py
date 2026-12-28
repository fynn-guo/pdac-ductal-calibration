# -*- coding: utf-8 -*-
"""04 - Bulk (TCGA-PAAD / QCMG) mapping of the ductal IR score and survival analyses.

Both cohorts go through the same path that mirrors the manuscript Figure-6 R script,
so the PDAC8 numbers reproduce *before* any IR number is interpreted:

  1. cohort via bulk_cohort.build_cohort() -> PDAC8 exactly as in R (mean of
     cohort-wide per-gene z over the 8 genes, z taken before survival filtering).
  2. anchor validation: re-run the manuscript models and compare PDAC8 HR / C-index
     with the Figure-6 values (TCGA adj HR 1.28; QCMG adj HR 1.43).
  3. IR score per patient = mean of per-gene z over G_IR (z within the final
     evaluable cohort; >=50% of genes must be observed); IR_orthogonal drops the
     G_IR genes that overlap the PDAC8 panel.
  4. Models (scores z-scored per cohort): IR; IR adj. PDAC8; IR adj. PDAC8 + clinical.
     C-index, median-split KM + logrank, and 24-month case/control ROC (the exact
     manuscript ROC definition).

Outputs (prefix TCGA / QCMG): {p}_patient_master.csv, {p}_expr_panel.csv,
{p}_cox_models.csv, {p}_cindex.csv, {p}_km_ir.csv, {p}_roc_24m.csv,
{p}_correlations.csv, {p}_ir_gene_qc.csv and (when both cohorts) IR_anchor_validation.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "config"))
import irm_cfg
import bulk_cohort as BC

GIR_PATH = os.path.join(irm_cfg.OUT, "G_IR_genes.txt")
CACHE = os.path.join(irm_cfg.RUN, "cache_cbio")


# ---------------------------------------------------------------- clinical cols
def clean_stage(x):
    out = []
    for v in pd.Series(x).fillna("").astype(str).str.strip().str.upper():
        v = v.replace("STAGE ", "")
        if v.endswith(("A", "B", "C")):
            v = v[:-1]
        if v.startswith("IV"):
            v = "IV"
        elif v.startswith("III"):
            v = "III"
        elif v.startswith("II"):
            v = "II"
        elif v == "I":
            v = "I"
        else:
            v = np.nan
        out.append(v)
    s = pd.Series(out, index=x.index)
    return s.astype("category") if s.notna().any() else s


def clean_grade(x):
    out = []
    for v in pd.Series(x).fillna("").astype(str).str.strip().str.upper():
        y = v.replace("G", "")
        if "1" in y:
            g = "G1"
        elif "2" in y:
            g = "G2"
        elif any(k in y for k in ("3", "4")):
            g = "G3/4"
        else:
            g = np.nan
        out.append(g)
    s = pd.Series(out, index=x.index)
    return s.astype("category") if s.notna().any() else s


def _pick(df, names):
    """Best non-null among candidate columns (patient plain first, then '_s')."""
    best, best_n = None, -1
    for c in names:
        if c in df.columns:
            s = df[c]
            n = int(s.notna().sum())
            if n > best_n:
                best, best_n = s, n
    return best


def enrich_clinical(df, key):
    df = df.copy()
    df["stage"] = clean_stage(_pick(df, ["AJCC_PATHOLOGIC_TUMOR_STAGE",
                                         "AJCC_PATHOLOGIC_TUMOR_STAGE_s"]))
    if key == "TCGA":
        df["grade"] = clean_grade(_pick(df, ["GRADE", "TUMOR_GRADE", "GRADE_s", "TUMOR_GRADE_s"]))
        a = _pick(df, ["HISTORY_NEOADJUVANT_TRTYN", "HISTORY_NEOADJUVANT_TRTYN_s"])
        b = _pick(df, ["RADIATION_THERAPY", "RADIATION_THERAPY_s"])
        a = a.fillna("").astype(str) if a is not None else pd.Series("", index=df.index)
        b = b.fillna("").astype(str) if b is not None else pd.Series("", index=df.index)
        tr = a + ";" + b
        df["therapy"] = np.where(tr.str.upper().str.contains("YES"), "Any recorded", "None/unknown")
    else:
        df["grade"] = clean_grade(_pick(df, ["TUMOR_GRADE", "GRADE", "TUMOR_GRADE_s", "GRADE_s"]))
        df["therapy"] = "Unavailable"
    return df


def usable_covars(df):
    covars = []
    for v in ("age", "sex", "stage", "grade", "therapy"):
        if v not in df.columns:
            continue
        s = df[v].dropna()
        if len(s) >= 20 and s.nunique() > 1:
            covars.append(v)
    return covars


def zscore(df, col):
    c = df[col].astype(float)
    return (c - c.mean()) / (c.std(ddof=1))


def ir_score_from_expr(df, gene_list, label):
    """Mean of per-gene z over gene_list, z within cohort rows (>=50% genes needed)."""
    present = [g for g in dict.fromkeys(gene_list) if g in df.columns]
    Z = {}
    for g in present:
        v = pd.to_numeric(df[g], errors="coerce")
        sd = v.std(ddof=1)
        if sd is None or not np.isfinite(sd) or sd == 0:
            continue
        Z[g] = (v - v.mean()) / sd
    if not Z:
        df[label] = np.nan
        return df, []
    mat = pd.DataFrame(Z, index=df.index)
    need = max(1, int(0.5 * mat.shape[1]))
    score = mat.mean(axis=1)
    score[mat.notna().sum(axis=1) < need] = np.nan
    df[label] = score
    return df, sorted(Z.keys())


# ------------------------------------------------------------------ statistics
def c_index_harrell(time, event, risk):
    """Harrell's C; higher risk = earlier event (R's 1 - survival::concordance)."""
    time = np.asarray(time, float)
    event = np.asarray(event, int)
    risk = np.asarray(risk, float)
    n = len(time)
    conc = tot = 0
    for i in range(n):
        for j in range(i + 1, n):
            ti, tj = time[i], time[j]
            if ti == tj:
                continue
            if ti < tj and event[i] == 1:
                r_a, r_b = risk[i], risk[j]
            elif tj < ti and event[j] == 1:
                r_a, r_b = risk[j], risk[i]
            else:
                continue
            tot += 1
            if r_a > r_b:
                conc += 1
            elif r_a == r_b:
                conc += 0.5
    return conc / tot if tot else np.nan


def roc_auc_24m(time, event, marker, t0=24):
    """Case/control AUC exactly as manuscript roc_at_time()."""
    time = np.asarray(time, float)
    event = np.asarray(event, int)
    marker = np.asarray(marker, float)
    keep = ~np.isnan(time) & ~np.isnan(event) & ~np.isnan(marker) & ((time >= t0) | (event == 1))
    time, event, marker = time[keep], event[keep], marker[keep]
    y = np.where((event == 1) & (time <= t0), 1, 0)
    if len(np.unique(y)) < 2:
        return np.nan, int(len(y)), int(y.sum())
    ord_ = np.argsort(-marker, kind="mergesort")
    y = y[ord_]
    tp = np.cumsum(y == 1)
    fp = np.cumsum(y == 0)
    ncase, nctrl = int(y.sum()), int(len(y) - y.sum())
    tpr = np.concatenate([[0], tp / ncase, [1]])
    fpr = np.concatenate([[0], fp / nctrl, [1]])
    auc = float(np.sum(np.diff(fpr) * (tpr[:-1] + tpr[1:]) / 2))
    return auc, int(len(y)), ncase


# ---------------------------------------------------------------- model engine
def x_names(df, score_col, covars):
    """Column specs: continuous covariates (age, PDAC8_z, IR_z, ...) enter as-is;
    categorical covariates become one-hot 'v::cat' dummies (first sorted level dropped)."""
    cols = [score_col] if score_col is not None else []
    for v in covars:
        if pd.api.types.is_numeric_dtype(df[v]):
            cols.append(v)
        else:
            cats = sorted(df[v].dropna().unique())
            cols += [f"{v}::{c}" for c in cats[1:]]
    return cols


def build_X(df, cols):
    out = {}
    for c in cols:
        if c == "age":
            out["age"] = pd.to_numeric(df["age"], errors="coerce")
        elif c in df.columns and c not in ("time_months", "event"):
            out[c] = df[c]
        elif "::" in c:
            v, cat = c.split("::", 1)
            d = (df[v].astype(str) == cat).astype(float)
            d[df[v].isna()] = np.nan      # missing factor level -> drop the row
            out[c] = d
        else:
            out[c] = df[c]
    X = pd.DataFrame(out, index=df.index)
    X["time_months"] = df["time_months"].astype(float)
    X["event"] = df["event"].astype(int)
    return X.dropna()


def fit_model(df, key, label, score_col, covars, require_events=5):
    from lifelines import CoxPHFitter
    cols = x_names(df, score_col, covars)
    if len(cols) == 0:
        return None
    X = build_X(df, cols)
    if len(X) < 10 or int(X["event"].sum()) < require_events:
        return None
    # mirror survival::coxph(singular.ok=TRUE): drop zero-variance columns and
    # one-hot dummies with <4 carriers before fitting (lifelines otherwise raises).
    drop = [c for c in X.columns if c not in ("time_months", "event")
            and (X[c].std(ddof=0) == 0 or ("::" in c and int((X[c] == 1).sum()) < 4))]
    if drop:
        X = X.drop(columns=drop)
        print(f"  [{label}] dropped low-information columns: {drop}")
    cph = CoxPHFitter().fit(X, duration_col="time_months", event_col="event")
    summ = cph.summary
    rows = []
    for term in cph.params_.index:
        rows.append({"cohort": key, "model": label, "term": term,
                     "n": int(len(X)), "events": int(X["event"].sum()),
                     "HR": float(np.exp(cph.params_[term])),
                     "CI_low": float(np.exp(cph.confidence_intervals_.loc[term, "95% lower-bound"])),
                     "CI_high": float(np.exp(cph.confidence_intervals_.loc[term, "95% upper-bound"])),
                     "P": float(summ.loc[term, "p"])})
    lp = np.log(np.asarray(cph.predict_partial_hazard(X)))
    return pd.DataFrame(rows), X, lp


def logrank_median(df, col):
    from lifelines.statistics import logrank_test
    med = float(df[col].median())
    hi = df[col] >= med
    lr = logrank_test(df.loc[hi, "time_months"], df.loc[~hi, "time_months"],
                      event_observed_A=df.loc[hi, "event"],
                      event_observed_B=df.loc[~hi, "event"])
    return {"n_high": int(hi.sum()), "n_low": int((~hi).sum()),
            "median": med, "logrank_p": float(lr.p_value)}


# -------------------------------------------------------------------- pipeline
def run_cohort(key, gir_genes):
    print(f"\n========== {key} ==========")
    df = BC.build_cohort(key, gir_genes, irm_cfg.PDAC8_GENES, CACHE)
    df = enrich_clinical(df, key)
    print(f"evaluable patients n={len(df)}, events={int(df['event'].sum())}")
    # Retain source scale in exported panels. Transform only linear RSEM for scoring.
    genes = [c for c in df if c in gir_genes or c in irm_cfg.PDAC8_GENES]
    raw_panel = df[["patientId", "sampleId"] + genes].copy()
    if key == "TCGA":
        if df[genes].min().min() < 0:
            raise ValueError("Expected linear RSEM in TCGA panel")
        df[genes] = np.log2(1 + df[genes])
    panel = df[irm_cfg.PDAC8_GENES]
    if panel.isna().any().any() or (panel.std() == 0).any():
        raise ValueError("Incomplete or constant PDAC8 marker")
    df["PDAC8_score"] = ((panel - panel.mean()) / panel.std()).mean(axis=1)
    df["PDAC8_z"] = zscore(df, "PDAC8_score")

    df, gir_present = ir_score_from_expr(df, gir_genes, "IR_score")
    ov = sorted(set(gir_present) & set(irm_cfg.PDAC8_GENES))
    df, orth_present = ir_score_from_expr(df, [g for g in gir_genes if g not in ov],
                                          "IR_score_orth")
    df["IR_z"] = zscore(df, "IR_score")
    print(f"G_IR: {len(gir_genes)} panel, {len(gir_present)} present in {key}; "
          f"overlap with PDAC8 = {ov if ov else 'none'}")
    print(f"IR_score non-missing {df['IR_score'].notna().sum()}/{len(df)}; "
          f"IR_orth non-missing {df['IR_score_orth'].notna().sum()}/{len(df)}")

    covars = usable_covars(df)
    print(f"clinical covariates used: {covars or 'none'}")
    models = [
        ("score", "PDAC8_z", []),
        ("clinical", None, covars),
        ("combined", "PDAC8_z", covars),
        ("IR", "IR_z", []),
        ("IR_adj_PDAC8", "IR_z", ["PDAC8_z"]),
        ("IR_PDAC8_clin", "IR_z", ["PDAC8_z"] + covars),
    ]
    if "stage" in covars:
        models.insert(1, ("stage", None, ["stage"]))

    cox_rows, fits = [], {}
    for label, sc, cv in models:
        res = fit_model(df, key, label, sc, cv)
        if res is None:
            print(f"  [skip] {label}: too few rows/events")
            continue
        rows, X, lp = res
        cox_rows.append(rows)
        fits[label] = (X, lp)
    cox = pd.concat(cox_rows, ignore_index=True) if cox_rows else pd.DataFrame()

    cindex = pd.DataFrame([{"cohort": key, "model": lab, "C_index":
                            c_index_harrell(X["time_months"], X["event"], lp),
                            "n": int(len(X)), "events": int(X["event"].sum())}
                           for lab, (X, lp) in fits.items()])
    roc = pd.DataFrame([{"cohort": key, "model": lab,
                         "AUC_24m": roc_auc_24m(X["time_months"].values, X["event"].values, lp)[0],
                         "n": int(len(X)),
                         "n_cases_24m": roc_auc_24m(X["time_months"].values, X["event"].values, lp)[2]}
                        for lab, (X, lp) in fits.items()])

    km_row = {}
    if df["IR_z"].notna().sum() >= 10:
        km_row = {"cohort": key, **logrank_median(df, "IR_z")}

    cor = []
    for a, b in [("PDAC8_z", "IR_z"), ("PDAC8_z", "IR_score_orth"), ("IR_z", "IR_score_orth")]:
        s = df[[a, b]].dropna()
        if len(s) >= 8:
            rho, p = stats.spearmanr(s[a], s[b])
            cor.append({"cohort": key, "var1": a, "var2": b, "n": int(len(s)),
                        "spearman_rho": rho, "pvalue": p})
    corr = pd.DataFrame(cor)

    # ---- write outputs ----
    gene_cols = [c for c in df.columns if c in gir_genes or c in irm_cfg.PDAC8_GENES]
    raw_panel.to_csv(
        os.path.join(irm_cfg.OUT, f"{key}_expr_panel.csv"), index=False)
    master_cols = ["patientId", "sampleId", "time_months", "event", "age", "sex",
                   "stage_raw", "stage", "grade", "therapy", "dataset",
                   "PDAC8_score", "PDAC8_z", "IR_score", "IR_z", "IR_score_orth"]
    df[master_cols].to_csv(os.path.join(irm_cfg.OUT, f"{key}_patient_master.csv"), index=False)
    cox.to_csv(os.path.join(irm_cfg.OUT, f"{key}_cox_models.csv"), index=False)
    cindex.to_csv(os.path.join(irm_cfg.OUT, f"{key}_cindex.csv"), index=False)
    roc.to_csv(os.path.join(irm_cfg.OUT, f"{key}_roc_24m.csv"), index=False)
    corr.to_csv(os.path.join(irm_cfg.OUT, f"{key}_correlations.csv"), index=False)
    if km_row:
        pd.DataFrame([km_row]).to_csv(os.path.join(irm_cfg.OUT, f"{key}_km_ir.csv"), index=False)
    pd.DataFrame([{"cohort": key, "G_IR_panel_n": len(gir_genes),
                   "G_IR_present_n": len(gir_present),
                   "G_IR_overlap_PDAC8": ";".join(ov) if ov else ""}]).to_csv(
        os.path.join(irm_cfg.OUT, f"{key}_ir_gene_qc.csv"), index=False)

    print("\nCox (HR of interest):")
    sel = cox[cox["term"].eq("IR_z") | cox["term"].eq("PDAC8_z")]
    print(sel.to_string(index=False) if len(sel) else "  none")
    print("\nC-index:")
    print(cindex.to_string(index=False))
    print("\nROC 24m:")
    print(roc.to_string(index=False))
    if km_row:
        print(f"\nKM IR median split: logrank p = {km_row['logrank_p']}")
    print("\nCorrelations:")
    print(corr.to_string(index=False))
    return df, cox, cindex


def anchor_validate(all_cox, all_cindex):
    exp = {"TCGA": dict(HR=1.28, C_score=0.584, C_comb=0.635),
           "QCMG": dict(HR=1.43, C_score=None, C_comb=None)}
    rows = []
    for key, e in exp.items():
        cox, cid = all_cox[key], all_cindex[key]

        def hr_of(model):
            sub = cox[(cox["model"] == model) & (cox["term"] == "PDAC8_z")]
            return sub.iloc[0]["HR"] if len(sub) else np.nan

        def c_of(model):
            sub = cid[cid["model"] == model]
            return sub.iloc[0]["C_index"] if len(sub) else np.nan

        def close(v, ref):
            return pd.notna(v) and ref is not None and pd.notna(ref) and abs(v - ref) < (0.15 * ref if "HR" else 0.05)

        hr_comb, c_score, c_comb = hr_of("combined"), c_of("score"), c_of("combined")
        rows.append({"cohort": key,
                     "manuscript_adj_HR": e["HR"], "repro_adj_HR": hr_comb,
                     "manuscript_C_score": e["C_score"], "repro_C_score": c_score,
                     "manuscript_C_combined": e["C_comb"], "repro_C_combined": c_comb,
                     "HR_pass": pd.notna(hr_comb) and abs(hr_comb - e["HR"]) / e["HR"] < 0.15,
                     "C_score_pass": (e["C_score"] is None) or (pd.notna(c_score) and abs(c_score - e["C_score"]) < 0.05),
                     "C_combined_pass": (e["C_comb"] is None) or (pd.notna(c_comb) and abs(c_comb - e["C_comb"]) < 0.05)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="both", choices=["TCGA", "QCMG", "both"])
    args = ap.parse_args()
    with open(GIR_PATH) as fh:
        gir = [l.strip() for l in fh if l.strip()]
    print(f"G_IR genes: {len(gir)}")
    cohorts = ["TCGA", "QCMG"] if args.cohort == "both" else [args.cohort]
    all_cox, all_cindex = {}, {}
    for c in cohorts:
        _, cox, cindex = run_cohort(c, gir)
        all_cox[c], all_cindex[c] = cox, cindex
    if len(cohorts) == 2:
        av = anchor_validate(all_cox, all_cindex)
        av.to_csv(os.path.join(irm_cfg.OUT, "IR_anchor_validation.csv"), index=False)
        print("\n=== PDAC8 anchor validation (vs manuscript Figure-6) ===")
        print(av.to_string(index=False))
    print("\nWrote outputs to", irm_cfg.OUT)


if __name__ == "__main__":
    main()
