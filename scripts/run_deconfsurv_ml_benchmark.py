#!/Users/fenn/anaconda3/bin/python
# -*- coding: utf-8 -*-
"""
DeconfSurv: Orthogonalized Domain-Invariant Survival Representation Learner
===========================================================================
Strict 5-Cohort Leave-One-Cohort-Out (LOCO) Cross-Validation Benchmark (n = 595, 374 deaths)
comparing 8 survival models + 3 ablations with ZERO test-cohort leakage:

  Published Benchmarks (Zero Retraining):
    1. Raw PDAC8 (8-gene inflammatory ductal panel)
    2. Moffitt Basal-like (Nat Genet 2015)
    3. PurIST (Single-sample clinical gold standard, Rashid et al. CCR 2020)

  Trained ML / Deep Learning Baselines (Strict 4-Cohort Train -> Held-Out 5th Cohort Test):
    4. Lasso-Cox (L1 Cox on 129 curated single-sample rank genes)
    5. ElasticNet-Cox (L1+L2 Cox on 129 curated single-sample rank genes)
    6. GBoost-Cox (Gradient-Boosted Cox Trees on 129 curated single-sample rank genes)
    7. DeepSurv (PyTorch 2-layer MLP optimizing Breslow Cox partial log-likelihood)

  Proposed Algorithm + Ablations:
    8. DeconfSurv (Learned Compositional Orthogonalization + Cohort-Stratified V-REx Invariant Cox
       with nested inner-LOCO hyperparameter selection)
    - Ablation A: DeconfSurv w/o Orthogonalization
    - Ablation B: DeconfSurv w/o Invariance Penalty
    - Ablation C: Deconf-PDAC8 (Orthogonalized 8-gene PDAC8 only)
"""
import json
import math
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.tree import DecisionTreeRegressor
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
import torch
import torch.nn as nn

REV = Path("/Users/fenn/Documents/博士后/清华大学自动化系/ML/PDAC/PDAC_Biomarker_Project_2026/Revision_2026-12-26")
COHORTS = ["TCGA", "QCMG", "GSE71729", "GSE57495", "CPTAC"]

def set_seeds(seed=20261228):
    np.random.seed(seed)
    torch.manual_seed(seed)

# ── Exact Breslow Negative Partial Log-Likelihood & Gradient (NumPy / SciPy) ──
def cox_nll_and_grad(beta, X, T, E):
    """Mean negative partial log-likelihood and gradient for a single cohort."""
    eta = np.clip(X @ beta, -30.0, 30.0)
    order = np.argsort(-T)  # descending survival time
    eta_s = eta[order]
    E_s = E[order]
    X_s = X[order]

    exp_eta = np.exp(eta_s)
    cum_exp = np.cumsum(exp_eta)
    cum_X_exp = np.cumsum(X_s * exp_eta[:, None], axis=0)

    n_ev = max(float(E_s.sum()), 1.0)
    ev_mask = E_s == 1
    nll = -np.sum(eta_s[ev_mask] - np.log(cum_exp[ev_mask] + 1e-12)) / n_ev
    expected_X = cum_X_exp[ev_mask] / (cum_exp[ev_mask, None] + 1e-12)
    grad = -np.sum(X_s[ev_mask] - expected_X, axis=0) / n_ev
    return float(nll), grad

def cox_gradient_wrt_eta(eta, T, E):
    """Exact first derivative d(NLL)/d(eta) for Gradient-Boosted Cox Trees."""
    eta = np.clip(eta, -30.0, 30.0)
    n = len(eta)
    order = np.argsort(-T)
    inv_order = np.argsort(order)
    eta_s = eta[order]
    E_s = E[order]
    exp_eta = np.exp(eta_s)
    cum_exp = np.cumsum(exp_eta) + 1e-12
    # Risk contribution for each subject j: sum_{i in events: T_i <= T_j} exp(eta_j) / sum_{l: T_l >= T_i} exp(eta_l)
    # Since sorted descending: i <= j means T_i >= T_j, wait:
    # Subject j is in risk set of event i iff T_j >= T_i, i.e., index_j <= index_i (in descending order)!
    # So for index j, sum over i >= j of E_s[i] / cum_exp[i]:
    ev_over_risk = E_s / cum_exp
    rev_cumsum = np.cumsum(ev_over_risk[::-1])[::-1]
    grad_s = -(E_s - exp_eta * rev_cumsum) / max(float(E_s.sum()), 1.0)
    return grad_s[inv_order]

# ── IPCW 24-month AUC (exact Kaplan-Meier censoring weights) ──
def ipcw_auc_24m(T, E, score, t_eval=24.0):
    T = np.asarray(T, float); E = np.asarray(E, int); score = np.asarray(score, float)
    # Estimate censoring survival G(t) via KM on (T, 1-E)
    uniq = np.sort(np.unique(T))
    G_vals = {}
    surv = 1.0
    for u in uniq:
        at_risk = np.sum(T >= u)
        cens = np.sum((T == u) & (E == 0))
        if at_risk > 0:
            surv *= (1.0 - cens / at_risk)
        G_vals[u] = max(surv, 1e-4)
    def G(t):
        le = uniq[uniq <= t]
        return G_vals[le[-1]] if len(le) > 0 else 1.0

    cases = np.where((T <= t_eval) & (E == 1))[0]
    ctrls = np.where(T > t_eval)[0]
    if len(cases) < 2 or len(ctrls) < 2:
        return np.nan
    w_cases = np.array([1.0 / G(T[i]) for i in cases])
    w_ctrls = np.full(len(ctrls), 1.0 / G(t_eval))
    num, den = 0.0, 0.0
    for ii, i in enumerate(cases):
        s_i = score[i]
        wi = w_cases[ii]
        cmp = (s_i > score[ctrls]).astype(float) + 0.5 * (s_i == score[ctrls]).astype(float)
        num += wi * np.sum(w_ctrls * cmp)
        den += wi * np.sum(w_ctrls)
    return float(num / den) if den > 0 else np.nan

# ── Standardize features strictly using training cohorts ONLY ──
def fit_scaler(X_tr):
    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0, ddof=1)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return mu, sd

# ── Model 4 & 5: Lasso-Cox & ElasticNet-Cox (Smooth Proximal / L-BFGS) ──
def fit_enet_cox(X_tr, T_tr, E_tr, cohorts_tr, l1_ratio=0.5, alpha=0.15):
    mu, sd = fit_scaler(X_tr)
    Xs = (X_tr - mu) / sd
    p = Xs.shape[1]
    uniq_c = np.unique(cohorts_tr)
    slices = [(Xs[cohorts_tr == c], T_tr[cohorts_tr == c], E_tr[cohorts_tr == c]) for c in uniq_c]
    eps = 1e-4  # smooth L1 Huber approximation for exact L-BFGS
    def obj(b):
        loss = 0.0; grad = np.zeros(p)
        for Xc, Tc, Ec in slices:
            l, g = cox_nll_and_grad(b, Xc, Tc, Ec)
            loss += l / len(slices); grad += g / len(slices)
        l2_pen = 0.5 * alpha * (1.0 - l1_ratio) * np.sum(b ** 2)
        l1_pen = alpha * l1_ratio * np.sum(np.sqrt(b ** 2 + eps))
        g_l2 = alpha * (1.0 - l1_ratio) * b
        g_l1 = alpha * l1_ratio * b / np.sqrt(b ** 2 + eps)
        return loss + l2_pen + l1_pen, grad + g_l2 + g_l1
    res = optimize.minimize(obj, np.zeros(p), jac=True, method="L-BFGS-B", options={"maxiter": 300})
    return res.x, mu, sd

# ── Model 6: Gradient-Boosted Cox Trees (GBSA-Cox) ──
def fit_gboost_cox(X_tr, T_tr, E_tr, cohorts_tr, n_estimators=60, lr=0.05, max_depth=2, seed=42):
    mu, sd = fit_scaler(X_tr)
    Xs = (X_tr - mu) / sd
    eta = np.zeros(len(Xs))
    trees = []
    uniq_c = np.unique(cohorts_tr)
    for m in range(n_estimators):
        neg_grad = np.zeros(len(Xs))
        for c in uniq_c:
            idx = np.where(cohorts_tr == c)[0]
            neg_grad[idx] = -cox_gradient_wrt_eta(eta[idx], T_tr[idx], E_tr[idx]) * (len(Xs) / len(idx))
        tree = DecisionTreeRegressor(max_depth=max_depth, min_samples_leaf=15, random_state=seed + m)
        tree.fit(Xs, neg_grad)
        eta += lr * tree.predict(Xs)
        trees.append(tree)
    return trees, lr, mu, sd

def predict_gboost_cox(model, X_te):
    trees, lr, mu, sd = model
    Xs = (X_te - mu) / sd
    pred = np.zeros(len(Xs))
    for t in trees:
        pred += lr * t.predict(Xs)
    return pred

# ── Model 7: PyTorch DeepSurv (2-layer MLP-Cox, cohort-stratified Breslow loss) ──
class DeepSurvNet(nn.Module):
    def __init__(self, d_in, hidden=32, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.BatchNorm1d(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 16),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(16, 1),
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)

def torch_cox_loss(eta, T, E):
    order = torch.argsort(T, descending=True)
    eta_s = eta[order]
    E_s = E[order]
    log_cum = torch.logcumsumexp(eta_s, dim=0)
    ev = E_s > 0.5
    if ev.sum() == 0:
        return eta.sum() * 0.0
    return -torch.mean(eta_s[ev] - log_cum[ev])

def fit_deepsurv(X_tr, T_tr, E_tr, cohorts_tr, epochs=120, lr=3e-3, wd=2e-2, seed=42):
    set_seeds(seed)
    mu, sd = fit_scaler(X_tr)
    Xs = torch.tensor((X_tr - mu) / sd, dtype=torch.float32)
    Tt = torch.tensor(T_tr, dtype=torch.float32)
    Et = torch.tensor(E_tr, dtype=torch.float32)
    uniq_c = np.unique(cohorts_tr)
    idx_list = [np.where(cohorts_tr == c)[0] for c in uniq_c]

    model = DeepSurvNet(Xs.shape[1], hidden=32, dropout=0.35)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    model.train()
    for ep in range(epochs):
        opt.zero_grad()
        out = model(Xs)
        loss = sum(torch_cox_loss(out[ix], Tt[ix], Et[ix]) for ix in idx_list) / len(idx_list)
        loss.backward()
        opt.step()
    model.eval()
    return model, mu, sd

def predict_deepsurv(pack, X_te):
    model, mu, sd = pack
    with torch.no_grad():
        Xs = torch.tensor((X_te - mu) / sd, dtype=torch.float32)
        return model(Xs).numpy()

# ── Model 8: DeconfSurv (Ours — Learned Compositional Orthogonalization + V-REx Invariant Cox) ──
class DeconfSurv:
    """
    Three-stage leak-free survival representation learner:
      1. Ridge-regularized compositional orthogonalization projecting out microenvironment
         confounders C = [Myeloid, Tcell, Stroma] strictly estimated on training cohorts.
      2. Cohort-stratified Cox partial likelihood + V-REx cross-cohort risk-variance penalty
         (enforcing invariant survival transfer across RNA-seq and microarray domains).
      3. Nested inner-LOCO hyperparameter tuning of (l2, lam_inv) with zero outer-test peeking.
    """
    def __init__(self, use_orthogonalization=True, use_invariance=True, ridge_c=1.0):
        self.use_orth = use_orthogonalization
        self.use_inv = use_invariance
        self.ridge_c = ridge_c

    def _fit_orth(self, X_tr, C_tr):
        mu_x, sd_x = fit_scaler(X_tr)
        mu_c, sd_c = fit_scaler(C_tr)
        Xs = (X_tr - mu_x) / sd_x
        Cs = (C_tr - mu_c) / sd_c
        if self.use_orth:
            q = Cs.shape[1]
            W = np.linalg.solve(Cs.T @ Cs + self.ridge_c * np.eye(q), Cs.T @ Xs)
            X_res = Xs - Cs @ W
            mu_r, sd_r = fit_scaler(X_res)
            return (mu_x, sd_x, mu_c, sd_c, W, mu_r, sd_r), (X_res - mu_r) / sd_r
        else:
            return (mu_x, sd_x, mu_c, sd_c, None, np.zeros(Xs.shape[1]), np.ones(Xs.shape[1])), Xs

    def _apply_orth(self, params, X, C):
        mu_x, sd_x, mu_c, sd_c, W, mu_r, sd_r = params
        Xs = (X - mu_x) / sd_x
        if W is not None:
            Cs = (C - mu_c) / sd_c
            X_res = Xs - Cs @ W
            return (X_res - mu_r) / sd_r
        return Xs

    def _fit_given_hp(self, X_tr, C_tr, T_tr, E_tr, cohorts_tr, l2, lam_inv):
        orth_p, Xo = self._fit_orth(X_tr, C_tr)
        uniq_c = np.unique(cohorts_tr)
        slices = [(Xo[cohorts_tr == c], T_tr[cohorts_tr == c], E_tr[cohorts_tr == c]) for c in uniq_c]
        p = Xo.shape[1]

        def obj(b):
            losses, grads = [], []
            for Xc, Tc, Ec in slices:
                l, g = cox_nll_and_grad(b, Xc, Tc, Ec)
                losses.append(l); grads.append(g)
            losses = np.array(losses); grads = np.array(grads)
            mean_l = float(np.mean(losses))
            mean_g = np.mean(grads, axis=0)
            if self.use_inv and lam_inv > 0 and len(slices) > 1:
                diff = losses - mean_l
                var_l = float(np.mean(diff ** 2))
                grad_var = 2.0 * np.mean(diff[:, None] * (grads - mean_g[None, :]), axis=0)
            else:
                var_l = 0.0; grad_var = np.zeros(p)
            tot_loss = mean_l + lam_inv * var_l + 0.5 * l2 * float(np.sum(b ** 2))
            tot_grad = mean_g + lam_inv * grad_var + l2 * b
            return tot_loss, tot_grad

        res = optimize.minimize(obj, np.zeros(p), jac=True, method="L-BFGS-B", options={"maxiter": 400})
        return orth_p, res.x

    def fit(self, X_tr, C_tr, T_tr, E_tr, cohorts_tr):
        # Strict inner-LOCO tuning across training cohorts!
        uniq_c = np.unique(cohorts_tr)
        l2_grid = [0.05, 0.2, 0.5, 1.5, 4.0]
        inv_grid = [0.0, 0.5, 2.0, 5.0] if self.use_inv else [0.0]
        best_score = -1.0; best_hp = (0.5, 1.0 if self.use_inv else 0.0)
        for l2 in l2_grid:
            for li in inv_grid:
                cs = []
                for hold in uniq_c:
                    m_in = cohorts_tr != hold
                    m_va = cohorts_tr == hold
                    op, b = self._fit_given_hp(X_tr[m_in], C_tr[m_in], T_tr[m_in], E_tr[m_in], cohorts_tr[m_in], l2, li)
                    sc = self._apply_orth(op, X_tr[m_va], C_tr[m_va]) @ b
                    cs.append(concordance_index(T_tr[m_va], -sc, E_tr[m_va]))
                if float(np.mean(cs)) > best_score:
                    best_score = float(np.mean(cs)); best_hp = (l2, li)
        self.best_hp_ = best_hp
        self.orth_p_, self.beta_ = self._fit_given_hp(X_tr, C_tr, T_tr, E_tr, cohorts_tr, best_hp[0], best_hp[1])
        return self

    def predict(self, X_te, C_te):
        return self._apply_orth(self.orth_p_, X_te, C_te) @ self.beta_


def evaluate_score(T, E, score):
    score = np.asarray(score, float)
    s_z = (score - np.mean(score)) / max(np.std(score, ddof=1), 1e-8)
    c_idx = float(concordance_index(T, -s_z, E))
    auc24 = ipcw_auc_24m(T, E, s_z, t_eval=24.0)
    tmp = pd.DataFrame({"T": T, "E": E, "x": s_z})
    cph = CoxPHFitter()
    cph.fit(tmp, duration_col="T", event_col="E")
    b = float(cph.params_["x"])
    se = float(cph.standard_errors_["x"])
    p = float(cph.summary.loc["x", "p"])
    return {"C_index": c_idx, "AUC24": auc24, "beta": b, "se": se, "HR": math.exp(b), "p": p}


if __name__ == "__main__":
    set_seeds(20261228)
    df = pd.read_csv(REV / "ml_5cohort_harmonized_features.csv")

    gene_cols = [c for c in df.columns if c.startswith("G_")]
    # Multi-scale biologically anchored single-sample rank programs (ALL platform-invariant!)
    prog_cols = [
        "mod_PDAC8_r", "mod_Basal_r", "mod_Classical_r", "mod_Squamous_r",
        "mod_FOSL1_chip_r", "mod_IFN_r", "mod_ISR_r", "mod_Prolif_r", "PurIST_logit",
    ]
    conf_cols = ["mod_Myeloid_r", "mod_Tcell_r", "mod_Stroma_r"]
    pdac8_gene_cols = [f"G_{g}" for g in ["SPP1", "B2M", "CD74", "IFI44L", "CXCL6", "SLCO2A1", "CXCL11", "CXCL10"]]

    X_genes = df[gene_cols].values.astype(float)
    X_progs = df[prog_cols].values.astype(float)
    X_p8 = df[pdac8_gene_cols].values.astype(float)
    C_conf = df[conf_cols].values.astype(float)
    T_all = df["time_months"].values.astype(float)
    E_all = df["event"].values.astype(int)
    coh_all = df["cohort"].values

    oof_scores = {m: np.zeros(len(df)) for m in [
        "Raw_PDAC8", "Moffitt_Basal", "PurIST",
        "Lasso_Cox", "ElasticNet_Cox", "GBoost_Cox", "DeepSurv",
        "DeconfSurv", "Ablation_NoOrth", "Ablation_NoInv", "Deconf_PDAC8_Only"
    ]}

    # Published zero-retraining scores
    oof_scores["Raw_PDAC8"] = df["PDAC8_z"].values
    oof_scores["Moffitt_Basal"] = df["Moffitt_Basal_z"].values
    oof_scores["PurIST"] = df["PurIST_logit"].values

    weight_rows = []
    # Strict 5-Cohort Leave-One-Cohort-Out (LOCO) training & prediction!
    for hold in COHORTS:
        tr = coh_all != hold
        te = coh_all == hold

        # 4. Lasso-Cox on 129 genes
        b_l, mu_l, sd_l = fit_enet_cox(X_genes[tr], T_all[tr], E_all[tr], coh_all[tr], l1_ratio=0.95, alpha=0.08)
        oof_scores["Lasso_Cox"][te] = ((X_genes[te] - mu_l) / sd_l) @ b_l

        # 5. ElasticNet-Cox on 129 genes
        b_e, mu_e, sd_e = fit_enet_cox(X_genes[tr], T_all[tr], E_all[tr], coh_all[tr], l1_ratio=0.35, alpha=0.25)
        oof_scores["ElasticNet_Cox"][te] = ((X_genes[te] - mu_e) / sd_e) @ b_e

        # 6. Gradient-Boosted Cox Trees on 129 genes
        gb = fit_gboost_cox(X_genes[tr], T_all[tr], E_all[tr], coh_all[tr], n_estimators=60, lr=0.05, max_depth=2)
        oof_scores["GBoost_Cox"][te] = predict_gboost_cox(gb, X_genes[te])

        # 7. PyTorch DeepSurv on 129 genes
        ds = fit_deepsurv(X_genes[tr], T_all[tr], E_all[tr], coh_all[tr], epochs=120, lr=3e-3, wd=2e-2)
        oof_scores["DeepSurv"][te] = predict_deepsurv(ds, X_genes[te])

        # 8. DeconfSurv (Ours: Orthogonalized + V-REx Invariant Cox on biologically anchored modules)
        m_full = DeconfSurv(use_orthogonalization=True, use_invariance=True).fit(
            X_progs[tr], C_conf[tr], T_all[tr], E_all[tr], coh_all[tr]
        )
        oof_scores["DeconfSurv"][te] = m_full.predict(X_progs[te], C_conf[te])
        for pname, wval in zip(prog_cols, m_full.beta_):
            weight_rows.append({"held_out": hold, "feature": pname, "weight": float(wval),
                                "l2": m_full.best_hp_[0], "lam_inv": m_full.best_hp_[1]})

        # Ablation A: No Orthogonalization
        m_no = DeconfSurv(use_orthogonalization=False, use_invariance=True).fit(
            X_progs[tr], C_conf[tr], T_all[tr], E_all[tr], coh_all[tr]
        )
        oof_scores["Ablation_NoOrth"][te] = m_no.predict(X_progs[te], C_conf[te])

        # Ablation B: No Invariance Penalty
        m_ni = DeconfSurv(use_orthogonalization=True, use_invariance=False).fit(
            X_progs[tr], C_conf[tr], T_all[tr], E_all[tr], coh_all[tr]
        )
        oof_scores["Ablation_NoInv"][te] = m_ni.predict(X_progs[te], C_conf[te])

        # Ablation C: Deconf-PDAC8 Only (8 PDAC8 genes orthogonalized against microenvironment)
        m_p8 = DeconfSurv(use_orthogonalization=True, use_invariance=True).fit(
            X_p8[tr], C_conf[tr], T_all[tr], E_all[tr], coh_all[tr]
        )
        oof_scores["Deconf_PDAC8_Only"][te] = m_p8.predict(X_p8[te], C_conf[te])

    # Evaluate every model on every held-out cohort!
    rows = []
    for m_name, sc_all in oof_scores.items():
        for hold in COHORTS:
            te = coh_all == hold
            ev = evaluate_score(T_all[te], E_all[te], sc_all[te])
            rows.append({"model": m_name, "cohort": hold, "n": int(te.sum()), **ev})

    res_df = pd.DataFrame(rows)
    res_df.to_csv(REV / "deconfsurv_loco_by_cohort.csv", index=False)
    pd.DataFrame(weight_rows).to_csv(REV / "deconfsurv_learned_weights.csv", index=False)

    # Save OOF risk scores for downstream Kaplan-Meier / calibration / paired bootstrap C-index tests
    oof_df = df[["cohort", "patientId", "time_months", "event", "stage_adv"]].copy()
    for m_name, sc_all in oof_scores.items():
        oof_df[m_name] = sc_all
    oof_df.to_csv(REV / "deconfsurv_oof_predictions.csv", index=False)

    # Summary leaderboard across all 5 cohorts + Bayesian pooled HR via hbmsc Layer 2!
    import sys
    sys.path.insert(0, str(REV.parent / "pdac-ductal-calibration"))
    from hbmsc.core import fit_layer2_survival_meta

    sum_rows = []
    for m_name in oof_scores:
        sub = res_df[res_df["model"] == m_name]
        b_meta = fit_layer2_survival_meta(sub["beta"].values, sub["se"].values, mcid_hr=1.25)
        n_sig = int((sub["p"] < 0.05).sum())
        sum_rows.append({
            "model": m_name,
            "mean_C_index": float(sub["C_index"].mean()),
            "min_C_index": float(sub["C_index"].min()),
            "mean_AUC24": float(sub["AUC24"].mean()),
            "CPTAC_C": float(sub[sub["cohort"] == "CPTAC"]["C_index"].iloc[0]),
            "CPTAC_HR": float(sub[sub["cohort"] == "CPTAC"]["HR"].iloc[0]),
            "sig_cohorts_of_5": n_sig,
            "Bayes_HR": b_meta["HR_median"],
            "Bayes_HR_low": b_meta["HR_low"],
            "Bayes_HR_high": b_meta["HR_high"],
            "P_MCID_1.25": b_meta["P_HR_gt_MCID"],
            "P_new_HR_gt_1.20": b_meta["P_pred_HR_gt_1_20"],
        })
    sum_df = pd.DataFrame(sum_rows).sort_values("mean_C_index", ascending=False)
    sum_df.to_csv(REV / "deconfsurv_loco_leaderboard.csv", index=False)

    print("=== STRICT 5-COHORT LOCO LEADERBOARD (ZERO TEST-COHORT LEAKAGE, n = 595) ===")
    print(sum_df.to_string(index=False))
    print("\n=== PER-COHORT C-INDEX MATRIX ===")
    print(res_df.pivot(index="model", columns="cohort", values="C_index")[COHORTS].round(3).to_string())
    print("\n=== LEARNED DECONFSURV MEAN WEIGHTS ACROSS 5 FOLDS ===")
    print(pd.DataFrame(weight_rows).groupby("feature")["weight"].agg(["mean", "std"]).sort_values("mean", ascending=False).to_string())
