#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fair 1,000-Replicate S1–S3 Benchmark Comparing HB-MSC Layer 1 Against
Classical Statistical Baselines Under Identical Adjusted Inputs.
----------------------------------------------------------------------
Run from the repository root:
    python scripts/run_fair_baselines_sim.py

Methods evaluated on the exact same simulated datasets (and receiving the
exact same leakage-adjusted tumor contrasts `deltas_in` in S3):
  1. Naive Pooled (Normal-approx. two-sample mean-difference test, unadjusted)
  2. Paired Wilcoxon (same adjusted input in S3)
  3. IVW Fixed-Effect (tau = 0 precision-weighted, same adjusted input in S3)
  4. REML Random-Effects Meta-Analysis (Knapp-Hartung t-CI, same adjusted input)
  5. Linear Mixed-Effects (REML LMM variance components, same adjusted input)
  6. HB-MSC Layer 1 (exact 2D quadrature partial pooling, same adjusted input)
"""
import math
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats, optimize

REPO_ROOT = Path(__file__).resolve().parent.parent
SUMMARY_DIR = REPO_ROOT / "summary_results"


def hbmsc_layer1_batch_np(
    deltas_np, v_vec_np, prior_tau_sd=0.5, mu_prior_sd=1.0, sig_prior_sd=1.0, n_draws=4000, seed=2026
):
    rng = np.random.default_rng(seed)
    R, _ = deltas_np.shape
    s0_inv2 = 1.0 / (mu_prior_sd ** 2)
    tau_g = np.linspace(1e-4, 1.8, 72)
    sig_g = np.linspace(1e-4, 2.2, 72)
    T, S = np.meshgrid(tau_g, sig_g, indexing="ij")
    Tf, Sf = T.ravel(), S.ravel()
    V = Tf[:, None] ** 2 + (Sf[:, None] ** 2) * v_vec_np[None, :]
    invV = 1.0 / V
    log_det_V = np.log(V).sum(axis=1)
    prec_mu = s0_inv2 + invV.sum(axis=1)
    lp_tau = math.log(2.0) - 0.5 * math.log(2.0 * math.pi * prior_tau_sd ** 2) - 0.5 * (Tf / prior_tau_sd) ** 2
    lp_sig = math.log(2.0) - 0.5 * math.log(2.0 * math.pi * sig_prior_sd ** 2) - 0.5 * (Sf / sig_prior_sd) ** 2
    const_G = -0.5 * log_det_V - 0.5 * np.log(prec_mu) + lp_tau + lp_sig
    sd_mu = 1.0 / np.sqrt(prec_mu)

    mu_med, mu_lo, mu_hi = np.zeros(R), np.zeros(R), np.zeros(R)
    for st in range(0, R, 100):
        ed = min(st + 100, R)
        d = deltas_np[st:ed]
        sum_d = d @ invV.T
        sum_d2 = (d ** 2) @ invV.T
        mu_hat = sum_d / prec_mu[None, :]
        quad = sum_d2 - (sum_d ** 2) / prec_mu[None, :]
        lp = const_G[None, :] - 0.5 * quad
        lp -= lp.max(axis=1, keepdims=True)
        w = np.exp(lp)
        w /= w.sum(axis=1, keepdims=True)
        cdf = np.cumsum(w, axis=1)
        for i in range(ed - st):
            u = rng.random(n_draws)
            idx = np.clip(np.searchsorted(cdf[i], u), 0, len(Tf) - 1)
            draws = mu_hat[i, idx] + sd_mu[idx] * rng.standard_normal(n_draws)
            lo, md, hi = np.quantile(draws, [0.025, 0.5, 0.975])
            mu_lo[st + i], mu_med[st + i], mu_hi[st + i] = lo, md, hi
    return mu_med, mu_lo, mu_hi


def fit_reml_meta_one(d_vec, se2_vec):
    """Exact REML random-effects meta-analysis with Knapp-Hartung t-interval (df = J - 1)."""
    J = len(d_vec)

    def neg_reml(log_tau2):
        tau2 = math.exp(log_tau2)
        V = se2_vec + tau2
        w = 1.0 / V
        sw = w.sum()
        mu = (w * d_vec).sum() / sw
        return 0.5 * (np.log(V).sum() + math.log(sw) + (w * (d_vec - mu) ** 2).sum())

    res = optimize.minimize_scalar(neg_reml, bounds=(-20.0, 2.0), method="bounded")
    tau2 = math.exp(res.x) if res.fun < neg_reml(-25.0) else 0.0
    w = 1.0 / (se2_vec + tau2)
    sw = w.sum()
    mu = (w * d_vec).sum() / sw
    q_kh = (w * (d_vec - mu) ** 2).sum() / max(J - 1, 1)
    se_kh = math.sqrt(max(q_kh, 1.0) / sw)
    tcrit = stats.t.ppf(0.975, df=J - 1)
    return mu, mu - tcrit * se_kh, mu + tcrit * se_kh


def fit_lmm_reml_one(d_vec, v_vec):
    """Exact profiled REML LMM on paired tumor contrasts: d_j ~ N(mu, tau^2 + sigma_w^2 * v_j)."""
    J = len(d_vec)

    def neg_prof_reml(log_rho):
        rho = math.exp(log_rho)
        R_v = rho + v_vec
        w = 1.0 / R_v
        sw = w.sum()
        mu = (w * d_vec).sum() / sw
        rss = (w * (d_vec - mu) ** 2).sum()
        sig2 = max(rss / (J - 1), 1e-12)
        return 0.5 * (np.log(R_v).sum() + math.log(sw) + (J - 1) * math.log(sig2))

    res = optimize.minimize_scalar(neg_prof_reml, bounds=(-14.0, 8.0), method="bounded")
    rho = math.exp(res.x)
    R_v = rho + v_vec
    w = 1.0 / R_v
    sw = w.sum()
    mu = (w * d_vec).sum() / sw
    sig2 = max((w * (d_vec - mu) ** 2).sum() / (J - 1), 1e-12)
    se = math.sqrt(sig2 / sw)
    tcrit = stats.t.ppf(0.975, df=J - 1)
    return mu, mu - tcrit * se, mu + tcrit * se


def run_fair_benchmark():
    t0 = time.time()
    rng = np.random.default_rng(20261228)
    sh = pd.read_csv(SUMMARY_DIR / "bayes_layer1_tumor_shrinkage.csv")
    n_emt = sh["n_EMT"].values.astype(int)
    n_mal = sh["n_Mal"].values.astype(int)
    is_top2 = sh["sample"].isin(["T12", "T19"]).values
    J = len(n_emt)
    v_vec = 1.0 / n_emt + 1.0 / n_mal
    N_e_tot, N_m_tot = int(n_emt.sum()), int(n_mal.sum())
    w_e, w_m = n_emt / N_e_tot, n_mal / N_m_tot
    sig_eps = 0.70
    R = 1000

    configs = [
        ("S1_Confounded_Null_Gauss", 0.00, 0.50, 0.12, 0.90, 0.00),
        ("S2_Masked_Neg_Gauss", -0.25, 0.50, 0.15, 0.95, 0.00),
        ("S3_Pos_MyeloidLeak_Fair", +0.20, 0.40, 0.12, 0.30, 0.45),
    ]
    rows = []
    for sc_i, (name, d_true, tau_a, tau_d, top2_shift, gamma_mye) in enumerate(configs):
        alpha = rng.normal(0.0, tau_a, size=(R, J)) + np.where(is_top2[None, :], top2_shift, 0.0)
        delta_true_j = rng.normal(d_true, tau_d, size=(R, J))
        eps_m_bar = rng.normal(0.0, sig_eps / np.sqrt(n_mal)[None, :], size=(R, J))
        eps_e_bar = rng.normal(0.0, sig_eps / np.sqrt(n_emt)[None, :], size=(R, J))
        pi_m_bar = rng.normal(0.0, 0.5 / np.sqrt(n_mal)[None, :], size=(R, J))
        pi_e_bar = rng.normal(1.2 if gamma_mye > 0 else 0.0, 0.5 / np.sqrt(n_emt)[None, :], size=(R, J))

        ym_bar = alpha + gamma_mye * pi_m_bar + eps_m_bar
        ye_bar = alpha + delta_true_j + gamma_mye * pi_e_bar + eps_e_bar
        deltas_obs = ye_bar - ym_bar

        # In S3, ALL paired/hierarchical methods receive identical leakage-adjusted contrasts.
        if gamma_mye > 0:
            se_g = sig_eps / (0.5 * math.sqrt(N_m_tot))
            gamma_hat = gamma_mye + rng.normal(0.0, se_g, size=(R, 1))
            deltas_in = deltas_obs - gamma_hat * (pi_e_bar - pi_m_bar)
        else:
            deltas_in = deltas_obs

        se2_hat = (sig_eps ** 2) * v_vec

        # 1. Naive Pooled (Normal-approx. two-sample mean-difference test, unadjusted)
        mean_e_p = (ye_bar * w_e[None, :]).sum(axis=1)
        mean_m_p = (ym_bar * w_m[None, :]).sum(axis=1)
        est_pool = mean_e_p - mean_m_p
        var_e_p = sig_eps ** 2 + ((ye_bar - mean_e_p[:, None]) ** 2 * w_e[None, :]).sum(axis=1)
        var_m_p = sig_eps ** 2 + ((ym_bar - mean_m_p[:, None]) ** 2 * w_m[None, :]).sum(axis=1)
        se_pool = np.sqrt(var_e_p / N_e_tot + var_m_p / N_m_tot)
        lo_pool, hi_pool = est_pool - 1.96 * se_pool, est_pool + 1.96 * se_pool
        rej_pool = (lo_pool > 0) | (hi_pool < 0)

        # 2. Paired Wilcoxon (identical deltas_in)
        est_w = np.median(deltas_in, axis=1)
        p_w = np.array([stats.wilcoxon(deltas_in[r]).pvalue for r in range(R)])
        rej_w = p_w < 0.05
        b_idx = rng.integers(0, J, size=(R, 200, J))
        b_meds = np.median(np.take_along_axis(deltas_in[:, None, :], b_idx, axis=2), axis=2)
        lo_w, hi_w = np.quantile(b_meds, 0.025, axis=1), np.quantile(b_meds, 0.975, axis=1)

        # 3. Inverse-Variance Weighted Fixed-Effect (IVW, tau=0; identical deltas_in)
        w_ivw = 1.0 / se2_hat
        sw_ivw = w_ivw.sum()
        est_ivw = (deltas_in * w_ivw[None, :]).sum(axis=1) / sw_ivw
        se_ivw = math.sqrt(1.0 / sw_ivw)
        lo_ivw, hi_ivw = est_ivw - 1.96 * se_ivw, est_ivw + 1.96 * se_ivw
        rej_ivw = (lo_ivw > 0) | (hi_ivw < 0)

        # 4. REML Random-Effects Meta-Analysis (Knapp-Hartung; identical deltas_in)
        # 5. Linear Mixed-Effects (REML LMM; identical deltas_in)
        est_reml, lo_reml, hi_reml = np.zeros(R), np.zeros(R), np.zeros(R)
        est_lmm, lo_lmm, hi_lmm = np.zeros(R), np.zeros(R), np.zeros(R)
        for r in range(R):
            est_reml[r], lo_reml[r], hi_reml[r] = fit_reml_meta_one(deltas_in[r], se2_hat)
            est_lmm[r], lo_lmm[r], hi_lmm[r] = fit_lmm_reml_one(deltas_in[r], v_vec)
        rej_reml = (lo_reml > 0) | (hi_reml < 0)
        rej_lmm = (lo_lmm > 0) | (hi_lmm < 0)

        # 6. HB-MSC Layer 1 (Exact 2D Quadrature; identical deltas_in)
        est_hb, lo_hb, hi_hb = hbmsc_layer1_batch_np(deltas_in, v_vec, seed=2026 + sc_i)
        rej_hb = (lo_hb > 0) | (hi_hb < 0)

        for m_name, est, lo, hi, rej in [
            ("Naive_Pooled_Normal", est_pool, lo_pool, hi_pool, rej_pool),
            ("Paired_Wilcoxon_Fair", est_w, lo_w, hi_w, rej_w),
            ("IVW_FixedEffect_Fair", est_ivw, lo_ivw, hi_ivw, rej_ivw),
            ("REML_Meta_KH_Fair", est_reml, lo_reml, hi_reml, rej_reml),
            ("LMM_REML_Fair", est_lmm, lo_lmm, hi_lmm, rej_lmm),
            ("HBMSC_Layer1_Fair", est_hb, lo_hb, hi_hb, rej_hb),
        ]:
            cov = float(np.mean((lo <= d_true) & (d_true <= hi)))
            type1 = float(np.mean(rej)) if d_true == 0.0 else np.nan
            power = float(np.mean(rej & (np.sign(est) == np.sign(d_true)))) if d_true != 0.0 else np.nan
            sign_err = float(np.mean(rej & (np.sign(est) != np.sign(d_true)))) if d_true != 0.0 else np.nan
            rows.append({
                "scenario": name,
                "true_delta": d_true,
                "n_reps": R,
                "method": m_name,
                "mean_est": float(np.mean(est)),
                "bias": float(np.mean(est - d_true)),
                "rmse": float(np.sqrt(np.mean((est - d_true) ** 2))),
                "type1_error": type1,
                "power": power,
                "sign_reversal": sign_err,
                "coverage_95": cov,
            })
        print(f"Finished {name} ({time.time() - t0:.1f}s)")

    df = pd.DataFrame(rows)
    out_csv = SUMMARY_DIR / "fair_s1_s3_statistical_baselines.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved {out_csv}\n")
    print(df.to_string(index=False))


if __name__ == "__main__":
    run_fair_benchmark()
