#!/Users/fenn/anaconda3/bin/python
# -*- coding: utf-8 -*-
"""
Three-Layer Hierarchical Bayesian Multi-Scale Calibration Engine for PDAC
=========================================================================
Layer 1: Single-Cell Hierarchical Bayesian Partial-Pooling & Pooling-Bias Decomposition
Layer 2: Five-Cohort Hierarchical Bayesian Random-Effects Survival Meta-Analysis,
         Paired Head-to-Head Superiority, MCID & Posterior Predictive Calibration (n = 595)
Layer 3: Bayesian Mechanistic Attribution & Confounding Decomposition (Exact JZS Bayes Factors,
         Gelman Bayesian R^2, Unique/Shared Variance Partitioning in TCGA & QCMG)

All posterior inferences use exact analytical marginalization + high-resolution quadrature
and exact Monte Carlo sampling (zero MCMC convergence ambiguity, 100% deterministic seed).
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import integrate, linalg, special, stats

RNG = np.random.default_rng(20261228)
REV = Path("/Users/fenn/Documents/博士后/清华大学自动化系/ML/PDAC/PDAC_Biomarker_Project_2026/Revision_2026-12-26")

# ══════════════════════════════════════════════════════════════════════
# LAYER 1: SINGLE-CELL HIERARCHICAL BAYESIAN PARTIAL-POOLING MODEL
# ══════════════════════════════════════════════════════════════════════
def log_prior_halfnorm(x, scale):
    return np.log(2.0) + stats.norm.logpdf(x, loc=0.0, scale=scale)

def log_prior_halfcauchy(x, scale):
    return np.log(2.0) + stats.cauchy.logpdf(x, loc=0.0, scale=scale)

def fit_sc_hierarchical(deltas, v_vec, prior_tau="hn_0.5", mu_prior_sd=1.0, sig_prior_sd=1.0, n_draws=50000):
    """
    Model:
      Delta_j | theta_j, sigma_w ~ N(theta_j, sigma_w^2 * v_j)
      theta_j | mu, tau          ~ N(mu, tau^2)
      mu                         ~ N(0, mu_prior_sd^2)
    Marginalizing theta_j: Delta_j | mu, tau, sigma_w ~ N(mu, V_j),  V_j = tau^2 + sigma_w^2 * v_j.
    Marginalizing mu analytically:
      prec_post = 1/mu_prior_sd^2 + sum(1/V_j)
      mu_post   = (sum(Delta_j / V_j)) / prec_post
      log p(Delta | tau, sigma_w) = exact closed-form normal marginal likelihood!
    Also computes exact Complete-Pooling model (tau = 0) marginal likelihood for exact BF_hier/pool.
    """
    deltas = np.asarray(deltas, dtype=float)
    v_vec = np.asarray(v_vec, dtype=float)
    J = len(deltas)
    s0_inv2 = 1.0 / (mu_prior_sd ** 2)

    # Dynamic grid scaled generously to data range
    sd_obs = max(float(np.std(deltas, ddof=1)), 1e-4)
    tau_max = max(4.0 * sd_obs, 1.5)
    sig_max = max(4.0 * sd_obs / math.sqrt(float(np.median(v_vec))), 1.5)

    n_t, n_s = 140, 140
    tau_grid = np.linspace(1e-5, tau_max, n_t)
    sig_grid = np.linspace(1e-5, sig_max, n_s)
    dt = tau_grid[1] - tau_grid[0]
    ds = sig_grid[1] - sig_grid[0]

    T, S = np.meshgrid(tau_grid, sig_grid, indexing="ij")  # (n_t, n_s)
    V = T[:, :, None] ** 2 + (S[:, :, None] ** 2) * v_vec[None, None, :]  # (n_t, n_s, J)
    invV = 1.0 / V
    sum_invV = invV.sum(axis=2)
    sum_d_invV = (deltas[None, None, :] * invV).sum(axis=2)
    sum_d2_invV = ((deltas[None, None, :] ** 2) * invV).sum(axis=2)

    prec_mu = s0_inv2 + sum_invV
    mu_hat = sum_d_invV / prec_mu

    # Exact marginal log-likelihood log p(Delta | tau, sigma_w)
    log_lik = (
        -0.5 * J * np.log(2.0 * np.pi)
        - 0.5 * np.log(V).sum(axis=2)
        - 0.5 * np.log(mu_prior_sd ** 2)
        - 0.5 * np.log(prec_mu)
        - 0.5 * (sum_d2_invV - (sum_d_invV ** 2) / prec_mu)
    )

    if prior_tau == "hn_0.5":
        lp_tau = log_prior_halfnorm(T, 0.5)
    elif prior_tau == "hn_0.25":
        lp_tau = log_prior_halfnorm(T, 0.25)
    elif prior_tau == "hc_0.25":
        lp_tau = log_prior_halfcauchy(T, 0.25)
    else:
        raise ValueError(prior_tau)
    lp_sig = log_prior_halfnorm(S, sig_prior_sd)

    log_joint = log_lik + lp_tau + lp_sig
    m_max = np.max(log_joint)
    w_unnorm = np.exp(log_joint - m_max)
    log_Z_hier = m_max + np.log(np.sum(w_unnorm) * dt * ds)
    w_post = w_unnorm / np.sum(w_unnorm)

    # Exact Complete-Pooling model (tau = 0, integrating over sigma_w only)
    V0 = (sig_grid[:, None] ** 2) * v_vec[None, :]
    invV0 = 1.0 / V0
    sum_invV0 = invV0.sum(axis=1)
    sum_d_invV0 = (deltas[None, :] * invV0).sum(axis=1)
    sum_d2_invV0 = ((deltas[None, :] ** 2) * invV0).sum(axis=1)
    prec_mu0 = s0_inv2 + sum_invV0
    log_lik0 = (
        -0.5 * J * np.log(2.0 * np.pi)
        - 0.5 * np.log(V0).sum(axis=1)
        - 0.5 * np.log(mu_prior_sd ** 2)
        - 0.5 * np.log(prec_mu0)
        - 0.5 * (sum_d2_invV0 - (sum_d_invV0 ** 2) / prec_mu0)
    )
    lj0 = log_lik0 + log_prior_halfnorm(sig_grid, sig_prior_sd)
    m0 = np.max(lj0)
    log_Z_pool = m0 + np.log(np.sum(np.exp(lj0 - m0)) * ds)
    log10_bf_hier_vs_pool = (log_Z_hier - log_Z_pool) / np.log(10.0)

    # Exact independent posterior sampling via inverse CDF on (tau, sigma_w), then exact conditional Normal(mu)
    flat_idx = RNG.choice(w_post.size, size=n_draws, p=w_post.ravel())
    it, is_ = np.unravel_index(flat_idx, w_post.shape)
    tau_s = tau_grid[it]
    sig_s = sig_grid[is_]
    mu_mean_s = mu_hat[it, is_]
    mu_sd_s = 1.0 / np.sqrt(prec_mu[it, is_])
    mu_s = RNG.normal(mu_mean_s, mu_sd_s)

    # Per-tumor shrunk posteriors theta_j | mu, tau, sigma_w, Delta_j
    # theta_j_mean = (1 - B_j) * Delta_j + B_j * mu,  B_j = (sigma_w^2 * v_j) / (sigma_w^2 * v_j + tau^2)
    tau2_s = tau_s[:, None] ** 2
    s2v_s = (sig_s[:, None] ** 2) * v_vec[None, :]
    B_s = s2v_s / (s2v_s + tau2_s)  # shrinkage toward population mean
    theta_mean_s = (1.0 - B_s) * deltas[None, :] + B_s * mu_s[:, None]
    theta_sd_s = np.sqrt(tau2_s * B_s)
    theta_s = RNG.normal(theta_mean_s, theta_sd_s)

    icc_s = (tau_s ** 2) / (tau_s ** 2 + (sig_s ** 2) * float(np.median(v_vec)))

    return {
        "J": J,
        "mu_mean": float(np.mean(mu_s)),
        "mu_median": float(np.median(mu_s)),
        "mu_sd": float(np.std(mu_s)),
        "mu_ci_low": float(np.quantile(mu_s, 0.025)),
        "mu_ci_high": float(np.quantile(mu_s, 0.975)),
        "p_mu_lt_0": float(np.mean(mu_s < 0.0)),
        "p_mu_gt_0": float(np.mean(mu_s > 0.0)),
        "tau_median": float(np.median(tau_s)),
        "tau_ci_low": float(np.quantile(tau_s, 0.025)),
        "tau_ci_high": float(np.quantile(tau_s, 0.975)),
        "sigma_w_median": float(np.median(sig_s)),
        "icc_median": float(np.median(icc_s)),
        "log10_BF_hier_vs_pool": float(log10_bf_hier_vs_pool),
        "theta_means": theta_s.mean(axis=0).tolist(),
        "theta_lows": np.quantile(theta_s, 0.025, axis=0).tolist(),
        "theta_highs": np.quantile(theta_s, 0.975, axis=0).tolist(),
        "shrinkage_B_mean": B_s.mean(axis=0).tolist(),
    }

def run_layer1():
    rows = []
    tumor_shrink_rows = []
    programs = ["Moffitt.Basal.25", "Moffitt.Classical.25", "ICGC.Squamous.Up", "IFN", "ISR", "cnv"]

    for tier_name, fn in [("all_doublet_filtered", "all_sample.csv"), ("strict_epithelial", "strict_sample.csv")]:
        df = pd.read_csv(REV / fn)
        tum = df[df["sample"].str.startswith("T")].copy()
        for contrast_name, s1, s2 in [("EMT_vs_Mal", "EMT-like", "Malignant"), ("Mal_vs_Norm", "Malignant", "Normal-like")]:
            d1 = tum[tum["cell_type"] == s1].set_index("sample")
            d2 = tum[tum["cell_type"] == s2].set_index("sample")
            common = sorted(d1.index.intersection(d2.index))
            v_vec = (1.0 / d1.loc[common, "n"].values) + (1.0 / d2.loc[common, "n"].values)

            for prog in programs:
                # Pooled (across all tumors, cell-count weighted) vs paired
                all_s1 = df[df["cell_type"] == s1]
                all_s2 = df[df["cell_type"] == s2]
                pooled_diff_all = (
                    np.average(all_s1[prog], weights=all_s1["n"])
                    - np.average(all_s2[prog], weights=all_s2["n"])
                )
                pooled_diff_tum = (
                    np.average(d1.loc[common, prog], weights=d1.loc[common, "n"])
                    - np.average(d2.loc[common, prog], weights=d2.loc[common, "n"])
                )
                deltas = (d1.loc[common, prog] - d2.loc[common, prog]).values
                unweighted_mean = float(np.mean(deltas))
                unweighted_med = float(np.median(deltas))

                for prior_nm in ["hn_0.5", "hn_0.25", "hc_0.25"]:
                    if prior_nm != "hn_0.5" and not (tier_name == "all_doublet_filtered" and contrast_name == "EMT_vs_Mal" and prog == "Moffitt.Basal.25"):
                        continue
                    res = fit_sc_hierarchical(deltas, v_vec, prior_tau=prior_nm)
                    rows.append({
                        "tier": tier_name, "contrast": contrast_name, "program": prog, "prior": prior_nm,
                        "J_tumors": res["J"],
                        "pooled_diff_all_cells": float(pooled_diff_all),
                        "pooled_diff_paired_tumors": float(pooled_diff_tum),
                        "unweighted_mean_diff": unweighted_mean,
                        "unweighted_median_diff": unweighted_med,
                        "pooling_bias_component": float(pooled_diff_tum - unweighted_mean),
                        "bayes_mu_mean": res["mu_mean"],
                        "bayes_mu_median": res["mu_median"],
                        "bayes_mu_ci_low": res["mu_ci_low"],
                        "bayes_mu_ci_high": res["mu_ci_high"],
                        "P_mu_lt_0": res["p_mu_lt_0"],
                        "P_mu_gt_0": res["p_mu_gt_0"],
                        "tau_median": res["tau_median"],
                        "tau_ci_low": res["tau_ci_low"],
                        "tau_ci_high": res["tau_ci_high"],
                        "sigma_w_median": res["sigma_w_median"],
                        "icc_median": res["icc_median"],
                        "log10_BF_hier_vs_pool": res["log10_BF_hier_vs_pool"],
                    })
                    if tier_name == "all_doublet_filtered" and contrast_name == "EMT_vs_Mal" and prog == "Moffitt.Basal.25" and prior_nm == "hn_0.5":
                        for idx, samp in enumerate(common):
                            tumor_shrink_rows.append({
                                "sample": samp,
                                "n_EMT": int(d1.loc[samp, "n"]),
                                "n_Mal": int(d2.loc[samp, "n"]),
                                "w_EMT_pct": 100.0 * float(d1.loc[samp, "n"]) / float(d1.loc[common, "n"].sum()),
                                "raw_delta": float(deltas[idx]),
                                "shrunk_theta_mean": res["theta_means"][idx],
                                "shrunk_theta_low": res["theta_lows"][idx],
                                "shrunk_theta_high": res["theta_highs"][idx],
                                "shrinkage_B": res["shrinkage_B_mean"][idx],
                            })

    df_l1 = pd.DataFrame(rows)
    df_l1.to_csv(REV / "bayes_layer1_single_cell.csv", index=False)
    df_sh = pd.DataFrame(tumor_shrink_rows)
    df_sh.to_csv(REV / "bayes_layer1_tumor_shrinkage.csv", index=False)
    return df_l1, df_sh


# ══════════════════════════════════════════════════════════════════════
# LAYER 2: FIVE-COHORT HIERARCHICAL BAYESIAN SURVIVAL META-ANALYSIS
# ══════════════════════════════════════════════════════════════════════
def fit_bayesian_re_meta(betas, ses, prior_tau="hn_0.5", mu_prior_sd=1.0, n_draws=100000):
    """
    Exact 1D quadrature over tau with exact analytical marginalization of mu.
    Draws exact independent posterior samples of (mu, tau, theta_1..K, theta_new).
    """
    betas = np.asarray(betas, dtype=float)
    ses = np.asarray(ses, dtype=float)
    K = len(betas)
    s0_inv2 = 1.0 / (mu_prior_sd ** 2)

    tau_grid = np.linspace(1e-5, 2.0, 2000)
    dt = tau_grid[1] - tau_grid[0]

    V = tau_grid[:, None] ** 2 + ses[None, :] ** 2  # (G, K)
    invV = 1.0 / V
    sum_invV = invV.sum(axis=1)
    sum_b_invV = (betas[None, :] * invV).sum(axis=1)
    sum_b2_invV = ((betas[None, :] ** 2) * invV).sum(axis=1)

    prec_mu = s0_inv2 + sum_invV
    mu_hat = sum_b_invV / prec_mu

    log_lik = (
        -0.5 * K * np.log(2.0 * np.pi)
        - 0.5 * np.log(V).sum(axis=1)
        - 0.5 * np.log(mu_prior_sd ** 2)
        - 0.5 * np.log(prec_mu)
        - 0.5 * (sum_b2_invV - (sum_b_invV ** 2) / prec_mu)
    )
    if prior_tau == "hn_0.5":
        lp_tau = log_prior_halfnorm(tau_grid, 0.5)
    elif prior_tau == "hn_0.25":
        lp_tau = log_prior_halfnorm(tau_grid, 0.25)
    elif prior_tau == "hc_0.25":
        lp_tau = log_prior_halfcauchy(tau_grid, 0.25)
    else:
        raise ValueError(prior_tau)

    lj = log_lik + lp_tau
    m_max = np.max(lj)
    w = np.exp(lj - m_max)
    log_Z = m_max + np.log(np.sum(w) * dt)
    p_tau = w / np.sum(w)

    idx = RNG.choice(len(tau_grid), size=n_draws, p=p_tau)
    tau_s = tau_grid[idx]
    mu_s = RNG.normal(mu_hat[idx], 1.0 / np.sqrt(prec_mu[idx]))
    theta_new_s = RNG.normal(mu_s, tau_s)

    hr_s = np.exp(mu_s)
    hr_new_s = np.exp(theta_new_s)

    # Cohort-specific shrunk posteriors
    tau2_s = tau_s[:, None] ** 2
    se2 = ses[None, :] ** 2
    B_s = se2 / (se2 + tau2_s)
    th_mean = (1.0 - B_s) * betas[None, :] + B_s * mu_s[:, None]
    th_sd = np.sqrt(tau2_s * B_s)
    theta_k_s = RNG.normal(th_mean, th_sd)

    return {
        "mu_s": mu_s, "tau_s": tau_s, "theta_new_s": theta_new_s, "theta_k_s": theta_k_s,
        "summary": {
            "log_Z": float(log_Z),
            "mu_median": float(np.median(mu_s)),
            "mu_mean": float(np.mean(mu_s)),
            "mu_low": float(np.quantile(mu_s, 0.025)),
            "mu_high": float(np.quantile(mu_s, 0.975)),
            "HR_median": float(np.median(hr_s)),
            "HR_low": float(np.quantile(hr_s, 0.025)),
            "HR_high": float(np.quantile(hr_s, 0.975)),
            "tau_median": float(np.median(tau_s)),
            "tau_low": float(np.quantile(tau_s, 0.025)),
            "tau_high": float(np.quantile(tau_s, 0.975)),
            "P_HR_gt_1_00": float(np.mean(hr_s > 1.00)),
            "P_HR_gt_1_15": float(np.mean(hr_s > 1.15)),
            "P_HR_gt_1_25": float(np.mean(hr_s > 1.25)),
            "P_HR_gt_1_35": float(np.mean(hr_s > 1.35)),
            "P_HR_gt_1_50": float(np.mean(hr_s > 1.50)),
            "HR_pred_median": float(np.median(hr_new_s)),
            "HR_pred_low": float(np.quantile(hr_new_s, 0.025)),
            "HR_pred_high": float(np.quantile(hr_new_s, 0.975)),
            "P_pred_HR_gt_1_00": float(np.mean(hr_new_s > 1.00)),
            "P_pred_HR_gt_1_20": float(np.mean(hr_new_s > 1.20)),
            "P_pred_HR_gt_1_25": float(np.mean(hr_new_s > 1.25)),
        }
    }

def run_layer2():
    df = pd.read_csv(REV / "bayes_layer2_cohort_inputs.csv")
    meta_rows = []
    post_store = {}
    for prior_nm in ["hn_0.5", "hn_0.25", "hc_0.25"]:
        for nm, bcol, scol in [
            ("PDAC8", "beta_PDAC8", "se_PDAC8"),
            ("Moffitt_Basal", "beta_Moffitt", "se_Moffitt"),
            ("Moffitt_Diff", "beta_Diff", "se_Diff"),
            ("Moffitt_minus_PDAC8", "beta_Moffitt_minus_PDAC8", "se_Moffitt_minus_PDAC8"),
        ]:
            fit = fit_bayesian_re_meta(df[bcol].values, df[scol].values, prior_tau=prior_nm)
            row = {"marker": nm, "prior": prior_nm}
            row.update(fit["summary"])
            meta_rows.append(row)
            if prior_nm == "hn_0.5":
                post_store[nm] = fit

    # Independent contrast vs paired contrast check
    p_sup_indep = float(np.mean(post_store["Moffitt_Basal"]["mu_s"] > post_store["PDAC8"]["mu_s"]))
    p_sup_paired = float(np.mean(post_store["Moffitt_minus_PDAC8"]["mu_s"] > 0.0))
    # Savage-Dickey / directional Bayes factor for mu_diff > 0 vs mu_diff <= 0 (symmetric prior at 0 -> BF = P/(1-P))
    bf_sup_paired = p_sup_paired / max(1.0 - p_sup_paired, 1e-12)

    # MCID curve grid for plotting Figure 7
    deltas_hr = np.linspace(0.95, 1.85, 91)
    mcid_rows = []
    for dhr in deltas_hr:
        mcid_rows.append({
            "HR_threshold": float(dhr),
            "PDAC8_pool_prob": float(np.mean(np.exp(post_store["PDAC8"]["mu_s"]) > dhr)),
            "Moffitt_pool_prob": float(np.mean(np.exp(post_store["Moffitt_Basal"]["mu_s"]) > dhr)),
            "PDAC8_pred_prob": float(np.mean(np.exp(post_store["PDAC8"]["theta_new_s"]) > dhr)),
            "Moffitt_pred_prob": float(np.mean(np.exp(post_store["Moffitt_Basal"]["theta_new_s"]) > dhr)),
        })
    pd.DataFrame(mcid_rows).to_csv(REV / "bayes_layer2_mcid_curve.csv", index=False)

    # Leave-One-Cohort-Out (LOCO) Posterior Predictive Check
    loco_rows = []
    for i, r in df.iterrows():
        sub = df.drop(index=i)
        for nm, bcol, scol in [("PDAC8", "beta_PDAC8", "se_PDAC8"), ("Moffitt_Basal", "beta_Moffitt", "se_Moffitt")]:
            f_sub = fit_bayesian_re_meta(sub[bcol].values, sub[scol].values, prior_tau="hn_0.5", n_draws=60000)
            # Predictive distribution for observed hat_beta_new ~ N(theta_new, se_obs^2)
            obs_b = float(r[bcol]); obs_se = float(r[scol])
            y_rep = RNG.normal(f_sub["theta_new_s"], obs_se)
            p_lt = float(np.mean(y_rep <= obs_b))
            p_two = 2.0 * min(p_lt, 1.0 - p_lt)
            in_95 = float(np.quantile(y_rep, 0.025)) <= obs_b <= float(np.quantile(y_rep, 0.975))
            loco_rows.append({
                "held_out_cohort": r["cohort"], "marker": nm,
                "obs_HR": math.exp(obs_b),
                "pred_HR_median": float(np.median(np.exp(y_rep))),
                "pred_HR_low": float(np.quantile(np.exp(y_rep), 0.025)),
                "pred_HR_high": float(np.quantile(np.exp(y_rep), 0.975)),
                "P_pred_HR_gt_1": float(np.mean(f_sub["theta_new_s"] > 0.0)),
                "ppc_two_sided_p": p_two,
                "covered_by_95_PrI": in_95,
            })
    pd.DataFrame(loco_rows).to_csv(REV / "bayes_layer2_loco_ppc.csv", index=False)

    df_m = pd.DataFrame(meta_rows)
    df_m.to_csv(REV / "bayes_layer2_meta.csv", index=False)

    # Save 20,000 posterior draws for plotting smooth KDEs in Figure 7
    pd.DataFrame({
        "PDAC8_mu": post_store["PDAC8"]["mu_s"][:20000],
        "Moffitt_mu": post_store["Moffitt_Basal"]["mu_s"][:20000],
        "Diff_mu": post_store["Moffitt_minus_PDAC8"]["mu_s"][:20000],
        "PDAC8_pred": post_store["PDAC8"]["theta_new_s"][:20000],
        "Moffitt_pred": post_store["Moffitt_Basal"]["theta_new_s"][:20000],
    }).to_csv(REV / "bayes_layer2_posterior_draws.csv", index=False)

    return df_m, pd.DataFrame(loco_rows), {
        "P_Moffitt_gt_PDAC8_indep": p_sup_indep,
        "P_Moffitt_gt_PDAC8_paired": p_sup_paired,
        "BF_Moffitt_gt_PDAC8_paired": bf_sup_paired,
    }


# ══════════════════════════════════════════════════════════════════════
# LAYER 3: BAYESIAN MECHANISTIC ATTRIBUTION & CONFOUNDING DECOMPOSITION
# ══════════════════════════════════════════════════════════════════════
def jzs_log_bf_10(y, X, r_scale=math.sqrt(2.0) / 2.0):
    """
    Exact Zellner-Siow / JZS Bayes Factor BF_10 (Liang et al. 2008; Rouder & Morey 2012)
    for standardized Gaussian linear regression y ~ 1 + X*beta with:
      beta | sigma^2, g ~ N(0, g * sigma^2 * (X'X)^-1)
      g ~ InvGamma(1/2, r_scale^2 / 2)   [equivalent to multivariate Cauchy prior with scale r_scale]
    Returns (log_BF10, R2_ols, bayes_R2_median, bayes_R2_low, bayes_R2_high).
    """
    y = np.asarray(y, dtype=float)
    y = y - np.mean(y)
    n = len(y)
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    X = X - X.mean(axis=0, keepdims=True)
    p = X.shape[1]

    XtX = X.T @ X
    beta_ols = linalg.solve(XtX, X.T @ y)
    yhat_ols = X @ beta_ols
    sst = float(np.sum(y ** 2))
    ssr = float(np.sum(yhat_ols ** 2))
    R2 = ssr / sst

    # Exact 1D numerical integration over u = log(g) in [-25, 30] for numerical stability
    # Integrand for BF_10(g) * p(g):
    # log BF_10(g) = ((n - p - 1)/2) * log(1 + g) - ((n - 1)/2) * log(1 + g*(1 - R2))
    # p(g) dg = (r / sqrt(2*pi)) * g^(-3/2) * exp(-r^2 / (2*g)) dg
    # With u = log(g), dg = g du:
    # log[BF_10(e^u) * p(e^u) * e^u] = log(r) - 0.5*log(2*pi) - 0.5*u - r^2/(2*e^u)
    #   + 0.5*(n - p - 1)*log(1 + e^u) - 0.5*(n - 1)*log(1 + e^u*(1 - R2))
    u_grid = np.linspace(-20.0, 28.0, 4000)
    du = u_grid[1] - u_grid[0]
    g_grid = np.exp(u_grid)
    log_int = (
        np.log(r_scale) - 0.5 * np.log(2.0 * np.pi)
        - 0.5 * u_grid - (r_scale ** 2) / (2.0 * g_grid)
        + 0.5 * (n - p - 1) * np.log1p(g_grid)
        - 0.5 * (n - 1) * np.log1p(g_grid * (1.0 - R2))
    )
    m = np.max(log_int)
    w = np.exp(log_int - m)
    log_bf10 = float(m + np.log(np.sum(w) * du))
    p_u = w / np.sum(w)

    # Exact Gelman Bayesian R^2 (2019) via 20,000 exact draws from posterior p(g, sigma^2, beta | y)
    n_draws = 20000
    g_s = g_grid[RNG.choice(len(g_grid), size=n_draws, p=p_u)]
    shrink = g_s / (1.0 + g_s)
    # Posterior scale of sigma^2 | g, y: InvGamma((n-1)/2, rate = 0.5 * sst * (1 - shrink * R2))
    a_sig = 0.5 * (n - 1)
    b_sig = 0.5 * sst * (1.0 - shrink * R2)
    sigma2_s = b_sig / RNG.gamma(shape=a_sig, scale=1.0, size=n_draws)

    # Posterior beta | g, sigma^2, y ~ N(shrink * beta_ols, shrink * sigma^2 * (X'X)^-1)
    L_inv = linalg.cholesky(linalg.inv(XtX), lower=True)
    Z = RNG.standard_normal((n_draws, p))
    beta_s = shrink[:, None] * beta_ols[None, :] + np.sqrt(shrink * sigma2_s)[:, None] * (Z @ L_inv.T)

    # Fitted variance var_fit = (1/n) * ||X beta||^2 = (1/n) * beta' (X'X) beta
    var_fit = np.einsum("ij,jk,ik->i", beta_s, XtX, beta_s) / n
    bayes_r2_s = var_fit / (var_fit + sigma2_s)

    return {
        "log_BF10": log_bf10,
        "log10_BF10": log_bf10 / np.log(10.0),
        "R2_ols": float(R2),
        "bayes_R2_median": float(np.median(bayes_r2_s)),
        "bayes_R2_low": float(np.quantile(bayes_r2_s, 0.025)),
        "bayes_R2_high": float(np.quantile(bayes_r2_s, 0.975)),
        "beta_means": beta_s.mean(axis=0).tolist(),
        "beta_lows": np.quantile(beta_s, 0.025, axis=0).tolist(),
        "beta_highs": np.quantile(beta_s, 0.975, axis=0).tolist(),
        "P_beta_gt_0": (beta_s > 0.0).mean(axis=0).tolist(),
        "bayes_r2_draws": bayes_r2_s,
    }

def run_layer3():
    rows = []
    pair_rows = []
    r2_draws_store = {}

    def zsc(x):
        x = np.asarray(x, dtype=float)
        return (x - x.mean()) / x.std(ddof=1)

    def rank_int(x):
        r = stats.rankdata(x)
        return stats.norm.ppf((r - 0.375) / (len(r) + 0.25))

    for cohort in ["TCGA", "QCMG"]:
        clin = pd.read_csv(REV / f"bayes_export_{cohort}.csv")
        xc = pd.read_csv(REV / f"{cohort}_xcell.csv").rename(columns={"Unnamed: 0": "sampleId"})
        est = pd.read_csv(REV / f"{cohort}_estimate.csv").rename(columns={"sample": "sampleId"})

        m = clin.merge(xc[["sampleId", "Macrophages", "ImmuneScore"]], on="sampleId", how="inner")
        m = m.merge(est[["sampleId", "immune", "stromal", "estimate"]], on="sampleId", how="inner")

        for transform_name, tf in [("RankINT_primary", rank_int), ("RawZ_sensitivity", zsc)]:
            y = tf(m["z"].values)
            x_basal = tf(m["moffitt_basal_z"].values)
            x_mac = tf(m["Macrophages"].values)
            x_est = tf(m["immune"].values)

            for myeloid_name, x_mye in [("xCell_Macrophages", x_mac), ("ESTIMATE_Immune", x_est)]:
                for r_label, r_val in [("JZS_default_0.707", math.sqrt(2.0) / 2.0), ("JZS_narrow_0.5", 0.5), ("JZS_wide_1.0", 1.0)]:
                    if r_label != "JZS_default_0.707" and not (transform_name == "RankINT_primary" and myeloid_name == "xCell_Macrophages"):
                        continue
                    m1 = jzs_log_bf_10(y, x_basal, r_scale=r_val)
                    m2 = jzs_log_bf_10(y, x_mye, r_scale=r_val)
                    m3 = jzs_log_bf_10(y, np.column_stack([x_basal, x_mye]), r_scale=r_val)

                    lbfs = np.array([0.0, m1["log_BF10"], m2["log_BF10"], m3["log_BF10"]])
                    lbfs_shift = lbfs - np.max(lbfs)
                    pmp = np.exp(lbfs_shift) / np.sum(np.exp(lbfs_shift))

                    r2_u_mye = m3["bayes_r2_draws"] - m1["bayes_r2_draws"]
                    r2_u_bas = m3["bayes_r2_draws"] - m2["bayes_r2_draws"]
                    r2_shared = m1["bayes_r2_draws"] + m2["bayes_r2_draws"] - m3["bayes_r2_draws"]

                    for m_idx, (m_name, res) in enumerate([
                        ("M1_TumorBasal", m1), ("M2_MyeloidAdmixture", m2), ("M3_DualAxis", m3)
                    ], start=1):
                        rows.append({
                            "cohort": cohort, "n": len(m), "transform": transform_name,
                            "myeloid_proxy": myeloid_name, "prior": r_label,
                            "model": m_name,
                            "log10_BF10": res["log10_BF10"],
                            "posterior_model_prob": float(pmp[m_idx]),
                            "R2_ols": res["R2_ols"],
                            "bayes_R2_median": res["bayes_R2_median"],
                            "bayes_R2_low": res["bayes_R2_low"],
                            "bayes_R2_high": res["bayes_R2_high"],
                        })

                    pair_rows.append({
                        "cohort": cohort, "n": len(m), "transform": transform_name,
                        "myeloid_proxy": myeloid_name, "prior": r_label,
                        "log10_BF_Myeloid_vs_Basal": m2["log10_BF10"] - m1["log10_BF10"],
                        "log10_BF_Dual_vs_Basal": m3["log10_BF10"] - m1["log10_BF10"],
                        "log10_BF_Dual_vs_Myeloid": m3["log10_BF10"] - m2["log10_BF10"],
                        "P_M0_Null": float(pmp[0]),
                        "P_M1_Basal": float(pmp[1]),
                        "P_M2_Myeloid": float(pmp[2]),
                        "P_M3_Dual": float(pmp[3]),
                        "R2_M1_Basal_med": m1["bayes_R2_median"],
                        "R2_M1_Basal_low": m1["bayes_R2_low"],
                        "R2_M1_Basal_high": m1["bayes_R2_high"],
                        "R2_M2_Myeloid_med": m2["bayes_R2_median"],
                        "R2_M2_Myeloid_low": m2["bayes_R2_low"],
                        "R2_M2_Myeloid_high": m2["bayes_R2_high"],
                        "R2_M3_Dual_med": m3["bayes_R2_median"],
                        "R2_M3_Dual_low": m3["bayes_R2_low"],
                        "R2_M3_Dual_high": m3["bayes_R2_high"],
                        "R2_unique_Myeloid_med": float(np.median(r2_u_mye)),
                        "R2_unique_Basal_med": float(np.median(r2_u_bas)),
                        "R2_shared_med": float(np.median(r2_shared)),
                        "joint_beta_Basal": m3["beta_means"][0],
                        "joint_beta_Myeloid": m3["beta_means"][1],
                    })
                    if transform_name == "RankINT_primary" and r_label == "JZS_default_0.707" and myeloid_name == "xCell_Macrophages":
                        r2_draws_store[cohort] = {
                            "M1_Basal": m1["bayes_r2_draws"],
                            "M2_Myeloid": m2["bayes_r2_draws"],
                            "M3_Dual": m3["bayes_r2_draws"],
                        }

    df_l3 = pd.DataFrame(rows)
    df_l3_cmp = pd.DataFrame(pair_rows)
    df_l3.to_csv(REV / "bayes_layer3_models.csv", index=False)
    df_l3_cmp.to_csv(REV / "bayes_layer3_comparison.csv", index=False)
    return df_l3, df_l3_cmp


if __name__ == "__main__":
    print("=== RUNNING LAYER 1: SINGLE-CELL HIERARCHICAL PARTIAL POOLING ===")
    df_l1, df_sh = run_layer1()
    print(df_l1[(df_l1.tier == "all_doublet_filtered") & (df_l1.contrast == "EMT_vs_Mal") & (df_l1.prior == "hn_0.5")][
        ["program", "pooled_diff_all_cells", "bayes_mu_median", "bayes_mu_ci_low", "bayes_mu_ci_high", "P_mu_lt_0", "icc_median", "log10_BF_hier_vs_pool"]
    ].to_string(index=False))
    print("\n--- Layer 1 Prior Sensitivity (Moffitt.Basal.25, EMT vs Mal) ---")
    print(df_l1[(df_l1.tier == "all_doublet_filtered") & (df_l1.contrast == "EMT_vs_Mal") & (df_l1.program == "Moffitt.Basal.25")][
        ["prior", "bayes_mu_median", "bayes_mu_ci_low", "bayes_mu_ci_high", "P_mu_lt_0", "log10_BF_hier_vs_pool"]
    ].to_string(index=False))
    print("\n--- Layer 1 Strict Epithelial Gate (EMT vs Mal) ---")
    print(df_l1[(df_l1.tier == "strict_epithelial") & (df_l1.contrast == "EMT_vs_Mal") & (df_l1.program.isin(["Moffitt.Basal.25", "ICGC.Squamous.Up", "ISR"]))][
        ["program", "bayes_mu_median", "bayes_mu_ci_low", "bayes_mu_ci_high", "P_mu_lt_0", "log10_BF_hier_vs_pool"]
    ].to_string(index=False))
    print("\n--- Layer 1 Mal vs Norm (CNV & Basal, all_doublet_filtered) ---")
    print(df_l1[(df_l1.tier == "all_doublet_filtered") & (df_l1.contrast == "Mal_vs_Norm") & (df_l1.program.isin(["cnv", "Moffitt.Basal.25", "ICGC.Squamous.Up"]))][
        ["program", "bayes_mu_median", "bayes_mu_ci_low", "bayes_mu_ci_high", "P_mu_gt_0", "log10_BF_hier_vs_pool"]
    ].to_string(index=False))

    print("\n=== RUNNING LAYER 2: FIVE-COHORT HIERARCHICAL BAYESIAN META-ANALYSIS ===")
    df_l2, df_loco, sup_stats = run_layer2()
    print(df_l2[df_l2.prior == "hn_0.5"][
        ["marker", "HR_median", "HR_low", "HR_high", "tau_median", "P_HR_gt_1_00", "P_HR_gt_1_25", "HR_pred_low", "HR_pred_high", "P_pred_HR_gt_1_00", "P_pred_HR_gt_1_20"]
    ].to_string(index=False))
    print("\n--- Layer 2 Head-to-Head Superiority ---")
    print(json.dumps(sup_stats, indent=2))
    print("\n--- Layer 2 Prior Sensitivity (PDAC8 & Moffitt_Basal) ---")
    print(df_l2[df_l2.marker.isin(["PDAC8", "Moffitt_Basal", "Moffitt_minus_PDAC8"])][
        ["marker", "prior", "HR_median", "HR_low", "HR_high", "P_HR_gt_1_00", "P_HR_gt_1_25", "P_pred_HR_gt_1_00"]
    ].to_string(index=False))
    print("\n--- Layer 2 LOCO Posterior Predictive Check ---")
    print(df_loco.to_string(index=False))

    print("\n=== RUNNING LAYER 3: BAYESIAN MECHANISTIC ATTRIBUTION (EXACT JZS BAYES FACTORS) ===")
    df_l3, df_l3_cmp = run_layer3()
    print(df_l3_cmp.to_string(index=False))

    summary_json = {
        "layer2_superiority": sup_stats,
        "layer1_basal_emt_vs_mal": df_l1[(df_l1.tier == "all_doublet_filtered") & (df_l1.contrast == "EMT_vs_Mal") & (df_l1.program == "Moffitt.Basal.25") & (df_l1.prior == "hn_0.5")].iloc[0].to_dict(),
        "layer2_primary": df_l2[df_l2.prior == "hn_0.5"].to_dict(orient="records"),
        "layer3_primary": df_l3_cmp[df_l3_cmp.prior == "JZS_default_0.707"].to_dict(orient="records"),
    }
    (REV / "bayes_master_summary.json").write_text(json.dumps(summary_json, indent=2))
    print("\nALL 3 HIERARCHICAL BAYESIAN LAYERS COMPLETED SUCCESSFULLY!")
