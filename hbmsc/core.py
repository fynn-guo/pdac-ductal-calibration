"""Core exact-quadrature statistical engine for HB-MSC (Layers 1-3)."""
import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import linalg, stats


def _log_prior_halfnorm(x: np.ndarray, scale: float) -> np.ndarray:
    return np.log(2.0) + stats.norm.logpdf(x, loc=0.0, scale=scale)


def _log_prior_halfcauchy(x: np.ndarray, scale: float) -> np.ndarray:
    return np.log(2.0) + stats.cauchy.logpdf(x, loc=0.0, scale=scale)


def rank_inverse_normal(x: Sequence[float]) -> np.ndarray:
    """Blom rank-based inverse normal transformation (outlier-robust Gaussianization)."""
    arr = np.asarray(x, dtype=float)
    r = stats.rankdata(arr)
    return stats.norm.ppf((r - 0.375) / (len(r) + 0.25))


def fit_layer1_partial_pooling(
    deltas: Sequence[float],
    n1: Sequence[int],
    n2: Sequence[int],
    prior_tau: str = "hn_0.5",
    mu_prior_sd: float = 1.0,
    sig_prior_sd: float = 1.0,
    n_draws: int = 50000,
    seed: int = 20261228,
) -> Dict:
    """
    Layer 1: Exact Normal-Normal Hierarchical Bayesian Partial-Pooling Model.
      Delta_j | theta_j, sigma_w ~ N(theta_j, sigma_w^2 * v_j),  v_j = 1/n1_j + 1/n2_j
      theta_j | mu, tau          ~ N(mu, tau^2)
    Returns exact marginal-likelihood Bayes factor log10 BF(hier vs complete pooling),
    posterior summaries of (mu, tau, sigma_w, ICC), and per-specimen shrunk posteriors.
    """
    rng = np.random.default_rng(seed)
    deltas = np.asarray(deltas, dtype=float)
    v_vec = 1.0 / np.asarray(n1, dtype=float) + 1.0 / np.asarray(n2, dtype=float)
    J = len(deltas)
    s0_inv2 = 1.0 / (mu_prior_sd ** 2)

    sd_obs = max(float(np.std(deltas, ddof=1)), 1e-4)
    tau_max = max(4.0 * sd_obs, 1.5)
    sig_max = max(4.0 * sd_obs / math.sqrt(float(np.median(v_vec))), 1.5)

    tau_grid = np.linspace(1e-5, tau_max, 140)
    sig_grid = np.linspace(1e-5, sig_max, 140)
    dt, ds = tau_grid[1] - tau_grid[0], sig_grid[1] - sig_grid[0]

    T, S = np.meshgrid(tau_grid, sig_grid, indexing="ij")
    V = T[:, :, None] ** 2 + (S[:, :, None] ** 2) * v_vec[None, None, :]
    invV = 1.0 / V
    sum_invV = invV.sum(axis=2)
    sum_d_invV = (deltas[None, None, :] * invV).sum(axis=2)
    sum_d2_invV = ((deltas[None, None, :] ** 2) * invV).sum(axis=2)
    prec_mu = s0_inv2 + sum_invV
    mu_hat = sum_d_invV / prec_mu

    log_lik = (
        -0.5 * J * np.log(2.0 * np.pi)
        - 0.5 * np.log(V).sum(axis=2)
        - 0.5 * np.log(mu_prior_sd ** 2)
        - 0.5 * np.log(prec_mu)
        - 0.5 * (sum_d2_invV - (sum_d_invV ** 2) / prec_mu)
    )
    if prior_tau == "hn_0.5":
        lp_tau = _log_prior_halfnorm(T, 0.5)
    elif prior_tau == "hn_0.25":
        lp_tau = _log_prior_halfnorm(T, 0.25)
    elif prior_tau == "hc_0.25":
        lp_tau = _log_prior_halfcauchy(T, 0.25)
    else:
        raise ValueError(f"Unsupported prior_tau: {prior_tau}")
    lp_sig = _log_prior_halfnorm(S, sig_prior_sd)

    lj = log_lik + lp_tau + lp_sig
    m_max = np.max(lj)
    w_un = np.exp(lj - m_max)
    log_Z_hier = float(m_max + np.log(np.sum(w_un) * dt * ds))
    w_post = w_un / np.sum(w_un)

    # Complete-pooling null model (tau = 0)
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
    lj0 = log_lik0 + _log_prior_halfnorm(sig_grid, sig_prior_sd)
    m0 = np.max(lj0)
    log_Z_pool = float(m0 + np.log(np.sum(np.exp(lj0 - m0)) * ds))

    flat_idx = rng.choice(w_post.size, size=n_draws, p=w_post.ravel())
    it, is_ = np.unravel_index(flat_idx, w_post.shape)
    tau_s, sig_s = tau_grid[it], sig_grid[is_]
    mu_s = rng.normal(mu_hat[it, is_], 1.0 / np.sqrt(prec_mu[it, is_]))

    tau2_s = tau_s[:, None] ** 2
    s2v_s = (sig_s[:, None] ** 2) * v_vec[None, :]
    B_s = s2v_s / (s2v_s + tau2_s)
    theta_s = rng.normal((1.0 - B_s) * deltas[None, :] + B_s * mu_s[:, None], np.sqrt(tau2_s * B_s))
    icc_s = (tau_s ** 2) / (tau_s ** 2 + (sig_s ** 2) * float(np.median(v_vec)))

    return {
        "J": J,
        "mu_median": float(np.median(mu_s)),
        "mu_ci_low": float(np.quantile(mu_s, 0.025)),
        "mu_ci_high": float(np.quantile(mu_s, 0.975)),
        "P_mu_lt_0": float(np.mean(mu_s < 0.0)),
        "P_mu_gt_0": float(np.mean(mu_s > 0.0)),
        "tau_median": float(np.median(tau_s)),
        "icc_median": float(np.median(icc_s)),
        "log10_BF_hier_vs_pool": float((log_Z_hier - log_Z_pool) / np.log(10.0)),
        "shrinkage_B_mean": B_s.mean(axis=0).tolist(),
        "theta_means": theta_s.mean(axis=0).tolist(),
        "theta_lows": np.quantile(theta_s, 0.025, axis=0).tolist(),
        "theta_highs": np.quantile(theta_s, 0.975, axis=0).tolist(),
    }


def fit_layer2_survival_meta(
    betas: Sequence[float],
    ses: Sequence[float],
    prior_tau: str = "hn_0.5",
    mu_prior_sd: float = 1.0,
    mcid_hr: float = 1.25,
    n_draws: int = 100000,
    seed: int = 20261228,
) -> Dict:
    """
    Layer 2: Exact Hierarchical Bayesian Random-Effects Survival Meta-Analysis.
    Computes pooled HR posterior, MCID exceedance P(HR > mcid_hr | data), and
    future-cohort posterior predictive distribution HR_new = exp(theta_new).
    """
    rng = np.random.default_rng(seed)
    betas = np.asarray(betas, dtype=float)
    ses = np.asarray(ses, dtype=float)
    K = len(betas)
    s0_inv2 = 1.0 / (mu_prior_sd ** 2)

    tau_grid = np.linspace(1e-5, 2.0, 2000)
    dt = tau_grid[1] - tau_grid[0]
    V = tau_grid[:, None] ** 2 + ses[None, :] ** 2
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
        lp_tau = _log_prior_halfnorm(tau_grid, 0.5)
    elif prior_tau == "hn_0.25":
        lp_tau = _log_prior_halfnorm(tau_grid, 0.25)
    elif prior_tau == "hc_0.25":
        lp_tau = _log_prior_halfcauchy(tau_grid, 0.25)
    else:
        raise ValueError(f"Unsupported prior_tau: {prior_tau}")

    lj = log_lik + lp_tau
    m_max = np.max(lj)
    w = np.exp(lj - m_max)
    p_tau = w / np.sum(w)

    idx = rng.choice(len(tau_grid), size=n_draws, p=p_tau)
    tau_s = tau_grid[idx]
    mu_s = rng.normal(mu_hat[idx], 1.0 / np.sqrt(prec_mu[idx]))
    theta_new_s = rng.normal(mu_s, tau_s)
    hr_s, hr_new_s = np.exp(mu_s), np.exp(theta_new_s)

    return {
        "K": K,
        "HR_median": float(np.median(hr_s)),
        "HR_low": float(np.quantile(hr_s, 0.025)),
        "HR_high": float(np.quantile(hr_s, 0.975)),
        "tau_median": float(np.median(tau_s)),
        "P_HR_gt_1_00": float(np.mean(hr_s > 1.00)),
        "P_HR_gt_MCID": float(np.mean(hr_s > mcid_hr)),
        "HR_pred_low": float(np.quantile(hr_new_s, 0.025)),
        "HR_pred_high": float(np.quantile(hr_new_s, 0.975)),
        "P_pred_HR_gt_1_00": float(np.mean(hr_new_s > 1.00)),
        "P_pred_HR_gt_1_20": float(np.mean(hr_new_s > 1.20)),
        "theta_new_draws": theta_new_s,
    }


def run_layer2_loco_ppc(
    cohorts: Sequence[str],
    betas: Sequence[float],
    ses: Sequence[float],
    prior_tau: str = "hn_0.5",
    seed: int = 20261228,
) -> pd.DataFrame:
    """Leave-One-Cohort-Out (LOCO) Posterior Predictive Calibration audit."""
    rng = np.random.default_rng(seed)
    betas = np.asarray(betas, dtype=float)
    ses = np.asarray(ses, dtype=float)
    rows = []
    for i, c in enumerate(cohorts):
        mask = np.arange(len(cohorts)) != i
        fit = fit_layer2_survival_meta(betas[mask], ses[mask], prior_tau=prior_tau, n_draws=60000, seed=seed + i)
        y_rep = rng.normal(fit["theta_new_draws"], ses[i])
        p_lt = float(np.mean(y_rep <= betas[i]))
        lo, hi = float(np.quantile(y_rep, 0.025)), float(np.quantile(y_rep, 0.975))
        rows.append({
            "held_out_cohort": c,
            "obs_HR": math.exp(betas[i]),
            "pred_HR_low": math.exp(lo),
            "pred_HR_high": math.exp(hi),
            "ppc_two_sided_p": 2.0 * min(p_lt, 1.0 - p_lt),
            "covered_by_95_PrI": bool(lo <= betas[i] <= hi),
        })
    return pd.DataFrame(rows)


def _jzs_single(y: np.ndarray, X: np.ndarray, r_scale: float, rng: np.random.Generator) -> Dict:
    y = y - np.mean(y)
    n = len(y)
    X = X[:, None] if X.ndim == 1 else X
    X = X - X.mean(axis=0, keepdims=True)
    p = X.shape[1]
    XtX = X.T @ X
    beta_ols = linalg.solve(XtX, X.T @ y)
    sst = float(np.sum(y ** 2))
    R2 = float(np.sum((X @ beta_ols) ** 2)) / sst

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

    n_draws = 20000
    g_s = g_grid[rng.choice(len(g_grid), size=n_draws, p=p_u)]
    shrink = g_s / (1.0 + g_s)
    sigma2_s = (0.5 * sst * (1.0 - shrink * R2)) / rng.gamma(0.5 * (n - 1), 1.0, size=n_draws)
    L_inv = linalg.cholesky(linalg.inv(XtX), lower=True)
    beta_s = shrink[:, None] * beta_ols[None, :] + np.sqrt(shrink * sigma2_s)[:, None] * (rng.standard_normal((n_draws, p)) @ L_inv.T)
    var_fit = np.einsum("ij,jk,ik->i", beta_s, XtX, beta_s) / n
    r2_s = var_fit / (var_fit + sigma2_s)
    return {
        "log_BF10": log_bf10,
        "log10_BF10": log_bf10 / np.log(10.0),
        "bayes_R2_median": float(np.median(r2_s)),
        "bayes_R2_low": float(np.quantile(r2_s, 0.025)),
        "bayes_R2_high": float(np.quantile(r2_s, 0.975)),
    }


def fit_layer3_jzs_attribution(
    signature: Sequence[float],
    intrinsic_axis: Sequence[float],
    confounder_axis: Sequence[float],
    use_rank_int: bool = True,
    r_scale: float = math.sqrt(2.0) / 2.0,
    seed: int = 20261228,
) -> Dict:
    """
    Layer 3: Exact Zellner-Siow (JZS) Bayesian Mechanistic Attribution & Confounding Decomposition.
    Compares M0 (Null), M1 (Tumor-Intrinsic), M2 (Confounder/Admixture), M3 (Dual-Axis).
    """
    rng = np.random.default_rng(seed)
    tf = rank_inverse_normal if use_rank_int else (lambda a: (np.asarray(a, float) - np.mean(a)) / np.std(a, ddof=1))
    y, x1, x2 = tf(signature), tf(intrinsic_axis), tf(confounder_axis)
    m1 = _jzs_single(y, x1, r_scale, rng)
    m2 = _jzs_single(y, x2, r_scale, rng)
    m3 = _jzs_single(y, np.column_stack([x1, x2]), r_scale, rng)

    lbfs = np.array([0.0, m1["log_BF10"], m2["log_BF10"], m3["log_BF10"]])
    pmp = np.exp(lbfs - np.max(lbfs))
    pmp /= np.sum(pmp)

    return {
        "n": len(y),
        "transform": "RankINT" if use_rank_int else "RawZ",
        "log10_BF_Confounder_vs_Intrinsic": m2["log10_BF10"] - m1["log10_BF10"],
        "log10_BF_Dual_vs_Confounder": m3["log10_BF10"] - m2["log10_BF10"],
        "P_M0_Null": float(pmp[0]),
        "P_M1_Intrinsic": float(pmp[1]),
        "P_M2_Confounder": float(pmp[2]),
        "P_M3_Dual": float(pmp[3]),
        "R2_M1_Intrinsic": m1["bayes_R2_median"],
        "R2_M2_Confounder": m2["bayes_R2_median"],
        "R2_M3_Dual": m3["bayes_R2_median"],
    }
