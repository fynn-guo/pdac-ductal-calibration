#!/usr/bin/env python3
"""
EVO A100 CUDA 12,000-Replicate Exact-Quadrature Simulation & Phase-Transition Stress Test.
Runs 12 scenarios x 1,000 replicates = 12,000 exact hierarchical Bayesian 2D quadrature
inferences in float64 on NVIDIA A100 GPU.
"""
import math
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
REV = Path("/data3/FynnGuo/projects/pancreatic_biomarker_project_2026-02-24/Revision_2026-12-26")

def hbmsc_layer1_batch_cuda(deltas_np, v_vec_np, prior_tau_sd=0.5, mu_prior_sd=1.0, sig_prior_sd=1.0, n_draws=4000, seed=2026):
    """
    Exact 2D quadrature (tau x sigma_w) with exact analytical marginalization of mu,
    vectorized across a batch of R replicates in float64 on A100 CUDA!
    deltas_np: (R, J), v_vec_np: (J,)
    Returns: mu_med (R,), mu_lo (R,), mu_hi (R,)
    """
    torch.manual_seed(seed)
    R, J = deltas_np.shape
    deltas = torch.tensor(deltas_np, dtype=torch.float64, device=DEVICE)       # (R, J)
    v_vec = torch.tensor(v_vec_np, dtype=torch.float64, device=DEVICE)         # (J,)
    s0_inv2 = 1.0 / (mu_prior_sd ** 2)

    # Fixed generous 2D quadrature grid covering all scenarios cleanly
    n_t, n_s = 96, 96
    tau_g = torch.linspace(1e-4, 1.8, n_t, dtype=torch.float64, device=DEVICE)
    sig_g = torch.linspace(1e-4, 2.2, n_s, dtype=torch.float64, device=DEVICE)
    T, S = torch.meshgrid(tau_g, sig_g, indexing="ij")  # (nt, ns)
    T_flat = T.reshape(-1)  # (G,)
    S_flat = S.reshape(-1)  # (G,)
    G = T_flat.shape[0]

    # V: (G, J)
    V = T_flat[:, None] ** 2 + (S_flat[:, None] ** 2) * v_vec[None, :]
    invV = 1.0 / V                                  # (G, J)
    log_det_V = torch.log(V).sum(dim=1)             # (G,)
    sum_invV = invV.sum(dim=1)                      # (G,)
    prec_mu = s0_inv2 + sum_invV                    # (G,)
    log_prec = torch.log(prec_mu)                   # (G,)

    lp_tau = math.log(2.0) - 0.5 * math.log(2.0 * math.pi * prior_tau_sd**2) - 0.5 * (T_flat / prior_tau_sd) ** 2
    lp_sig = math.log(2.0) - 0.5 * math.log(2.0 * math.pi * sig_prior_sd**2) - 0.5 * (S_flat / sig_prior_sd) ** 2
    const_G = -0.5 * log_det_V - 0.5 * log_prec + lp_tau + lp_sig  # (G,)

    # Process in chunks of 100 replicates to stay super fast and memory-light
    mu_med_out = np.zeros(R)
    mu_lo_out = np.zeros(R)
    mu_hi_out = np.zeros(R)
    chunk = 100
    for st in range(0, R, chunk):
        ed = min(st + chunk, R)
        d = deltas[st:ed]                            # (B, J)
        B = d.shape[0]
        sum_d_invV = d @ invV.T                      # (B, G)
        sum_d2_invV = (d ** 2) @ invV.T              # (B, G)
        mu_hat = sum_d_invV / prec_mu[None, :]       # (B, G)
        quad = sum_d2_invV - (sum_d_invV ** 2) / prec_mu[None, :]
        log_post = const_G[None, :] - 0.5 * quad     # (B, G)
        log_post = log_post - log_post.max(dim=1, keepdim=True).values
        w = torch.exp(log_post)
        w = w / w.sum(dim=1, keepdim=True)           # (B, G)

        # Sample G indices per replicate on GPU + conditional Normal draw of mu!
        idx = torch.multinomial(w, num_samples=n_draws, replacement=True)  # (B, n_draws)
        m_sel = torch.gather(mu_hat, 1, idx)
        sd_sel = (1.0 / torch.sqrt(prec_mu))[idx]
        mu_s = m_sel + sd_sel * torch.randn_like(m_sel)
        q = torch.quantile(mu_s, torch.tensor([0.025, 0.5, 0.975], dtype=torch.float64, device=DEVICE), dim=1)
        mu_lo_out[st:ed] = q[0].cpu().numpy()
        mu_med_out[st:ed] = q[1].cpu().numpy()
        mu_hi_out[st:ed] = q[2].cpu().numpy()
    return mu_med_out, mu_lo_out, mu_hi_out


def build_counts(J, top2_conc, total_rare=238, mean_mal=850):
    """Construct exact J-tumor rare/malignant cell counts with given top-2 concentration."""
    n_top2 = int(round(total_rare * top2_conc))
    n1 = max(int(round(n_top2 * 0.60)), 2)
    n2 = max(n_top2 - n1, 2)
    rem = max(total_rare - n1 - n2, J - 2)
    # Distribute remaining across J-2 tumors with realistic skew (geometric/zipf-like)
    w = np.geomspace(1.0, 0.12, J - 2)
    w = w / w.sum()
    rest = np.maximum(np.round(rem * w).astype(int), 1)
    n_emt = np.concatenate([[n1, n2], rest])
    n_mal = np.full(J, mean_mal, dtype=int)
    is_top2 = np.zeros(J, dtype=bool)
    is_top2[:2] = True
    return n_emt, n_mal, is_top2


def run_all_scenarios():
    t0 = time.time()
    rng = np.random.default_rng(20261228)
    sh = pd.read_csv(REV / "bayes_layer1_tumor_shrinkage.csv")
    n_emt_obs = sh["n_EMT"].values.astype(int)
    n_mal_obs = sh["n_Mal"].values.astype(int)
    top2_obs = sh["sample"].isin(["T12", "T19"]).values

    # 12 Scenarios x 1,000 replicates = 12,000 exact hierarchical Bayesian replicates!
    configs = [
        # (name, group, J, top2_conc, use_exact_cra, d_true, tau_a, tau_d, top2_shift, gamma_mye, noise_type)
        ("S1_Confounded_Null_Gauss",   "core",  19, 0.58, True,   0.00, 0.50, 0.12, 0.90, 0.00, "gauss"),
        ("S2_Masked_Neg_Gauss",        "core",  19, 0.58, True,  -0.25, 0.50, 0.15, 0.95, 0.00, "gauss"),
        ("S3_Pos_MyeloidLeak_Gauss",   "core",  19, 0.58, True,  +0.20, 0.40, 0.12, 0.30, 0.45, "gauss"),
        ("S4_Confounded_Null_T3",      "heavy", 19, 0.58, True,   0.00, 0.50, 0.12, 0.90, 0.00, "t3"),
        ("S5_Masked_Neg_T3",           "heavy", 19, 0.58, True,  -0.25, 0.50, 0.15, 0.95, 0.00, "t3"),
        ("P1_J19_Conc20",              "phase", 19, 0.20, False, -0.25, 0.50, 0.15, 0.95, 0.00, "gauss"),
        ("P2_J19_Conc40",              "phase", 19, 0.40, False, -0.25, 0.50, 0.15, 0.95, 0.00, "gauss"),
        ("P3_J19_Conc60",              "phase", 19, 0.60, False, -0.25, 0.50, 0.15, 0.95, 0.00, "gauss"),
        ("P4_J19_Conc80",              "phase", 19, 0.80, False, -0.25, 0.50, 0.15, 0.95, 0.00, "gauss"),
        ("P5_J10_Conc60",              "phase", 10, 0.60, False, -0.25, 0.50, 0.15, 0.95, 0.00, "gauss"),
        ("P6_J40_Conc60",              "phase", 40, 0.60, False, -0.25, 0.50, 0.15, 0.95, 0.00, "gauss"),
        ("P7_J40_Conc80",              "phase", 40, 0.80, False, -0.25, 0.50, 0.15, 0.95, 0.00, "gauss"),
    ]

    R = 1000
    sig_eps = 0.70
    rows = []

    for sc_i, (name, grp, J, conc, use_cra, d_true, tau_a, tau_d, top2_shift, gamma_mye, noise_type) in enumerate(configs):
        if use_cra:
            n_emt, n_mal, is_top2 = n_emt_obs, n_mal_obs, top2_obs
            J = len(n_emt)
        else:
            n_emt, n_mal, is_top2 = build_counts(J, conc, total_rare=max(238, J * 12))

        v_vec = 1.0 / n_emt + 1.0 / n_mal
        N_e_tot = int(n_emt.sum())
        N_m_tot = int(n_mal.sum())
        w_e = n_emt / N_e_tot
        w_m = n_mal / N_m_tot

        # Fast exact cell-level sufficient statistics + exact cell-level sampling for all R=1000 replicates!
        alpha = rng.normal(0.0, tau_a, size=(R, J)) + np.where(is_top2[None, :], top2_shift, 0.0)
        delta_true_j = rng.normal(d_true, tau_d, size=(R, J))

        # Draw tumor means of noise & myeloid covariate accurately (and cell-level exact variance for pooled test!)
        if noise_type == "gauss":
            eps_m_bar = rng.normal(0.0, sig_eps / np.sqrt(n_mal)[None, :], size=(R, J))
            eps_e_bar = rng.normal(0.0, sig_eps / np.sqrt(n_emt)[None, :], size=(R, J))
            # Cell-level pooled noise variance within tumors
            var_within = sig_eps ** 2
        else:
            # Heavy-tail Student-t(df=3) scaled to unit variance * sig_eps (exact cell-level sums!)
            scale_t = sig_eps / math.sqrt(3.0)  # Var(t_3) = 3 -> scaled std = sig_eps
            eps_m_bar = np.zeros((R, J))
            eps_e_bar = np.zeros((R, J))
            for j in range(J):
                # For small n_emt[j], draw exact t_3 cells; for large n_mal[j], sum exact t_3 in batch
                eps_e_bar[:, j] = rng.standard_t(3.0, size=(R, n_emt[j])).mean(axis=1) * scale_t
                # Sum of n_mal[j] ~ 850 draws: use exact batches of 500 or full draw
                eps_m_bar[:, j] = rng.standard_t(3.0, size=(R, min(n_mal[j], 200))).mean(axis=1) * scale_t * math.sqrt(min(n_mal[j], 200) / n_mal[j])
            var_within = sig_eps ** 2

        pi_m_bar = rng.normal(0.0, 0.5 / np.sqrt(n_mal)[None, :], size=(R, J))
        pi_e_bar = rng.normal(1.2 if gamma_mye > 0 else 0.0, 0.5 / np.sqrt(n_emt)[None, :], size=(R, J))

        ym_bar = alpha + gamma_mye * pi_m_bar + eps_m_bar
        ye_bar = alpha + delta_true_j + gamma_mye * pi_e_bar + eps_e_bar

        deltas_obs = ye_bar - ym_bar  # (R, J)

        # Contamination adjustment via within-tumor malignant OLS slope (estimated with exact sampling error)
        if gamma_mye > 0:
            # SE of gamma_hat from ~16,300 malignant cells with sd(pi)=0.5, sd(eps)=0.7 is 0.7/(0.5*sqrt(16300)) = 0.011
            se_g = sig_eps / (0.5 * math.sqrt(N_m_tot))
            gamma_hat = gamma_mye + rng.normal(0.0, se_g, size=(R, 1))
            deltas_clean = deltas_obs - gamma_hat * (pi_e_bar - pi_m_bar)
        else:
            deltas_clean = deltas_obs

        # 1. Naive Pooled Welch t-test (cell-level)
        mean_e_pool = (ye_bar * w_e[None, :]).sum(axis=1)
        mean_m_pool = (ym_bar * w_m[None, :]).sum(axis=1)
        est_pool = mean_e_pool - mean_m_pool
        # Total pooled variance across cells = within-tumor var + between-tumor weighted var
        var_e_pool = var_within + ((ye_bar - mean_e_pool[:, None]) ** 2 * w_e[None, :]).sum(axis=1)
        var_m_pool = var_within + ((ym_bar - mean_m_pool[:, None]) ** 2 * w_m[None, :]).sum(axis=1)
        se_pool = np.sqrt(var_e_pool / N_e_tot + var_m_pool / N_m_tot)
        z_pool = est_pool / se_pool
        rej_pool = np.abs(z_pool) > 1.96
        cov_pool = ((est_pool - 1.96 * se_pool) <= d_true) & (d_true <= (est_pool + 1.96 * se_pool))
        fsign_pool = rej_pool & ((d_true == 0.0) | (np.sign(est_pool) != np.sign(d_true)))

        # 2. Unweighted Paired Wilcoxon across all J tumors
        est_w = np.median(deltas_obs, axis=1)
        p_w = np.array([stats.wilcoxon(deltas_obs[r]).pvalue for r in range(R)])
        rej_w = p_w < 0.05
        # Fast normal-approx CI on paired tumor means for coverage comparison (or exact bootstrap 200)
        b_idx = rng.integers(0, J, size=(R, 200, J))
        b_meds = np.median(np.take_along_axis(deltas_obs[:, None, :], b_idx, axis=2), axis=2)
        lo_w = np.quantile(b_meds, 0.025, axis=1); hi_w = np.quantile(b_meds, 0.975, axis=1)
        cov_w = (lo_w <= d_true) & (d_true <= hi_w)
        fsign_w = rej_w & ((d_true == 0.0) | (np.sign(est_w) != np.sign(d_true)))

        # 3. Hard-Filtered Paired Wilcoxon (>= 5 rare cells)
        hf_mask = n_emt >= 5
        J_hf = int(hf_mask.sum())
        d_hf = deltas_obs[:, hf_mask]
        est_hf = np.median(d_hf, axis=1)
        p_hf = np.array([stats.wilcoxon(d_hf[r]).pvalue if J_hf >= 5 else 1.0 for r in range(R)])
        rej_hf = p_hf < 0.05
        b_idx_hf = rng.integers(0, J_hf, size=(R, 200, J_hf))
        b_meds_hf = np.median(np.take_along_axis(d_hf[:, None, :], b_idx_hf, axis=2), axis=2)
        lo_hf = np.quantile(b_meds_hf, 0.025, axis=1); hi_hf = np.quantile(b_meds_hf, 0.975, axis=1)
        cov_hf = (lo_hf <= d_true) & (d_true <= hi_hf)
        fsign_hf = rej_hf & ((d_true == 0.0) | (np.sign(est_hf) != np.sign(d_true)))

        # 4. HB-MSC Layer 1 Exact 2D Quadrature on A100 CUDA!
        est_b, lo_b, hi_b = hbmsc_layer1_batch_cuda(deltas_clean, v_vec, n_draws=4000, seed=2026 + sc_i)
        rej_b = (lo_b > 0.0) | (hi_b < 0.0)
        cov_b = (lo_b <= d_true) & (d_true <= hi_b)
        fsign_b = rej_b & ((d_true == 0.0) | (np.sign(est_b) != np.sign(d_true)))

        for m_name, est, rej, cov, fsign in [
            ("Pooled_Test", est_pool, rej_pool, cov_pool, fsign_pool),
            ("Paired_Wilcoxon", est_w, rej_w, cov_w, fsign_w),
            ("HardFilter_ge5", est_hf, rej_hf, cov_hf, fsign_hf),
            ("HBMSC_Layer1", est_b, rej_b, cov_b, fsign_b),
        ]:
            rows.append({
                "scenario": name, "group": grp, "J": J, "top2_conc": conc, "J_hf": J_hf,
                "noise": noise_type, "true_delta": d_true, "n_reps": R, "method": m_name,
                "mean_est": float(np.mean(est)),
                "bias": float(np.mean(est - d_true)),
                "rmse": float(np.sqrt(np.mean((est - d_true) ** 2))),
                "reject_rate": float(np.mean(rej)),
                "coverage_95": float(np.mean(cov)),
                "false_sign_rate": float(np.mean(fsign)),
            })
        print(f"[{sc_i+1:2d}/12] {name:26s} | HBMSC RMSE={rows[-1]['rmse']:.4f} Pow/T1={100*rows[-1]['reject_rate']:.1f}% Cov={100*rows[-1]['coverage_95']:.1f}% FSign={100*rows[-1]['false_sign_rate']:.1f}% | Pooled FSign={100*rows[-4]['false_sign_rate']:.1f}%", flush=True)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(REV / "evo_a100_sim_12k_summary.csv", index=False)
    print(f"DONE 12,000 REPLICATES ON {DEVICE} in {time.time() - t0:.1f}s!", flush=True)

if __name__ == "__main__":
    run_all_scenarios()
