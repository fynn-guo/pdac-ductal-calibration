"""Matched-input simulations for the paired population contrast."""
import math
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import torch
from hbmsc.uncertainty import calibrated_mu

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(2)
ROOT=Path(__file__).resolve().parent
REV=ROOT/'summary_results'
def hbmsc_layer1_batch_cuda(deltas_np, v_vec_np, prior_tau_sd=0.5, mu_prior_sd=1.0, sig_prior_sd=1.0, n_draws=4000, seed=2026):
    """
    Numerical 2D quadrature (tau x sigma_w) with exact analytical marginalization of mu,
    vectorized across a batch of R replicates in float64 on the chosen device.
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

        # Sample G indices per replicate on device + conditional Normal draw of mu!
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

    # 12 Scenarios x 1,000 replicates = 12,000 hierarchical Bayesian replicates!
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
                eps_m_bar[:, j] = rng.standard_t(3.0, size=(R, n_mal[j])).mean(axis=1) * scale_t * math.sqrt(n_mal[j] / n_mal[j])
            var_within = sig_eps ** 2

        # Independent calibration reference, paired group means and common adjustment.
        pm = rng.normal(0,.5/np.sqrt(n_mal),(R,J))
        pe = rng.normal(1.2 if gamma_mye else 0,.5/np.sqrt(n_emt),(R,J))
        ym=alpha+gamma_mye*pm+eps_m_bar
        ye=alpha+delta_true_j+gamma_mye*pe+eps_e_bar
        def record(method,est,lo,hi,reject=None):
            rej=((lo>0)|(hi<0)) if reject is None else reject
            wrong=rej & (np.sign(est)!=np.sign(d_true))
            sq=(est-d_true)**2
            rows.append(dict(scenario=name,J=J,share=n_emt[is_top2].sum()/n_emt.sum(),truth=d_true,
                arm=arm,method=method,n=R,mean=est.mean(),bias=est.mean()-d_true,rmse=np.sqrt(sq.mean()),
                coverage=((lo<=d_true)&(hi>=d_true)).mean(),rejection=rej.mean(),
                wrong_sign=wrong.mean() if d_true else np.nan,
                mcse_rejection=np.sqrt(rej.mean()*(1-rej.mean())/R)))
        for arm in (['raw','adjusted'] if gamma_mye else ['raw']):
            slope=0
            if arm=='adjusted':
                ref=rng.normal(0,.5,(R,500))
                obs=gamma_mye*ref+rng.normal(0,sig_eps,ref.shape)
                ref-=ref.mean(1,keepdims=True)
                slope=(ref*obs).sum(1,keepdims=True)/(ref**2).sum(1,keepdims=True)
            e=ye-slope*pe
            m=ym-slope*pm
            d=e-m
            a=e@w_e; b=m@w_m
            se=np.sqrt((var_within+((e-a[:,None])**2)@w_e)/N_e_tot+(var_within+((m-b[:,None])**2)@w_m)/N_m_tot)
            record('Cell pooling',a-b,a-b-1.96*se,a-b+1.96*se)
            avg=d.mean(1);half=stats.t.ppf(.975,J-1)*d.std(1,ddof=1)/np.sqrt(J)
            record('Paired mean',avg,avg-half,avg+half)
            for label,D in [('Signed rank',d),('Filter >=5',d[:,n_emt>=5])]:
                n=D.shape[1]
                boot=rng.integers(n,size=(R,400,n))
                med=np.median(np.take_along_axis(D[:,None,:],boot,axis=2),axis=2)
                lo,hi=np.quantile(med,[.025,.975],axis=1)
                record(label,np.median(D,axis=1),lo,hi,stats.wilcoxon(D,axis=1).pvalue<.05)
            # Known simulation variance for the two meta-analysis references.
            w=1/(var_within*v_vec)
            fe=d@w/w.sum()
            record('Fixed IV',fe,fe-1.96/np.sqrt(w.sum()),fe+1.96/np.sqrt(w.sum()))
            tau2=np.maximum(0,(((d-fe[:,None])**2)@w-(J-1))/(w.sum()-w@w/w.sum()))
            ww=1/(tau2[:,None]+var_within*v_vec)
            re=(ww*d).sum(1)/ww.sum(1)
            half=stats.t.ppf(.975,J-1)*np.sqrt(np.maximum(1,(((d-re[:,None])**2)*ww).sum(1)/(J-1))/ww.sum(1))
            record('Random effects',re,re-half,re+half)
            # Profile REML of heteroscedastic Gaussian mixed model on paired contrasts.
            ratio=np.r_[0,np.geomspace(1e-7,1e6,601)]
            v=ratio[:,None]+v_vec
            W=1/v
            den=W.sum(1)
            fitted=d@W.T/den
            q=(d**2)@W.T-fitted**2*den
            nll=np.log(v).sum(1)+np.log(den)+(J-1)*np.log(np.maximum(q,1e-25)/(J-1))
            ix=np.argmin(nll,1)
            ml=fitted[np.arange(R),ix]
            half=stats.t.ppf(.975,J-1)*np.sqrt(q[np.arange(R),ix]/(J-1)/den[ix])
            record('Mixed REML',ml,ml-half,ml+half)
            record('HB-MSC',*hbmsc_layer1_batch_cuda(d,v_vec,n_draws=4000,seed=2026+sc_i))
            if arm=='adjusted':
                slope_sd=sig_eps/np.sqrt((ref**2).sum(1))
                record('HB-MSC propagated',*calibrated_mu(d,v_vec,pe-pm,slope_sd))
            print(name,arm,rows[-1],flush=True)
            pd.DataFrame(rows).to_csv(ROOT/'results'/'simulation.csv',index=False)
if __name__=='__main__':
    run_all_scenarios()
