#!/usr/bin/env python3
"""
EVO A100 Fairly-Tuned Deep Survival Benchmark (Strict 5-Cohort LOCO, n = 595, 374 deaths)
Nested Inner-LOCO Hyperparameter Grid Search + 5-Seed Ensembling on A100 GPU for:
  1. DeepSurv-Tuned (MLP-Cox on 129 curated single-sample genes)
  2. ResNet-Surv    (Tabular Residual Network on 129 genes)
  3. Attention-Surv (Multi-Head Self-Attention Transformer across 9 biological pathway tokens + 3 TME tokens)
All strictly evaluated against identical 5-cohort LOCO splits (zero test-cohort leakage).
"""
import argparse
import math
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

torch.set_num_threads(2)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
REV = Path("/data3/FynnGuo/projects/pancreatic_biomarker_project_2026-02-24/Revision_2026-12-26")
COHORTS = ["TCGA", "QCMG", "GSE71729", "GSE57495", "CPTAC"]

def concordance_index_np(T, score, E):
    """Exact Harrell's C-index (higher score = higher risk = shorter survival)."""
    T = np.asarray(T, float); score = np.asarray(score, float); E = np.asarray(E, int)
    num, den = 0.0, 0.0
    for i in range(len(T)):
        if E[i] != 1:
            continue
        mask = T > T[i]
        if not np.any(mask):
            continue
        diff = score[i] - score[mask]
        num += np.sum(diff > 0) + 0.5 * np.sum(diff == 0)
        den += np.sum(mask)
    return float(num / den) if den > 0 else 0.5

def ipcw_auc_24m(T, E, score, t_eval=24.0):
    T = np.asarray(T, float); E = np.asarray(E, int); score = np.asarray(score, float)
    uniq = np.sort(np.unique(T))
    G_vals = {}; surv = 1.0
    for u in uniq:
        at_risk = np.sum(T >= u); cens = np.sum((T == u) & (E == 0))
        if at_risk > 0: surv *= (1.0 - cens / at_risk)
        G_vals[u] = max(surv, 1e-4)
    def G(t):
        le = uniq[uniq <= t]
        return G_vals[le[-1]] if len(le) > 0 else 1.0
    cases = np.where((T <= t_eval) & (E == 1))[0]
    ctrls = np.where(T > t_eval)[0]
    if len(cases) < 2 or len(ctrls) < 2: return np.nan
    wc = np.array([1.0 / G(T[i]) for i in cases]); w0 = np.full(len(ctrls), 1.0 / G(t_eval))
    num, den = 0.0, 0.0
    for ii, i in enumerate(cases):
        cmp = (score[i] > score[ctrls]).astype(float) + 0.5 * (score[i] == score[ctrls]).astype(float)
        num += wc[ii] * np.sum(w0 * cmp); den += wc[ii] * np.sum(w0)
    return float(num / den) if den > 0 else np.nan

def torch_cox_loss_tril(eta_s, E_s, M_tril):
    """Exact Breslow Cox NLL via single A100 lower-triangular matmul (zero serial scan!)."""
    eta_s = torch.clamp(eta_s, -25.0, 25.0)
    m = eta_s.max().detach()
    exp_e = torch.exp(eta_s - m)
    cum_exp = torch.mv(M_tril, exp_e) + 1e-12
    log_cum = torch.log(cum_exp) + m
    ev = E_s > 0.5
    if ev.sum() == 0:
        return eta_s.sum() * 0.0
    return -torch.mean(eta_s[ev] - log_cum[ev])

# ── Architecture 1: DeepSurv MLP ──
class DeepSurvMLP(nn.Module):
    def __init__(self, d_in, hidden=64, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.LayerNorm(hidden // 2), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)

# ── Architecture 2: Tabular ResNet-Surv ──
class ResBlock(nn.Module):
    def __init__(self, dim, dropout=0.3):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, dim),
            nn.LayerNorm(dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, dim),
        )
    def forward(self, x):
        return x + self.block(x)

class ResNetSurv(nn.Module):
    def __init__(self, d_in, hidden=64, dropout=0.3):
        super().__init__()
        self.inp = nn.Linear(d_in, hidden)
        self.b1 = ResBlock(hidden, dropout)
        self.b2 = ResBlock(hidden, dropout)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, 1))
    def forward(self, x):
        h = self.inp(x)
        h = self.b2(self.b1(h))
        return self.head(h).squeeze(-1)

# ── Architecture 3: Multi-Head Self-Attention Pathway Transformer (Attention-Surv) ──
class AttentionSurv(nn.Module):
    def __init__(self, n_tokens, d_model=32, n_heads=4, dropout=0.25):
        super().__init__()
        self.token_embed = nn.Parameter(torch.randn(1, n_tokens, d_model) * 0.05)
        self.val_proj = nn.Linear(1, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, x):
        # x: (B, n_tokens) -> (B, n_tokens, d_model)
        h = self.val_proj(x.unsqueeze(-1)) + self.token_embed
        h = self.encoder(h)
        h = h.mean(dim=1)  # global token pooling
        return self.head(h).squeeze(-1)

def fit_and_predict_dl(arch_cls, X_tr, T_tr, E_tr, coh_tr, X_te, hp, seeds=(11, 22, 33, 44, 55)):
    mu = X_tr.mean(axis=0); sd = np.where(X_tr.std(axis=0, ddof=1) < 1e-8, 1.0, X_tr.std(axis=0, ddof=1))
    # Pre-sort indices by descending T within each cohort ONCE + build block lower-triangular risk matrices on A100!
    uniq_c = np.unique(coh_tr)
    slices = []
    pos = 0
    X_ordered, E_ordered = [], []
    for c in uniq_c:
        ix = np.where(coh_tr == c)[0]
        ord_c = ix[np.argsort(-T_tr[ix])]
        X_ordered.append((X_tr[ord_c] - mu) / sd)
        E_ordered.append(E_tr[ord_c])
        n_c = len(ord_c)
        M_c = torch.tril(torch.ones((n_c, n_c), dtype=torch.float32, device=DEVICE))
        slices.append((pos, pos + n_c, M_c))
        pos += n_c
    Xs_tr = torch.tensor(np.vstack(X_ordered), dtype=torch.float32, device=DEVICE)
    Et = torch.tensor(np.concatenate(E_ordered), dtype=torch.float32, device=DEVICE)
    Xs_te = torch.tensor((X_te - mu) / sd, dtype=torch.float32, device=DEVICE)

    preds = np.zeros(len(X_te), dtype=np.float64)
    for sd_i in seeds:
        torch.manual_seed(sd_i); np.random.seed(sd_i)
        if arch_cls is AttentionSurv:
            model = arch_cls(Xs_tr.shape[1], d_model=hp["hidden"], n_heads=4, dropout=hp["dropout"]).to(DEVICE)
        else:
            model = arch_cls(Xs_tr.shape[1], hidden=hp["hidden"], dropout=hp["dropout"]).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
        model.train()
        for ep in range(hp["epochs"]):
            opt.zero_grad(set_to_none=True)
            out = model(Xs_tr)
            loss = sum(torch_cox_loss_tril(out[a:b], Et[a:b], M_c) for a, b, M_c in slices) / len(slices)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            p = model(Xs_te).cpu().numpy()
            p = (p - np.mean(p)) / max(np.std(p, ddof=1), 1e-8)
            preds += p / len(seeds)
    return preds

def run_nested_loco_dl(name, arch_cls, X_all, T_all, E_all, coh_all, grid):
    oof = np.zeros(len(X_all))
    chosen = []
    for hold in COHORTS:
        tr = coh_all != hold; te = coh_all == hold
        uniq_in = [c for c in COHORTS if c != hold]
        best_c = -1.0; best_hp = grid[0]
        # Strict inner-LOCO grid search on A100 GPU (2 seeds inside tuning, 5 seeds final fit!)
        for hp in grid:
            cs = []
            hp_in = dict(hp, epochs=80)
            for h_in in uniq_in:
                m_in = tr & (coh_all != h_in)
                m_va = tr & (coh_all == h_in)
                sc = fit_and_predict_dl(arch_cls, X_all[m_in], T_all[m_in], E_all[m_in], coh_all[m_in], X_all[m_va], hp_in, seeds=(101,))
                cs.append(concordance_index_np(T_all[m_va], sc, E_all[m_va]))
            mc = float(np.mean(cs))
            if mc > best_c:
                best_c = mc; best_hp = hp
        chosen.append({"model": name, "held_out": hold, "inner_C": best_c, **best_hp})
        # Final 5-seed ensemble on all 4 training cohorts -> blind predict held-out 5th cohort
        oof[te] = fit_and_predict_dl(arch_cls, X_all[tr], T_all[tr], E_all[tr], coh_all[tr], X_all[te], best_hp, seeds=(11, 22, 33, 44, 55))
    return oof, chosen

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", default="all", choices=["all", "DeepSurv_Tuned", "ResNet_Surv", "Attention_Surv"])
    args = parser.parse_args()
    t0 = time.time()
    print(f"[{args.arch}] Running A100 Nested-Tuned Deep Survival Benchmark on {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    df = pd.read_csv(REV / "ml_5cohort_harmonized_features.csv")
    gene_cols = [c for c in df.columns if c.startswith("G_")]
    token_cols = [
        "mod_PDAC8_r", "mod_Basal_r", "mod_Classical_r", "mod_Squamous_r",
        "mod_FOSL1_chip_r", "mod_IFN_r", "mod_ISR_r", "mod_Prolif_r", "PurIST_logit",
        "mod_Myeloid_r", "mod_Tcell_r", "mod_Stroma_r",
    ]
    X_genes = df[gene_cols].values.astype(np.float32)
    X_tokens = df[token_cols].values.astype(np.float32)
    T_all = df["time_months"].values.astype(np.float64)
    E_all = df["event"].values.astype(int)
    coh_all = df["cohort"].values

    grid_mlp = [
        {"hidden": h, "dropout": dp, "wd": wd, "lr": lr, "epochs": 120}
        for h in [64] for dp in [0.25, 0.45] for wd in [1e-3, 2e-2, 1e-1] for lr in [1e-3, 3e-3]
    ]
    grid_attn = [
        {"hidden": h, "dropout": dp, "wd": wd, "lr": lr, "epochs": 120}
        for h in [32] for dp in [0.20, 0.40] for wd in [1e-3, 2e-2, 1e-1] for lr in [1e-3, 3e-3]
    ]

    all_jobs = [
        ("DeepSurv_Tuned", DeepSurvMLP, X_genes, grid_mlp),
        ("ResNet_Surv",    ResNetSurv,  X_genes, grid_mlp),
        ("Attention_Surv", AttentionSurv, X_tokens, grid_attn),
    ]
    if args.arch != "all":
        all_jobs = [j for j in all_jobs if j[0] == args.arch]

    oofs = {}
    all_chosen = []
    for name, cls, X_use, grd in all_jobs:
        ts = time.time()
        oof, ch = run_nested_loco_dl(name, cls, X_use, T_all, E_all, coh_all, grd)
        oofs[name] = oof; all_chosen.extend(ch)
        cs = [concordance_index_np(T_all[coh_all == c], oof[coh_all == c], E_all[coh_all == c]) for c in COHORTS]
        aucs = [ipcw_auc_24m(T_all[coh_all == c], E_all[coh_all == c], oof[coh_all == c]) for c in COHORTS]
        print(f"  {name:16s} | mean C={np.mean(cs):.3f} (min={np.min(cs):.3f}) | mean AUC24={np.mean(aucs):.3f} | per-cohort={[round(x,3) for x in cs]} | {time.time()-ts:.1f}s", flush=True)

    suf = "" if args.arch == "all" else f"_{args.arch}"
    oof_df = df[["cohort", "patientId", "time_months", "event"]].copy()
    for k, v in oofs.items():
        oof_df[k] = v
    oof_df.to_csv(REV / f"evo_a100_dl_oof{suf}.csv", index=False)
    pd.DataFrame(all_chosen).to_csv(REV / f"evo_a100_dl_chosen_hps{suf}.csv", index=False)
    print(f"[{args.arch}] DONE in {time.time() - t0:.1f}s!", flush=True)

if __name__ == "__main__":
    main()
