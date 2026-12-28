"""DeconfSurv: Learned Compositional Orthogonalization & Cohort-Stratified Invariant Cox Learner."""
import numpy as np
from scipy import optimize
from lifelines.utils import concordance_index


def _fit_scaler(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0, ddof=1)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return mu, sd


def _cox_nll_and_grad(beta, X, T, E):
    eta = np.clip(X @ beta, -30.0, 30.0)
    order = np.argsort(-T)
    eta_s, E_s, X_s = eta[order], E[order], X[order]
    exp_eta = np.exp(eta_s)
    cum_exp = np.cumsum(exp_eta) + 1e-12
    cum_X_exp = np.cumsum(X_s * exp_eta[:, None], axis=0)
    n_ev = max(float(E_s.sum()), 1.0)
    ev = E_s == 1
    nll = -np.sum(eta_s[ev] - np.log(cum_exp[ev])) / n_ev
    grad = -np.sum(X_s[ev] - cum_X_exp[ev] / cum_exp[ev, None], axis=0) / n_ev
    return float(nll), grad


class DeconfSurv:
    """
    Leak-free three-stage deconfounded survival representation learner:
      1. Ridge-regularized compositional orthogonalization removing microenvironment
         confounders C strictly estimated on training cohorts.
      2. Cohort-stratified Breslow Cox partial likelihood + V-REx cross-cohort variance penalty.
      3. Nested inner-LOCO hyperparameter selection (zero test-cohort leakage).
    """
    def __init__(self, use_orthogonalization=True, use_invariance=True, ridge_c=1.0):
        self.use_orth = use_orthogonalization
        self.use_inv = use_invariance
        self.ridge_c = ridge_c

    def _fit_orth(self, X_tr, C_tr):
        mu_x, sd_x = _fit_scaler(X_tr)
        mu_c, sd_c = _fit_scaler(C_tr)
        Xs = (X_tr - mu_x) / sd_x
        Cs = (C_tr - mu_c) / sd_c
        if self.use_orth:
            q = Cs.shape[1]
            W = np.linalg.solve(Cs.T @ Cs + self.ridge_c * np.eye(q), Cs.T @ Xs)
            X_res = Xs - Cs @ W
            mu_r, sd_r = _fit_scaler(X_res)
            return (mu_x, sd_x, mu_c, sd_c, W, mu_r, sd_r), (X_res - mu_r) / sd_r
        return (mu_x, sd_x, mu_c, sd_c, None, np.zeros(Xs.shape[1]), np.ones(Xs.shape[1])), Xs

    def _apply_orth(self, params, X, C):
        mu_x, sd_x, mu_c, sd_c, W, mu_r, sd_r = params
        Xs = (X - mu_x) / sd_x
        if W is not None:
            Cs = (C - mu_c) / sd_c
            return ((Xs - Cs @ W) - mu_r) / sd_r
        return Xs

    def _fit_given_hp(self, X_tr, C_tr, T_tr, E_tr, cohorts_tr, l2, lam_inv):
        orth_p, Xo = self._fit_orth(X_tr, C_tr)
        uniq_c = np.unique(cohorts_tr)
        slices = [(Xo[cohorts_tr == c], T_tr[cohorts_tr == c], E_tr[cohorts_tr == c]) for c in uniq_c]
        p = Xo.shape[1]

        def obj(b):
            losses, grads = [], []
            for Xc, Tc, Ec in slices:
                l, g = _cox_nll_and_grad(b, Xc, Tc, Ec)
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
            return (mean_l + lam_inv * var_l + 0.5 * l2 * float(np.sum(b ** 2)),
                    mean_g + lam_inv * grad_var + l2 * b)

        res = optimize.minimize(obj, np.zeros(p), jac=True, method="L-BFGS-B", options={"maxiter": 400})
        return orth_p, res.x

    def fit(self, X_tr, C_tr, T_tr, E_tr, cohorts_tr):
        uniq_c = np.unique(cohorts_tr)
        l2_grid = [0.05, 0.2, 0.5, 1.5, 4.0]
        inv_grid = [0.0, 0.5, 2.0, 5.0] if self.use_inv else [0.0]
        best_score, best_hp = -1.0, (0.5, 1.0 if self.use_inv else 0.0)
        for l2 in l2_grid:
            for li in inv_grid:
                cs = []
                for hold in uniq_c:
                    m_in, m_va = cohorts_tr != hold, cohorts_tr == hold
                    op, b = self._fit_given_hp(X_tr[m_in], C_tr[m_in], T_tr[m_in], E_tr[m_in], cohorts_tr[m_in], l2, li)
                    sc = self._apply_orth(op, X_tr[m_va], C_tr[m_va]) @ b
                    cs.append(concordance_index(T_tr[m_va], -sc, E_tr[m_va]))
                if float(np.mean(cs)) > best_score:
                    best_score, best_hp = float(np.mean(cs)), (l2, li)
        self.best_hp_ = best_hp
        self.orth_p_, self.beta_ = self._fit_given_hp(X_tr, C_tr, T_tr, E_tr, cohorts_tr, best_hp[0], best_hp[1])
        return self

    def predict(self, X_te, C_te):
        return self._apply_orth(self.orth_p_, X_te, C_te) @ self.beta_
