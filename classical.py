"""Fit nested models and evaluate the locked folds. No patient rows are exported to results."""
import os
import numpy as np, pandas as pd
from pathlib import Path
from scipy import optimize
from lifelines.utils import concordance_index
from sklearn.tree import DecisionTreeRegressor
from hbmsc import deconfsurv as ds
from deep import ipcw_auc_24m
out=Path(__file__).resolve().parent/"results"
rev=Path(os.environ.get("HB_WORK","work"))
def cox_gradient_wrt_eta(eta,T,E):
 w=np.exp(eta-eta.max())
 R=T[None,:]>=T[:,None]
 return (w*(R.T@(E/(R@w)))-E)/E.sum()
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
            l, g = ds._cox_nll_and_grad(b, Xc, Tc, Ec)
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
            neg_grad[idx] = -cox_gradient_wrt_eta(eta[idx], T_tr[idx], E_tr[idx]) * len(idx)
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

x=pd.read_csv(rev/'ml_5cohort_harmonized_features.csv')
assert not x.duplicated(['cohort','patientId']).any()
assert len(x)==595 and x.event.sum()==374
T,E,G=(x[k].values for k in ('time_months','event','cohort'))
P=x[['mod_'+k+'_r' for k in ('PDAC8','Basal','Classical','Squamous','FOSL1_chip','IFN','ISR','Prolif')]+['PurIST_logit']].values
C=x[['mod_'+k+'_r' for k in ('Myeloid','Tcell','Stroma')]].values
A=x[['G_'+k for k in 'SPP1 B2M CD74 IFI44L CXCL6 SLCO2A1 CXCL11 CXCL10'.split()]].values
spec=[('full',P,True,True),('noInv',P,True,False),('noOrth',P,False,True),('ridge9',P,False,False),('ridge12',np.c_[P,C],False,False),('eight_orth',A,True,True),('eight_noOrth',A,False,True)]

scores={k:x[v].values for k,v in [('Raw_PDAC8','PDAC8_z'),('Moffitt_Basal','Moffitt_Basal_z'),('PurIST7','PurIST_logit')]}
params=[]
genes=x.filter(regex='^G_').values
assert genes.shape==(595,129)
for name,Z,a,b in spec:
 pred=np.zeros(len(x))
 for g in pd.unique(G):
  tr=G!=g
  m=ds.DeconfSurv(a,b).fit(Z[tr],C[tr],T[tr],E[tr],G[tr])
  params.append([name,g,str(m.best_hp_)])
  pred[~tr]=m.predict(Z[~tr],C[~tr])
 scores[name]=pred
 print(name,flush=True)
for model in ['SmoothL1','ElasticNet','Boost']:
 vals=[.005,.025,.08,.25] if model!='Boost' else [(n,dep) for dep in [1,2] for n in [30,80]]
 def fit(tr,te,h):
  if model=='Boost':
   tree=fit_gboost_cox(genes[tr],T[tr],E[tr],G[tr],n_estimators=h[0],max_depth=h[1])
   return predict_gboost_cox(tree,genes[te])
  b,u,sd=fit_enet_cox(genes[tr],T[tr],E[tr],G[tr],l1_ratio=1. if model=='SmoothL1' else .35,alpha=h)
  return ((genes[te]-u)/sd)@b
 pred=np.zeros(len(x))
 for g in pd.unique(G):
  tr=G!=g
  def cv(h):
   return np.mean([concordance_index(T[G==k],-fit(tr&(G!=k),G==k,h),E[G==k]) for k in pd.unique(G[tr])])
  best=max(vals,key=cv)
  params.append([model,g,str(best)])
  pred[~tr]=fit(tr,~tr,best)
 scores[model]=pred
 print(model,flush=True)
pd.DataFrame(params,columns=['model','heldout','selected']).to_csv(out/'tuning.csv',index=False)
pd.DataFrame(scores).assign(cohort=G,patientId=x.patientId).to_csv(rev/'classic.csv',index=False)
