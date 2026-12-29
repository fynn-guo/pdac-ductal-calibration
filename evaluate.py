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
x=pd.read_csv(rev/'ml_5cohort_harmonized_features.csv')
assert not x.duplicated(['cohort','patientId']).any()
assert len(x)==595 and x.event.sum()==374
T,E,G=(x[k].values for k in ('time_months','event','cohort'))
P=x[['mod_'+k+'_r' for k in ('PDAC8','Basal','Classical','Squamous','FOSL1_chip','IFN','ISR','Prolif')]+['PurIST_logit']].values
C=x[['mod_'+k+'_r' for k in ('Myeloid','Tcell','Stroma')]].values
A=x[['G_'+k for k in 'SPP1 B2M CD74 IFI44L CXCL6 SLCO2A1 CXCL11 CXCL10'.split()]].values

scores={}
for fn in ['classic.csv','evo_a100_dl_oof.csv']:
 d=pd.read_csv(rev/fn)
 keys=['cohort','patientId']
 d=d.set_index(keys).loc[x.set_index(keys).index]
 for m in d.columns:
  if m not in ['time_months','event']: scores[m]=d[m].values
au=[]
for m,v in scores.items():
 for g in pd.unique(G):
  idx=G==g
  au.append((m,g,ipcw_auc_24m(T[idx],E[idx],v[idx])))
pd.DataFrame(au,columns=['model','cohort','AUC24']).to_csv(out/'auc.csv',index=False)
rows=[]
for name,pred in scores.items():
 r={'model':name}
 for g in pd.unique(G):
  i=G==g
  r[g]=concordance_index(T[i],-pred[i],E[i])
 r['mean']=np.mean(list(r.values())[1:])
 rows.append(r)
f=pd.DataFrame(rows).set_index('model')
print(f.round(5).to_string(),flush=True)
f.to_csv(out/'loco_recheck.csv')
# Paired percentile intervals with fixed out-of-fold scores. Include tied event/censor comparisons.
rng=np.random.default_rng(20261229)
B=2000
boot=np.zeros((B,len(scores)))
for g in pd.unique(G):
 idx=np.where(G==g)[0];t=T[idx];e=E[idx]
 i,j=np.where((e[:,None]==1)&((t[:,None]<t[None,:])|((t[:,None]==t[None,:])&(e[None,:]==0))))
 d=np.stack([z[idx[i]]-z[idx[j]] for z in scores.values()],1)
 h=(np.sign(d)+1)/2
 assert np.allclose(h.mean(0),f[g])
 for k in range(0,B,100):
  w=rng.multinomial(len(t),np.ones(len(t))/len(t),size=100)
  w=(w[:,i]*w[:,j]).astype(float)
  boot[k:k+100]+=(w@h)/w.sum(1)[:,None]/5
boot=pd.DataFrame(boot,columns=scores.keys())
res=[]
for a,b in [('full',k) for k in scores if k!='full']+[('eight_orth','eight_noOrth')]:
 lo,hi=np.quantile(boot[a]-boot[b],[.025,.975])
 res.append([a,b,f.loc[a,'mean']-f.loc[b,'mean'],lo,hi])
res=pd.DataFrame(res,columns=['A','B','delta_A_minus_B','lo','hi'])
print(res.round(5).to_string(index=False))
res.to_csv(out/'paired_fixed_oof.csv',index=False)
