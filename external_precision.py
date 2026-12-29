"""Sensitivity to the three adjacent controls, conditional on observed units and a fixed classifier."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
base=Path(__file__).resolve().parent
a=pd.read_csv(base/'summary_results/external.csv',index_col=0)
assert len(a)==20 and a.n.sum()==6792
a=a.groupby(a.index.str.replace('11[AB]','11',regex=True)).mean()
mask=a.index.str.startswith('PDAC')
assert mask.sum()==16 and (~mask).sum()==3
rng=np.random.default_rng(2653)
x=rng.integers(16,size=(10000,16,1))
y=rng.integers(3,size=(10000,1,3))
result=[]
for k in ['Malignant','EMT-like']:
 u,v=a.loc[mask,k].values,a.loc[~mask,k].values
 d=u[:,None]-v
 w=(d>0)+.5*(d==0)
 boot=w[x,y].mean((1,2))
 loo=[np.delete(w,j,axis=1).mean() for j in range(3)]
 result.append([k,w.mean(),*np.quantile(boot,[.025,.975]),min(loo),max(loo),mannwhitneyu(u,v,method='exact',alternative='two-sided').pvalue])
z=pd.DataFrame(result,columns='score auc low high omit_control_min omit_control_max exact_p'.split())
z.to_csv(base/'results/external_precision.csv',index=False)
print(z.to_string())
