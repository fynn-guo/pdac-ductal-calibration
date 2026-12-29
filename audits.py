"""Recompute specimen contrasts, cohort predictions, stage and regulatory sensitivities."""
import numpy as np,pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
from hbmsc import fit_layer1_partial_pooling as fit,fit_layer2_survival_meta as meta,run_layer2_loco_ppc as ppc
root=Path(__file__).resolve().parent
s=root/'summary_results'
out=root/'results'
rows=[]
for gate in ['all','strict']:
 f=pd.read_csv(s/(gate+'_sample.csv'))
 a,b=[f[f.cell_type==k].set_index('sample') for k in ('EMT-like','Malignant')]
 pair=sorted(i for i in a.index.intersection(b.index) if i.startswith('T'))
 for g in ['Moffitt.Basal.25','ICGC.Squamous.Up','ISR','IFN','Moffitt.Classical.25']:
  for drop in ([[]]+[[i] for i in pair]+[['T12','T19']] if g=='Moffitt.Basal.25' else [[]]):
   ix=[i for i in pair if i not in drop]
   A,B=a.loc[ix],b.loc[ix]
   d=A[g]-B[g]
   z=fit(d,A.n,B.n)
   def calc(t):return np.average(t[g],weights=t.n)
   rows.append([gate,g,'+'.join(drop) or 'none',len(ix),calc(a)-calc(b),calc(A)-calc(B),d.mean(),d.median(),np.average(d,weights=1/(1/A.n+1/B.n))]+[z[k] for k in ['mu_median','mu_ci_low','mu_ci_high','P_mu_lt_0','log10_BF_hier_vs_pool']])
pd.DataFrame(rows,columns='gate program dropped n all_cells paired_cells paired_mean paired_median fixed_MLE mu low high p_negative log10BF'.split()).to_csv(out/'specimens.csv',index=False)
f=pd.read_csv(s/'bayes_layer2_cohort_inputs.csv')
res=[];pr=[]
for mk in ['PDAC8','Moffitt','Moffitt_minus_PDAC8']:
 b=f['beta_'+mk];se=f['se_'+mk]
 for prior in ['hn_0.5','hn_0.25','hc_0.25']:
  z=meta(b,se,prior_tau=prior)
  z.pop('theta_new_draws')
  res.append(dict(marker=mk,prior=prior,**z))
 pr.append(ppc(f.cohort,b,se).assign(marker=mk))
pd.DataFrame(res).to_csv(out/'meta.csv',index=False)
pd.concat(pr).to_csv(out/'predictive.csv',index=False)
rng=np.random.default_rng(20261229)
r=[]
for lab,den in [('all',[176,96,63,137]),('known',[174,96,63,124])]:
 for omit in ['none','CPTAC','TCGA','QCMG','GSE57495']:
  d=f.loc[f.cohort!='GSE71729'].copy()
  d['pct']=100*np.array([8,7,0,42])/den
  d=d[d.cohort!=omit]
  X=np.c_[np.ones(len(d)),(d.pct-10)/10]
  for k in ['PDAC8','Moffitt']:
   y=d['beta_'+k].values;err=d['se_'+k].values
   t=np.linspace(0,2,2001)
   v=err**2+t[:,None]**2
   V=np.eye(len(d))*v[:,:,None]+X@np.diag([1,.25])@X.T
   l=-.5*(np.linalg.slogdet(V)[1]+(np.linalg.solve(V,np.tile(y,(len(t),1)))*y).sum(1)+(t/.5)**2)
   w=np.exp(l-l.max());w[[0,-1]]/=2
   cov=np.linalg.inv(X.T@(X[None,:,:]/v[:,:,None])+np.diag([1,4]))
   m=(cov@X.T@(y/v)[:,:,None])[:,1,0]
   i=rng.choice(len(w),100000,p=w/w.sum())
   slope=rng.normal(m[i],np.sqrt(cov[i,1,1]))
   r.append([lab,omit,k,*np.quantile(slope,[.5,.025,.975]),(slope<0).mean()])
pd.DataFrame(r,columns='denominator omitted marker slope low high p_negative'.split()).to_csv(out/'stage.csv',index=False)
d=pd.read_csv(s/'evo_gse155698_regulon_replication.csv').sort_values('GSE155698_unit_p')
p=d.GSE155698_unit_p.to_numpy()
d['unit_BH_227']=np.minimum.accumulate((len(d)*p/np.arange(1,len(d)+1))[::-1])[::-1]
d.to_csv(out/'regulons.csv',index=False)
for q in (d,d[d.CRA_q<.01]):
 print(len(q),spearmanr(q.CRA_mal_vs_norm_delta,q.GSE155698_unit_median_delta),q.same_direction.sum())
