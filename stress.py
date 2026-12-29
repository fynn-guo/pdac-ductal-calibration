"""Exploratory calibration-size sensitivity with new noise and common random numbers."""
import numpy as np,pandas as pd
from simulation import ROOT,REV
from hbmsc.uncertainty import calibrated_mu
from scipy.stats import t
rng=np.random.default_rng(241108)
x=pd.read_csv(REV/'bayes_layer1_tumor_shrinkage.csv')
v=1/x.n_EMT.values+1/x.n_Mal.values
out=[]
for truth in (0.,.2):
 R=1000
 gap=rng.normal(1.2,.5*np.sqrt(v),(R,len(v)))
 y=rng.normal(truth,np.sqrt(.12**2+.7**2*v),gap.shape)+.45*gap
 for n in [100,500,2000]:
  c=rng.normal(0,.5,(R,n));c-=c.mean(1,keepdims=True)
  obs=.45*c+rng.normal(0,.7,c.shape)
  ss=(c*c).sum(1)
  bhat=(obs*c).sum(1)/ss
  se=.7/np.sqrt(ss)
  d=y-bhat[:,None]*gap
  def record(method,mu,lo,hi):
   out.append([truth,n,R,method,(mu-truth).mean(),np.sqrt(np.mean((mu-truth)**2)),np.mean((lo<=truth)&(truth<=hi)),np.mean((lo>0)|(hi<0)),np.mean(hi-lo)])
  for h in [False,True]:
   label='propagated' if h else 'plug-in'
   record('HB-MSC '+label,*calibrated_mu(d,v,gap,se*h))
   a=d.mean(1)
   width=t.ppf(.975,len(v)-1)*np.sqrt(d.var(1,ddof=1)/len(v)+(gap.mean(1)*se*h)**2)
   record('Paired '+label,a,a-width,a+width)
  print(truth,n,flush=True)
pd.DataFrame(out,columns=['truth','reference_n','replicates','method','bias','rmse','coverage','rejection','width']).to_csv(ROOT/'results'/'reference_size.csv',index=False)
