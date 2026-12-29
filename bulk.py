import pandas as pd, numpy as np,os
from pathlib import Path
from hbmsc import fit_layer3_jzs_attribution
src=Path(os.environ.get('HB_INPUT','input'))
work=Path(os.environ.get('HB_WORK','work'))
rows=[]
for k in ['TCGA','QCMG']:
 c=pd.read_csv(work/f'bayes_export_{k}.csv')
 a=pd.read_csv(src/f'{k}_xcell.csv',index_col=0)
 b=pd.read_csv(src/f'{k}_estimate.csv').set_index('sample')
 for proxy,x in [('xCell',a.Macrophages),('ESTIMATE',b.immune)]:
  for scale in [.5,2**-.5,1.]:
   for rank in [True,False]:
    z=fit_layer3_jzs_attribution(c.z,c.moffitt_basal_z,x.loc[c.sampleId],rank,scale)
    rows.append(dict(cohort=k,proxy=proxy,scale=scale,**z))
pd.DataFrame(rows).to_csv('results/bulk.csv',index=False)
