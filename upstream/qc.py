import anndata as ad,numpy as np,pandas as pd,scrublet as scr
from concurrent.futures import ThreadPoolExecutor
a=ad.read_h5ad('../data/processed/pancreas_post_qc.h5ad')
x=a.X.tocsr()
assert x.min()>=0 and np.all(x.data==np.floor(x.data))
o=a.obs.join(pd.read_table('../results/Fig4/meta.txt',index_col=0),validate='1:1')
assert o.cell_type.notna().all()
o['umi']=x.sum(1).A1
o['genes']=x.getnnz(1)
o['mt']=100*x[:,a.var_names.str.startswith('MT-')].sum(1).A1/o.umi
print(a,o.groupby(['sample','group'],observed=True).size())
o.groupby(['sample','group'],observed=True)[['umi','genes','mt','total_counts','n_genes_by_counts','pct_counts_mt']].describe().to_csv('qc.csv')
g='PTPRC CD68 CD3D EPCAM KRT19 KRT8 KRT18 SPI1 SPIB FOSL1'.split()
o[g]=x[:,a.var_names.get_indexer(g)].toarray()
assert set(g)<=set(a.var_names)
def run(item):
 s,i=item
 m=scr.Scrublet(x[i],expected_doublet_rate=.06,random_state=42)
 score,p=m.scrub_doublets(n_prin_comps=20,use_approx_neighbors=False,verbose=False)
 print(s,len(i),m.threshold_,p.mean(),flush=True)
 return pd.DataFrame(dict(score=score,call=p,threshold=m.threshold_),index=o.index[i])
with ThreadPoolExecutor(6) as pool:
 o=o.join(pd.concat(pool.map(run,o.groupby('sample',observed=True).indices.items())))
assert o.score.notna().all()
o['epi']=o[g[3:7]].gt(0).sum(axis=1)>=2
o['immune']=o[g[:3]].gt(0).any(axis=1)
o['mixed']=o.epi&o.immune&o.call
o['keep']=~o.call
o.to_csv('cells.csv.gz')
d=o[o.cell_type.str.startswith('Ductal')].copy()
d[d.cell_type.str.contains('EMT')].to_csv('emt.csv')
d[g]=d[g].gt(0)
for keys,name in [(['cell_type'],'states'),(['cell_type','sample'],'sources'),(['cell_type','keep'],'sensitivity')]:
 h=d.groupby(keys,observed=True)
 h[g+['call','immune','mixed','epi']].mean().join(h.score.agg(['size','mean','median','max'])).to_csv(name+'.csv')
