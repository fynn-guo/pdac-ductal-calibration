import pandas as pd,numpy as np,scanpy as sc,sys
sys.path.insert(0,'deps/infercnvpy/tl')
from _infercnv import infercnv
a=sc.read_h5ad('duct.h5ad')
g=pd.read_table('refGene.txt.gz',header=None,usecols=[2,4,5,12])
g.columns=['chromosome','start','end','symbol']
g=g[g.chromosome.str.fullmatch('chr[0-9]+')].sort_values('start').drop_duplicates('symbol').set_index('symbol')
a.var=a.var.join(g)
a=a[:,a.var.start.notna()].copy()
ref=(a.obs.group=='Normal')&(a.obs.cell_type=='Ductal (Normal-like)')&~a.obs.immune
print(a,ref.sum())
infercnv(a,reference=a.X[ref.values].mean(0).A,n_jobs=6,chunksize=800,dynamic_threshold=None)
a.obs['cnv']=np.sqrt(a.obsm['X_cnv'].power(2).mean(1).A1)
a.obs[['cnv']].to_csv('cnv.csv.gz')
