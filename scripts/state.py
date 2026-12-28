import numpy as np,pandas as pd,scanpy as sc
a=sc.read_h5ad('../data/processed/pancreas_post_qc.h5ad')
o=pd.read_csv('cells.csv.gz',index_col=0).loc[a.obs_names]
a.obs=o
sc.pp.normalize_total(a,target_sum=10000)
sc.pp.log1p(a)
d=a[o.keep&o.cell_type.str.startswith('Ductal')].copy()
d.write('duct.h5ad')
sets=pd.read_csv('sets.csv').groupby('ind')['values'].apply(list).to_dict()
sets['IFN']='ISG15 IFIT1 IFIT2 IFIT3 MX1 OAS1 OAS2 STAT1 IRF7 RSAD2'.split()
sets['ISR']='ATF4 DDIT3 ASNS TRIB3 PPP1R15A CHAC1 ATF3'.split()
sets['EMT']='ZEB1 ZEB2 SNAI1 SNAI2 VIM FN1 CDH2 TWIST1'.split()
for k,g in sets.items():
 v=d.var_names.intersection(g)
 print(k,len(v),len(g),flush=True)
 m=d[:,v].X.toarray()
 d.obs[k]=((m-m.mean(0))/np.maximum(m.std(0),1e-6)).mean(1)
d.obs.to_csv('programs.csv.gz')
strict=d[(~d.obs.immune)&d.obs.epi].copy()
sc.pp.filter_genes(strict,min_cells=round(.01*len(strict)))
pd.DataFrame(strict.X.toarray(),columns=strict.var_names,index=strict.obs_names).to_csv('strict.tsv',sep='\t',float_format='%.5g')
