import scanpy as sc, numpy as np,pandas as pd,glob,joblib,os
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
pd8='SPP1 B2M CD74 IFI44L CXCL6 SLCO2A1 CXCL11 CXCL10'.split()
sets=pd.read_csv('sets.csv').groupby('ind')['values'].apply(list).to_dict()
sets['IFN']='ISG15 IFIT1 IFIT2 IFIT3 MX1 OAS1 OAS2 STAT1 IRF7 RSAD2'.split()
sets['EMT']='ZEB1 ZEB2 SNAI1 SNAI2 VIM FN1 CDH2 TWIST1'.split()
def norm(a):
 a.var_names_make_unique()
 sc.pp.normalize_total(a,target_sum=1e4)
 sc.pp.log1p(a)
def module(a,g):
 v=a.var_names.intersection(g)
 x=a[:,v].X.toarray()
 return ((x-x.mean(0))/np.maximum(x.std(0),1e-6)).mean(1)
a=sc.read_10x_h5('filtered_feature_bc_matrix.h5')
norm(a)
pos=pd.read_csv('tissue_positions_list.csv.gz',index_col=0,header=None).loc[a.obs_names]
s=pd.DataFrame(dict(x=pos[5],y=pos[4],row=pos[2],col=pos[3]))
mods=dict(PDAC8=pd8,G_IR=open('out/G_IR_genes.txt').read().split(),FOSL1=['FOSL1'],Macrophage=['C1QA','C1QB','CSF1R','CD163'],mregDC=['LAMP3','CCR7','FSCN1','CCL19'],Endothelial=['PECAM1','VWF','KDR','EMCN'])
lr=[('LGALS9','HAVCR2'),('CXCL10','CXCR3'),('CCL7','CCR2'),('HLA-F','LILRB2')]
for g,h in lr:mods[g]=[g];mods[h]=[h]
for k,v in mods.items():
 print(k,list(a.var_names.intersection(v)),flush=True)
 if len(a.var_names.intersection(v)):s[k]=module(a,v)
s.to_csv('spots.csv.gz')
rows=[]
for g,h in [(g,h) for g in list(mods)[:3] for h in list(mods)[3:6]]+lr:
 if g in s and h in s:rows.append([g,h,len(s),s[g].corr(s[h],method='spearman')])
pd.DataFrame(rows,columns=['a','b','n','rho']).to_csv('spatial.csv',index=False)
m={k:joblib.load(k+'.joblib') for k in ['Malignant','EMT-like']}
obs=[]
for folder in sorted(glob.glob("ext/*TISSUE*/")):
 f=folder.rstrip("/")
 dirs=[u for u in glob.glob(folder+"*") if os.path.isdir(u)]
 a=sc.read_10x_mtx(dirs[0]) if dirs else sc.read_10x_h5(glob.glob(folder+"*.h5")[0])
 a.var_names_make_unique()
 sc.pp.filter_cells(a,min_genes=201)
 mt=a[:,a.var_names.str.startswith('MT-')].X.sum(1).A1/a.X.sum(1).A1
 epi=a[:,'EPCAM KRT19 KRT8 KRT18'.split()].X.getnnz(1)>=2
 imm=a[:,'PTPRC CD68 CD3D'.split()].X.getnnz(1)>0
 a=a[epi&~imm&(mt<.2)].copy()
 if not len(a):continue
 norm(a)
 o=pd.DataFrame(index=a.obs_names)
 o['sample']=f.split('/')[1]
 for k,model in m.items():o[k]=model.predict_proba(a[:,pd8].X.toarray())[:,1]
 for k,g in sets.items():o[k]=a[:,a.var_names.intersection(g)].X.mean(1).A1
 print(f,len(o),flush=True)
 obs.append(o)
d=pd.concat(obs)
d.to_csv('external_cells.csv.gz')
e=d.groupby('sample').mean()
e['n']=d.groupby('sample').size()
e.to_csv('external.csv')
e=e.groupby(e.index.str.replace('11[AB]','11',regex=True)).mean()
print(e)
for k in m:print(k,roc_auc_score(e.index.str.startswith('PDAC'),e[k]))
