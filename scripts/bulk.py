import sys,os,importlib,numpy as np,pandas as pd,gseapy as gp
sys.path.append("../IR_immune_remodeling_2026-09-07/scripts/config")
from scipy.stats import spearmanr
sys.path.append('../IR_immune_remodeling_2026-09-07/scripts')
b=importlib.import_module('05_ir_immune_ssgsea')
b.irm_cfg.OUT='out'
b.CACHE="cache"
pd8='SPP1 B2M CD74 IFI44L CXCL6 SLCO2A1 CXCL11 CXCL10'.split()
ir=open('out/G_IR_genes.txt').read().split()
z=lambda x:(x-x.mean())/x.std()
sets=b.dump_gene_sets()
checks=[]; pairs=[]
for k in ['TCGA','QCMG']:
 p='out/'+k+'_'
 m=pd.read_csv(p+'patient_master.csv')
 x=pd.read_csv(p+'expr_panel.csv').set_index('sampleId').loc[m.sampleId].drop(columns='patientId')
 if k=='TCGA':x=np.log2(1+x)
 for l,g in [('PDAC8',pd8),('IR',ir)]:
  v=z(x[x.columns.intersection(g)]).mean(axis=1)
  m[l+'_score']=v.values;m[l+'_z']=z(v).values
 m['IR_score_orth']=z(x[x.columns.intersection(set(ir)-set(pd8))]).mean(1).values
 m.to_csv(p+'patient_master.csv',index=False)
 mat=b.read_tcga_matrix() if k=='TCGA' else b.fetch_qcmg_full_matrix()
 t,_=b.subset_to_patients(mat,m)
 print(k,t.shape,t.isna().sum().sum(),t.min().min(),t.max().max())
 assert np.isfinite(t.values).all()
 sc=b.ssgsea_scores(t,list(t.columns),sets)
 res=gp.ssgsea(data=t.T,gene_sets=sets,sample_norm_method='rank',correl_norm_type='rank',weight=1,min_size=5,max_size=5000,threads=4,outdir=None,no_plot=True).res2d.pivot(index='Name',columns='Term',values='ES')
 for j in sc:
  if j in res: checks.append([k,j,sc[j].corr(res[j].astype(float)),spearmanr(sc[j],res.loc[sc.index,j]).statistic])
 pd.DataFrame(checks,columns=['cohort','set','pearson','spearman']).to_csv('out/check.csv',index=False)
 for j in 'CD274 PDCD1 CTLA4 TIGIT LAG3 HAVCR2 PDCD1LG2 CD276'.split():
  if j in t:
   for l in ['PDAC8_z','IR_z']:pairs.append([k,j,l,*spearmanr(m[l],t[j])])
 t.T.to_csv(k+'.tsv.gz',sep='\t')
pd.DataFrame(pairs,columns=['cohort','gene','score','rho','p']).to_csv('out/checkpoints.csv',index=False)
b.main()
