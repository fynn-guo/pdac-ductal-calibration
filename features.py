"""Construct single-sample features from aligned expression and clinical exports."""
from pathlib import Path
import os,pandas as pd,numpy as np
work=Path(os.environ.get('HB_WORK','work'))
source=work
s=Path(__file__).parent/'summary_results'
genes=(s/'genes.txt').read_text().splitlines()
sets=pd.read_csv(s/'sets.csv').groupby('ind')['values'].apply(list)
m=dict(PDAC8=genes[:8],Basal=sets['Moffitt.Basal.25'],Classical=sets['Moffitt.Classical.25'],Squamous=sets['ICGC.Squamous.Up'],FOSL1_chip=list(pd.read_csv(s/'FOSL1_targets.csv').Target),Myeloid=genes[69:83],Tcell=genes[83:93],Stroma=genes[93:103],IFN=genes[103:113],ISR=genes[113:120],Prolif=genes[120:])
pairs=[('GPR87','REG4',1.994),('KRT6A','ANXA10',2.031),('BCAR3','GATA6',1.618),('PTGES','CLDN18',.922),('ITGA3','LGALS4',1.059),('S100A2','SLC40A1',2.505),('KRT5','CLRN3',.485)]
def encode(r):
 out=r[genes].add_prefix('G_')
 out=out.assign(**{'mod_'+k+'_r':r[r.columns.intersection(v)].mean(axis=1) for k,v in m.items()})
 out['PurIST_logit']=-6.815+sum((r[a]>r[b])*v for a,b,v in pairs)
 return out
if __name__=='__main__':
 rows=[]
 for k in ['TCGA','QCMG','GSE71729','GSE57495','CPTAC']:
  y=pd.read_csv(source/('bayes_export_'+k+'.csv'),dtype={'patientId':str}).set_index('patientId')
  r=pd.read_csv(work/(k+'_ranks.csv.gz'),index_col=0,float_precision='round_trip').T.loc[y.index]/12188.0
  assert r.shape[1]==12188
  a=encode(r)
  a=a.assign(cohort=k,time_months=y.time_months,event=y.event,PDAC8_z=y.z,Moffitt_Basal_z=y.moffitt_basal_z)
  rows.append(a.reset_index())
 df=pd.concat(rows,ignore_index=True)
 assert not df.isna().any().any()
 df.to_csv(work/'ml_5cohort_harmonized_features.csv',index=False)
