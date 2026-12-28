"""Summarize only a complete all-TF AUCell run. Keep candidate analysis separate."""
import pandas as pd,numpy as np,ast,gzip,os
from scipy.stats import fisher_exact,wilcoxon
from pathlib import Path
from statsmodels.stats.multitest import multipletests
d=pd.read_csv('programs.csv.gz',index_col=0)
d=d[d.epi&~d.immune]
a=pd.read_csv('auc.csv',index_col=0)
assert set(a.index)==set(d.index) and len(a)==26608 and np.isfinite(a.values).all()
d=d.loc[a.index]
z=a.groupby([d['sample'],d.cell_type.str[8:-1]]).mean()
z=z[z.index.get_level_values(0).str.startswith('T')]
rows=[]
for j in a:
 x=z[j].unstack()[['Malignant','Normal-like']].dropna()
 diff=x.Malignant-x['Normal-like']
 rows.append([j,len(diff),diff.median(),wilcoxon(diff).pvalue if diff.abs().sum()>0 else 1])
r=pd.DataFrame(rows,columns='regulon pairs delta p'.split())
r['q']=multipletests(r.p,method='fdr_bh')[1]
r.to_csv('full_regulons.csv',index=False)
g=pd.read_csv('reg.csv',skiprows=[0,2])
u=set(gzip.open('universe.gz','rt').read().split())
c=pd.read_table('fos.tsv').set_index('Target_genes')
v={i for s in g.loc[g.iloc[:,0]=='FOSL1','TargetGenes'] for i,w in ast.literal_eval(s)}&u
h=set(c.index)&u
pd.DataFrame(index=sorted(v)).join(c).to_csv('full_FOSL1.csv')
print('tested, targets, ChIP, overlap',len(u),len(v),len(h),len(h&v))
if v:print(fisher_exact([[len(v&h),len(v-h)],[len(h-v),len(u-h-v)]],alternative='greater'))
print(r[r.regulon.str.startswith(('SPI1','SPIB','FOSL1','KLF','MYC'))])
Path('FULL_VERIFIED').write_text('AUCell rows and finite values verified\n')
