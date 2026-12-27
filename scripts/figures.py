from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt,numpy as np,pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import precision_recall_curve,roc_curve
from lifelines import KaplanMeierFitter
from pypdf import PdfReader,PdfWriter
PREVIEW_DPI=600
mpl.rcParams.update({'font.family':'Arial','font.size':8,'font.weight':'normal','axes.labelsize':10,'axes.titlesize':11,'xtick.labelsize':9,'ytick.labelsize':9,'axes.linewidth':1,'xtick.major.size':5,'ytick.major.size':5,'pdf.fonttype':42,'figure.dpi':PREVIEW_DPI,'savefig.dpi':700,'legend.frameon':False})
red,blue,purple,gray='#C74D55','#3977AD','#835FA8','#737983'
div=LinearSegmentedColormap.from_list('d',[blue,'#ffffff',red])
seq=LinearSegmentedColormap.from_list('s',['#f4f5fa',purple])
root=Path('Panels');root.mkdir(exist_ok=True)
files={}
def start(title,w=3.45,h=2.65):
 global ax
 fig,ax=plt.subplots(figsize=(w,h))
 ax.set_axisbelow(True);ax.set_title(title,loc='left',pad=10)
def finish(n):
 f=root/(n+'.pdf')
 plt.savefig(f,bbox_inches='tight',pad_inches=.11)
 files.setdefault(n[:-1],[]).append(f)
 plt.close()
def ticks(labels):
 ax.set_xticks(range(len(labels)),labels,rotation=38,ha='right',va='top',rotation_mode='anchor')
def heat(n,t,d,label,signed=False,w=3.2,h=3):
 start(t,w,h)
 b=np.nanmax(np.abs(d.values))
 im=ax.imshow(d,cmap=div if signed else seq,vmin=-b if signed else 0,vmax=b,aspect='auto',interpolation='none')
 ticks(d.columns);ax.set_yticks(range(len(d)),d.index)
 plt.colorbar(im,ax=ax,shrink=.7,label=label)
 finish(n)
def bars(n,t,v,l,c=blue):
 start(t,3.25,max(2,len(v)*.19))
 ax.barh(v.index,v,color=c);ax.set_xlabel(l);ax.invert_yaxis();finish(n)
def diag():
 ax.plot([0,1],[0,1],ls='--',lw=.9,color=gray,zorder=0)
 ax.set(xlim=(-.02,1.02),ylim=(-.02,1.02))
read=pd.read_csv
o=read('cells.csv.gz',index_col=0).join(read('umap.csv.gz',index_col=0))
assert o['0'].notna().all()
order=['Normal-like','Malignant','EMT-like']
def umap(n,title,q):
 start(title,4.1,3.2)
 for i,(k,v) in enumerate(q.groupby('cell_type')):
  ax.scatter(v['0'],v['1'],s=.35,rasterized=True,lw=0,c=[plt.cm.tab20(i)],label=k)
 ax.legend(bbox_to_anchor=(1,1),loc='upper left',markerscale=7);ax.axis('off');finish(n)
umap('Figure1A','Pancreatic atlas',o)
bars('Figure1B','Cell composition',o.cell_type.value_counts(),'Cells')
bars('Figure1C','Cells by specimen',o.groupby('sample').size().sort_values(),'Cells',[red if s.startswith('T') else blue for s in o.groupby('sample').size().sort_values().index])
for i,k in enumerate(['umi','genes','mt','score']):
 bars('SFigure1'+'ABCD'[i],'Sample medians',o.groupby('sample')[k].median().sort_values(),['UMIs','Detected genes','Mitochondrial counts (%)','Scrublet score'][i])
d=read('programs.csv.gz',index_col=0).join(read('cnv.csv.gz',index_col=0))
d.cell_type=d.cell_type.str[8:-1]
umap('Figure2A','Ductal annotations',d.join(o[['0','1']]))
a=read('all_sample.csv');b=read('strict_sample.csv')
def paired(n,t,x,k,y):
 start(t)
 x=x[x['sample'].str.startswith('T')].pivot(index='sample',columns='cell_type',values=k)[order]
 for row in x.values:ax.plot(range(3),row,color='#c2c6cf',marker='o',ms=2,lw=.65)
 ax.scatter(range(3),x.median(),c=[blue,red,purple],zorder=5,s=32);ticks(order);ax.set_ylabel(y);finish(n)
for j,k in enumerate(['cnv','Moffitt.Basal.25','Moffitt.Classical.25','ICGC.Squamous.Up','IFN','ISR']):
 for pre,x in [('Figure2',a),('SFigure2',b)]:
  paired(pre+'BCDEFG'[j],['Inferred CNV burden','Moffitt basal-like','Moffitt classical','Bailey squamous','Interferon response','Integrated stress response'][j],x,k,'RMS deviation' if not j else 'Mean gene z score')
bars('SFigure2A','EMT-like cells by specimen',read('emt.csv')['sample'].value_counts(),'Cells',purple)
v=d[d.epi&~d.immune]
for n,x in [('Figure3A',d),('Figure3B',v)]:
 heat(n,'Ductal marker detection' if n[-1]=='A' else 'Strict epithelial subset',x.assign(**{g:x[g].gt(0) for g in ['SPI1','SPIB','FOSL1','PTPRC']}).groupby('cell_type')[['SPI1','SPIB','FOSL1','PTPRC']].mean().T[order]*100,'Positive (%)',h=2)
f=read('targeted_FOSL1.csv',index_col=0)
bars('Figure3C','FOSL1 binding near candidate genes',f['FOSL1|Average'].nlargest(12),'Mean ChIP-Atlas score',purple)
bars('SFigure3A','CPTAC RNA–protein agreement',read('paired.csv',index_col=0).rho.dropna(),'Spearman ρ')
bars('SFigure3B','Protein availability',read('paired.csv',index_col=0).n,'Tumors with measurements',gray)
if Path('regulon_summary.csv').exists():
 z=read('regulon_summary.csv',index_col=0)
 heat('Figure3D','Targeted SCENIC',z,'Mean AUCell',h=max(2,len(z)*.23))
q=read('out/IR_interactions.csv')
q.sender_cell=q.sender_cell.str[8:-1]
q=q[q.interacting_pair!='INS_INSR']
heat('Figure4A','Ductal–immune interactions',pd.crosstab(q.receiver_cell,q.sender_cell)[order],'Nominal calls',h=2.5)
for i,k in enumerate(['Macrophages','mregDCs','T cells','B cells','Plasma Cells']):
 t=q[q.receiver_cell==k].pivot_table(index='interacting_pair',columns='sender_cell',values='mean').reindex(columns=order)
 heat(['Figure4B','Figure4C','Figure4D','SFigure4B','SFigure4C'][i],'Ductal ligands to '+k,t,'CPDB mean',h=max(2,len(t)*.19))
heat('SFigure4A','Atlas interaction counts',read('global.csv',index_col=0),'Nominal calls',w=4.6,h=4)
r=read('associations.csv')
for n,k,m in [('Figure4E','ssGSEA','PDAC8_z'),('Figure4F','checkpoint','PDAC8_z'),('SFigure4D','ssGSEA','IR_z'),('SFigure4E','TIDE','PDAC8_z'),('SFigure4F','ESTIMATE','PDAC8_z')]:
 heat(n,k+' and '+m.split('_')[0],r[(r.method==k)&(r.score==m)].pivot(index='term',columns='cohort',values='rho'),'Spearman ρ',True,2.5,2.3)
s=read('spots.csv.gz')
for i,k in enumerate(['PDAC8','G_IR','FOSL1','Macrophage','mregDC','Endothelial']):
 start('GSM8641003  /  '+k,3.1,3)
 lim=np.percentile(abs(s[k]),98)
 im=ax.scatter(s.x,-s.y,c=s[k],s=4,lw=0,cmap=div,vmin=-lim,vmax=lim)
 ax.set_aspect('equal');ax.axis('off');plt.colorbar(im,ax=ax,label='Mean gene z score',shrink=.7)
 finish('SFigure4'+'GHIJKL'[i])
sp=read('spatial.csv')
heat('Figure4G','Spatial co-expression',sp.iloc[:9].pivot(index='a',columns='b',values='rho'),'Spot-level ρ',True,h=2)
bars('SFigure4M','Spatial ligand–receptor concordance',sp.iloc[9:].set_index(sp.iloc[9:].a+' / '+sp.iloc[9:].b).rho,'Spot-level ρ',purple)
cv=read('oof.csv.gz')
for i,k in enumerate(['Malignant','EMT-like']):
 for l,func in enumerate([roc_curve,precision_recall_curve]):
  start(k+' vs normal-like')
  for m,c in [('fixed',blue),('nested',red)]:
   z=cv[(cv.task==k)&(cv.model==m)]
   x,y,_=func(z.y,z.p)
   if l:x,y=y,x
   ax.plot(x,y,color=c,label='Fixed PDAC8' if m=='fixed' else 'Nested selection')
  if not l:diag()
  else:ax.axhline(z.y.mean(),ls='--',color=gray)
  ax.set(xlabel=['False-positive rate','Recall'][l],ylabel=['True-positive rate','Precision'][l]);ax.legend(loc='lower left' if l else 'lower right');finish('Figure5'+'ABCD'[i+l*2])
 start(k+' calibration');diag()
 for m,z in read('cal.csv').query('task==@k').groupby('model'):
  ax.plot(z.predicted,z.observed,'o-',ms=3,label=m,color=blue if m=='fixed' else red)
 ax.set(xlabel='Predicted probability',ylabel='Observed proportion');ax.legend();finish('Figure5'+'EF'[i])
 for j,m in enumerate(['fixed','nested']):
  z=cv[(cv.task==k)&(cv.model==m)]
  v=z.groupby('fold').apply(lambda t:np.mean((t.y-t.p)**2))
  v.index=['Fold '+str(u+1) for u in v.index]
  bars('SFigure5'+'ABCD'[i*2+j],k+' / '+m,v,'Brier score')
 sel=read('selected.csv').query('task==@k').genes.str.split(',').explode().value_counts()
 bars('SFigure5'+'EF'[i],k+' feature selection',sel,'Outer folds',purple)
z=read('cv.csv')
start('Grouped out-of-fold performance')
for i,k in enumerate(['roc_auc','pr_auc']):ax.bar(np.arange(4)+.35*i,z[k],.35,color=[blue,red][i],label=['ROC AUC','PR AUC'][i])
ax.set_xticks(np.arange(4)+.175,z.task+' / '+z.model,rotation=38,rotation_mode='anchor',ha='right',va='top');ax.set_ylim(0,1.04);ax.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,1.15));finish('SFigure5G')
if Path('external.csv').exists():
 x=read('external.csv',index_col=0)
 for i,k in enumerate(['Malignant','EMT-like']):
  y=x[k].sort_values()
  bars(['Figure5G','SFigure5H'][i],'GSE155698 / '+k,y,'Mean classifier probability',[blue if j.startswith('Adj') else red for j in y.index])
m=read('cox.csv');z=pd.concat([m[m.model=='univariable'],read('meta.csv').assign(cohort='Pooled')],ignore_index=True)
start('Overall survival across cohorts',3.8,2.6)
for i,v in z.iterrows():
 ax.plot([v.low,v.high],[i,i],color=gray);ax.scatter(v.HR,i,c=red if i==5 else blue,marker='D' if i==5 else 'o',s=25,zorder=3)
ax.set_yticks(range(len(z)),z.cohort);ax.invert_yaxis();ax.axvline(1,ls='--',lw=1,color=gray);ax.set_xlabel('Hazard ratio per SD (95% CI)');finish('Figure6A')
for i,k in enumerate(z.cohort[:-1]):
 x=read(k+'_os.csv')
 start(k+' overall survival',3.7,2.8)
 times=np.arange(0,61,12)
 for b,c,label in [(True,red,'High'),(False,blue,'Low')]:
  y=x[(x.z>=x.z.median())==b]
  km=KaplanMeierFitter().fit(y.time_months,y.event,label=label)
  km.plot_survival_function(ax=ax,ci_show=False,show_censors=True,censor_styles={'ms':3},color=c)
  for t in times:ax.text(t,-.39-.1*int(b),str((y.time_months>=t).sum()),transform=ax.get_xaxis_transform(),ha='center',color=c)
  ax.text(-.08,-.39-.1*int(b),label,transform=ax.transAxes,ha='right',color=c)
 ax.text(-.08,-.29,'Number at risk',transform=ax.transAxes)
 ax.set(xlim=(0,60),ylim=(0,1.03),xticks=times,xlabel='Months',ylabel='Survival probability');ax.legend(title='PDAC8')
 finish(['Figure6B','Figure6C','SFigure6A','SFigure6B','SFigure6C'][i])
 t=read(k+'_cal.csv');start(k+' calibration at 24 months');diag()
 ax.plot(t['mean.predicted'],t['KM.corrected'],'o-',color=purple)
 ax.set(xlabel='Predicted survival',ylabel='Bootstrap-corrected survival');finish(['Figure6D','Figure6E','SFigure6D','SFigure6E','SFigure6F'][i])
 start(k+' decision curves at 24 months')
 for (g,t),c in zip(read(k+'_dca.csv').groupby('variable'),[gray,blue,red]):ax.plot(t.threshold,t.net_benefit,label='PDAC8' if g=='risk' else g,color=c)
 ax.set(xlim=(0,1),ylim=(-.1,1),xlabel='Risk threshold',ylabel='Net benefit');ax.legend();finish(['Figure6F','Figure6G','SFigure6G','SFigure6H','SFigure6I'][i])
start('Harrell’s C and 24-month AUC',4.1,2.8)
for j,label in enumerate(['C','AUC24']):
 for i,k in enumerate(z.cohort[:-1]):
  v=read(k+'_perf.csv',index_col=0).loc[label]
  ax.errorbar(v.est,i+.22*j,xerr=[[v.est-v['2.5%']],[v['97.5%']-v.est]],fmt='o',ms=4,c=[blue,red][j],label=(['C-index','IPCW AUC'][j] if not i else None))
ax.set_yticks(np.arange(5)+.11,z.cohort[:-1]);ax.axvline(.5,color=gray,ls='--');ax.set_xlabel('Estimate (bootstrap 95% CI)');ax.legend(bbox_to_anchor=(1,1),loc='upper left');finish('Figure6H')
bars('SFigure3C','Malignant vs normal-like',read('regulon_paired.csv',index_col=0)['diff'].sort_values(),'Median paired AUCell difference',purple)
r=read('associations.csv')
v=r[(r.method=='xCell')&(r.score=='PDAC8_z')].pivot(index='term',columns='cohort',values='rho')
heat('SFigure4N','xCell and PDAC8',v.loc[v.index.str.contains('Macrophages|DC|CD8|Endothelial')],'Spearman ρ',True,h=3.5)
for name,panels in files.items():
 w=PdfWriter()
 for p in sorted(panels):
  w.add_page(PdfReader(p).pages[0]);w.add_outline_item(title=p.stem,page_number=len(w.pages)-1)
 w.write(name+'.pdf')
pd.DataFrame([(n,p.stem) for n,ps in files.items() for p in sorted(ps)],columns=['figure','panel']).to_csv('manifest.csv',index=False)
