"""One standalone vector and print file per analysis. No patient files required."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap
import numpy as np,pandas as pd,sys
base=Path(__file__).resolve().parent
dest=Path(sys.argv[1]) if len(sys.argv)>1 else base/'plots'
PREVIEW_DPI=600
mpl.rcParams.update({'font.family':'Arial','font.size':8,'font.weight':'normal','axes.labelsize':10,'axes.titlesize':11,'xtick.labelsize':9,'ytick.labelsize':9,'axes.linewidth':1,'xtick.major.size':5,'ytick.major.size':5,'pdf.fonttype':42,'svg.fonttype':'none','figure.dpi':PREVIEW_DPI,'savefig.dpi':700,'legend.frameon':False,'axes.spines.top':False,'axes.spines.right':False})
red,blue,purple,gray='#C74D55','#3977AD','#835FA8','#737983'
def read(n,folder='results'):return pd.read_csv(base/folder/(n+'.csv'))
def src(n):return read(n,'summary_results')
def start(w=5.5,h=3.1):
 global fig,ax
 fig,ax=plt.subplots(figsize=(w,h))
 ax.set_axisbelow(True)
def finish(n):
 sup=str(n).startswith('S')
 d=dest/('Supplementary_Figures' if sup else 'Figures')
 d.mkdir(exist_ok=True,parents=True)
 stem=d/(('Supplementary_Figure_' if sup else 'Figure_')+str(n))
 for ext in ['pdf','svg','tif']:
  kw={'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tif' else {}
  fig.savefig(str(stem)+'.'+ext,bbox_inches='tight',pad_inches=.09,**kw)
  if ext=='tif':
   from PIL import Image
   with Image.open(str(stem)+'.tif') as im: rgb=im.convert('RGB')
   rgb.save(str(stem)+'.tif',dpi=(700,700),compression='tiff_lzw')
 plt.close(fig)
def marks(X,loc=0):ax.axvline(loc,color=gray,ls='--',lw=.8,zorder=0)
def key(n=2):ax.legend(loc='lower left',bbox_to_anchor=(0,1.01),ncol=n,borderaxespad=0,handlelength=1.6,columnspacing=1.2)
def rows(labels):
 ax.set_yticks(np.arange(len(labels)),labels)
 ax.set_ylim(len(labels)-.45,-.55)
def ci(j,m,l,h,c,marker='o'):
 ax.plot([l,h],[j]*2,lw=1.25,color=c)
 ax.plot(m,j,marker,color=c,ms=5,mec='white',mew=.45)
start(6.65,4.45)
ax.axis('off');ax.set(xlim=(0,1),ylim=(0,1))
ax.text(.012,.955,'HB-MSC',fontsize=17,color='#253853',weight='bold')
ax.text(.012,.89,'How much of a single-cell contrast transfers to other scales?',fontsize=11)
for j,(color,label,title,two,three) in enumerate([
(blue,'01','Specimen weighting','Pair cell states within each tumour','Contrast direction and sensitivity to influential specimens'),
(purple,'02','Cohort transfer','Pool log hazard ratios across cohorts','Mean association and prediction interval for a new cohort'),
(red,'03','Tissue composition','Compare bulk expression models','Relative support for lineage and composition proxies')]):
 y=.67-j*.228
 ax.add_patch(FancyBboxPatch((.015,y),.965,.177,boxstyle='round,pad=.006,rounding_size=.017',fc=color+'0d',ec=color,lw=1))
 ax.text(.044,y+.087,label,va='center',color=color,fontsize=16,weight='bold')
 ax.text(.130,y+.126,title,fontsize=11,color=color,weight='bold')
 ax.text(.130,y+.078,two,fontsize=9)
 ax.text(.130,y+.030,three,fontsize=9)
ax.text(.012,.115,'Downstream check',fontsize=10,color='#253853',weight='bold')
ax.text(.012,.053,'Hold out one cohort at a time and compare models with matched inputs.',fontsize=9)
finish(1)
sim=read('simulation')
sim['id']=sim.scenario.str.split('_').str[0]
start(4.65,3.1)
d=sim[sim.id=='S2'].reset_index(drop=True)
for j,y in d.iterrows():
 c=red if j==0 else blue if j==7 else gray
 ax.plot([0,y.rmse],[j,j],color=c,lw=1.4)
 ax.scatter(y.rmse,j,color=c,s=31)
 ax.text(y.rmse+.017,j,f'{y.rmse:.3f}',va='center')
rows(d.method);ax.set(xlim=(0,.68),xlabel='Root mean squared error')
finish(2)
r=read('reference_size')
start(4.8,3.15)
for k,cc,ls,mm in [('HB-MSC propagated',blue,'-','o'),('Paired propagated',purple,'-','s'),('HB-MSC plug-in',blue,'--','o'),('Paired plug-in',purple,'--','s')]:
 t=r[(r.truth==0)&(r.method==k)]
 ax.plot(np.arange(3),t.coverage*100,color=cc,ls=ls,marker=mm,mfc='white' if ls=='--' else cc,ms=5,label=k)
ax.set_xticks(range(3),['100','500','2,000'])
ax.axhline(95,ls=':',color=gray,zorder=0)
ax.set(ylim=(60,100),ylabel='Coverage of nominal 95% intervals (%)',xlabel='Independent reference sample size')
key();finish(3)
sh=src('bayes_layer1_tumor_shrinkage').sort_values('raw_delta').reset_index(drop=True)
start(4.9,4.55)
marks(ax)
for j,t in sh.iterrows():
 ci(j,t.shrunk_theta_mean,t.shrunk_theta_low,t.shrunk_theta_high,blue)
ax.scatter(sh.raw_delta,sh.index,s=19,marker='D',fc='white',ec=red,label='Observed')
ax.plot([],[],'o-',color=blue,label='Posterior mean and 95% interval')
rows([f'{a}  ({b})' for a,b in zip(sh['sample'],sh.n_EMT)])
ax.set(xlabel='Basal-like score difference (EMT-like minus malignant)',ylabel='Tumour (EMT-like cells)')
key();finish(4)
d=read('regulons')
start(4.65,3.65);marks(ax);ax.axhline(0,ls='--',color=gray,lw=.8,zorder=0)
for yes,c,lab in [(False,gray,'Other regulons'),(True,purple,'Discovery q < 0.01')]:
 t=d[(d.CRA_q<.01)==yes]
 ax.scatter(t.CRA_mal_vs_norm_delta,t.GSE155698_unit_median_delta,color=c,s=17,alpha=.7,ec='white',lw=.35,label=lab)
for k,dx,dy in [('FOSL1',-36,15),('MYC',16,-20),('CDX2',16,-11)]:
 t=d[d.regulon==k+'(+)'].iloc[0]
 ax.annotate(k,(t.CRA_mal_vs_norm_delta,t.GSE155698_unit_median_delta),xytext=(dx,dy),textcoords='offset points',arrowprops={'arrowstyle':'-','lw':.7},bbox={'fc':'white','ec':'none','pad':.4})
ax.margins(y=.2)
ax.set(xlabel='Discovery contrast (malignant minus normal-like)',ylabel='External contrast (tumour minus adjacent)')
key();finish(5)
start(4.65,3.25)
df=src('bayes_layer2_cohort_inputs')
marks(ax,1)
for k,off,c,lab in [('PDAC8',-.15,blue,'PDAC8'),('Moffitt',.15,red,'Moffitt basal-like')]:
 for i,b in df.iterrows():
  v=b['beta_'+k];q=b['se_'+k]*1.96
  ci(i+off,np.exp(v),np.exp(v-q),np.exp(v+q),c)
 t=read('meta').query('marker==@k').iloc[0]
 ci(5+off,t.HR_median,t.HR_low,t.HR_high,c,'D')
 ax.plot([],[],'o-',color=c,label=lab)
ax.axhline(4.5,color='#CCCCCC',lw=.7)
rows(list(df.cohort)+['Pooled']);ax.set(xlabel='Hazard ratio per standard deviation',xlim=(.65,2.58))
key();finish(6)
start(4.5,2.7)
b=src('bayes_layer3_models')
b=b[(b.prior=='JZS_default_0.707')&(b.myeloid_proxy=='xCell_Macrophages')&(b['transform']=='RankINT_primary')]
for j,(k,c) in enumerate([('TCGA',blue),('QCMG',purple)]):
 for i,t in b[b.cohort==k].reset_index(drop=True).iterrows():
  ci(i+(j-.5)*.32,t.bayes_R2_median,t.bayes_R2_low,t.bayes_R2_high,c)
 ax.plot([],[],'o-',color=c,label=k)
rows(['Basal-like','Macrophage proxy','Both']);key();ax.set(xlim=(-.01,.51),xlabel='Bayesian R² for bulk PDAC8')
finish(7)
def lined(d,ylabels,xlab):
 start(4.4,max(2.8,.27*len(d)))
 marks(ax)
 for i,t in d.reset_index(drop=True).iterrows():ci(i,t.mu,t.low,t.high,blue if i%2==0 else purple)
 rows(ylabels);ax.set_xlabel(xlab)
start(5.1,2.75)
h=src('all_sample');h=h[h.cell_type=='EMT-like'].sort_values('n',ascending=False)
ax.bar(range(len(h)),h.n,color=[red if k in ['T12','T19'] else blue for k in h['sample']])
ax.set_xticks(range(len(h)),h['sample'],rotation=50,rotation_mode='anchor',ha='right',va='top')
ax.set_ylabel('EMT-like cell count');finish('S1')
start(4.8,3)
for j,c,m in [(10,gray,'s'),(19,red,'o'),(40,purple,'D')]:
 a=sim[(sim.id.str.startswith('P'))&(sim.J==j)&(sim.method=='Cell pooling')]
 ax.plot(a.share*100,a.wrong_sign*100,color=c,marker=m,label=f'Pooled, J = {j}')
a=sim[(sim.id.str.startswith('P'))&(sim.J==19)&(sim.method=='HB-MSC')]
ax.plot(a.share*100,a.wrong_sign*100,color=blue,marker='s',ls='--',label='HB-MSC, J = 19')
ax.set(xlabel='Rare cells from the two largest contributors (%)',ylabel='Significant wrong direction (%)',ylim=(-3,100))
key();finish('S2')
a=read('specimens')
a=a[(a.gate=='all')&(a.program=='Moffitt.Basal.25')&(~a.dropped.isin(['none','T12+T19']))].sort_values('log10BF')
start(4.7,4.2);marks(ax)
ax.scatter(a.log10BF,range(len(a)),color=[red if k=='T19' else blue for k in a.dropped],s=22)
rows(a.dropped);ax.set(xlabel='log10 Bayes factor for heterogeneity',ylabel='Omitted tumour');finish('S3')
a=read('specimens').query("dropped=='none'").sort_values(['program','gate'])
lined(a,[{'Moffitt.Basal.25':'Basal-like','Moffitt.Classical.25':'Classical','ICGC.Squamous.Up':'Squamous'}.get(k,k)+' · '+('strict' if m=='strict' else 'filtered') for k,m in zip(a.program,a.gate)],'Mean contrast with 95% credible interval')
finish('S4')
a=read('predictive').iloc[:10]
start(4.5,3.3);marks(ax,1)
for j,t in a.iterrows():ci(j,t.obs_HR,t.pred_HR_low,t.pred_HR_high,blue if j<5 else red)
rows([k+' · '+m for k,m in zip(a.held_out_cohort,a.marker)]);ax.set_xlabel('Observed HR and leave-one-out predictive interval');finish('S5')
a=read('stage').query("marker=='PDAC8' and denominator=='known'").rename(columns={'slope':'mu'})
lined(a,['All four' if k=='none' else 'Omit '+k for k in a.omitted],'Change in log HR per 10 percentage points');finish('S6')
a=read('reference_size').query('truth>0')
start(4.8,3.1)
for k,c,marker in [('HB-MSC plug-in',red,'o'),('HB-MSC propagated',blue,'s'),('Paired propagated',purple,'D')]:
 t=a[a.method==k]
 ax.plot(range(3),100*t.rejection,marker=marker,color=c,label=k)
ax.set_xticks(range(3),['100','500','2,000'])
ax.set(xlabel='Independent reference sample size',ylabel='Intervals excluding zero (%)',ylim=(0,75));key(2);finish('S7')
if not (base/'results/loco_recheck.csv').exists():sys.exit()
names=dict(full='DeconfSurv',ridge9='Ridge Cox, 9 modules',ridge12='Ridge Cox, 12 modules',noInv='Without V-REx',noOrth='Without residualisation',eight_orth='Eight genes, adjusted',eight_noOrth='Eight genes, unadjusted',Attention_Surv='Attention',DeepSurv_Tuned='MLP',ResNet_Surv='Residual network',Raw_PDAC8='Fixed PDAC8',Moffitt_Basal='Moffitt basal-like',PurIST7='PurIST, 7 pairs',ElasticNet='Elastic net',SmoothL1='Smoothed L1',Boost='Boosted trees')
a=read('paired_fixed_oof').query("A=='full'").rename(columns={'delta_A_minus_B':'mu','lo':'low','hi':'high'}).sort_values('mu')
lined(a,[names[k] for k in a.B],'Mean C-index difference (DeconfSurv minus comparator)')
finish(8)
a=read('loco_recheck').set_index('model').drop(columns='mean')
start(4.5,4.7)
ax.imshow(a.values,cmap=LinearSegmentedColormap.from_list('seq',['#f7f7fa','#b8cfe5','#689ac6']),aspect='auto',vmin=.45,vmax=.75)
for (i,j),v in np.ndenumerate(a.values):ax.text(j,i,'%.3f'%v,va='center',ha='center')
ax.set_xticks(range(5),a.columns);ax.set_yticks(range(len(a)),[names[k] for k in a.index])
ax.tick_params(length=0);finish('S8')
