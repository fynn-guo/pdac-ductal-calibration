import numpy as np,pandas as pd,scanpy as sc,joblib
from sklearn.feature_selection import SelectKBest,f_classif
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold,GridSearchCV
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,precision_recall_curve,auc
from sklearn.calibration import calibration_curve
a=sc.read_h5ad('duct.h5ad')
pd8='SPP1 B2M CD74 IFI44L CXCL6 SLCO2A1 CXCL11 CXCL10'.split()
results=[];features=[];cal=[];oo=[]
for state in ['Malignant','EMT-like']:
 d=a[a.obs.cell_type.isin(['Ductal ('+state+')','Ductal (Normal-like)'])].copy()
 y=d.obs.cell_type.str.contains(state).astype(int).values
 g=d.obs['sample'].values
 X=d[:,pd8].X.toarray()
 def rf():return RandomForestClassifier(n_estimators=100,min_samples_leaf=3,random_state=42,n_jobs=2)
 joblib.dump(rf().fit(X,y),state+'.joblib')
 for name in ['fixed','nested']:
  p=np.zeros(len(y))
  for j,(i,t) in enumerate(GroupKFold(5).split(X,y,g)):
   assert not set(g[i])&set(g[t])
   if name=='fixed':p[t]=rf().fit(X[i],y[i]).predict_proba(X[t])[:,1]
   else:
    fit=GridSearchCV(make_pipeline(SelectKBest(f_classif,k=8),rf()),{'randomforestclassifier__min_samples_leaf':[3,20]},cv=GroupKFold(3),scoring='average_precision',n_jobs=3).fit(d.X[i],y[i],groups=g[i])
    p[t]=fit.predict_proba(d.X[t])[:,1]
    features.append([state,j,fit.best_params_,','.join(d.var_names[fit.best_estimator_[0].get_support()])])
   oo.append(pd.DataFrame(dict(cell=d.obs_names[t],sample=g[t],task=state,model=name,fold=j,y=y[t],p=p[t])))
  pr,rec,_=precision_recall_curve(y,p)
  results.append([state,name,len(y),y.mean(),roc_auc_score(y,p),average_precision_score(y,p),auc(rec,pr),brier_score_loss(y,p)])
  print(results[-1],flush=True)
  obs,pred=calibration_curve(y,p,n_bins=10,strategy='quantile')
  cal.extend(zip([state]*len(obs),[name]*len(obs),pred,obs))
pd.DataFrame(results,columns='task model n prevalence roc_auc AP pr_auc brier'.split()).to_csv('cv.csv',index=False)
pd.DataFrame(features,columns='task fold parameters genes'.split()).to_csv('selected.csv',index=False)
pd.DataFrame(cal,columns='task model predicted observed'.split()).to_csv('cal.csv',index=False)
pd.concat(oo).to_csv('oof.csv.gz',index=False)
