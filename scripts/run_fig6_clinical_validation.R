.libPaths(c("Rlib",.libPaths()))
library(survival)
library(rms)
set.seed(20261226)
genes=strsplit("SPP1 B2M CD74 IFI44L CXCL6 SLCO2A1 CXCL11 CXCL10"," ")[[1]]
score=function(x,linear){
 x=as.matrix(x)
 stopifnot(ncol(x)==8,all(is.finite(x)))
 if(linear){stopifnot(min(x)>=0);x=log2(1+x)}
 as.numeric(scale(rowMeans(scale(x))))
}
co=list()
for(k in c("TCGA","QCMG")){
 d=read.csv(paste0("out/",k,"_patient_master.csv"),na.strings=c("","NA"))
 a=read.csv(paste0("out/",k,"_expr_panel.csv"))
 d$z=score(a[match(d$sampleId,a$sampleId),genes],k=="TCGA")
 stopifnot(max(abs(d$z-d$PDAC8_z))<1e-6)
 d$stage=ifelse(d$stage %in% c("I","II"),"I/II",ifelse(d$stage %in% c("III","IV"),"III/IV",NA))
 d$grade=ifelse(d$grade %in% c("G1","G2"),"G1/2",ifelse(d$grade=="G3/4","G3/4",NA))
 co[[k]]=d
}
for(k in c(GSE71729="Moffitt_GEO_array",GSE57495="Chen_GEO_array",CPTAC="CPTAC_exp")){
 x=readRDS(paste0("input/",k,".rds"));s=x$sampInfo
 isC=k=="CPTAC_exp"
 stopifnot(all(colnames(x$ex)==if(isC)s$samples else s$geo_accession))
 ix=if(isC)s$sample_type=="Primary Tumor" else s$specimen_type %in% c("Primary","primaryPDAC")
 ix=which(ix & is.finite(s$survivalA)&s$survivalA>0 & s$censorA.0yes.1no %in% c("0","1"))
 a=as.matrix(x$ex)
 v=sapply(genes,function(g)colMeans(a[which(x$featInfo$SYMBOL==g),ix,drop=FALSE]))
 d=data.frame(patientId=if(isC)s$submitter_id[ix] else if(k=="Moffitt_GEO_array")s$ptIndex[ix] else s$geo_accession[ix],time_months=s$survivalA[ix]/30.4375,event=as.integer(as.character(s$censorA.0yes.1no[ix])),z=score(v,isC))
 if(isC){
  d$age=s$age_at_diagnosis[ix]/365.25
  d$sex=tools::toTitleCase(as.character(s$gender[ix]))
  j=s$ajcc_pathologic_stage[ix]
  d$stage=ifelse(grepl("^Stage (III|IV)",j),"III/IV",ifelse(grepl("^Stage I",j),"I/II",NA))
  d$grade=ifelse(s$tumor_grade[ix] %in% c("G1","G2"),"G1/2",ifelse(s$tumor_grade[ix] %in% c("G3","G4"),"G3/4",NA))
 } else if(k=="Moffitt_GEO_array"){
  d$sex=unname(c(F="Female",M="Male")[as.character(s$sex[ix])])
 } else d$stage=ifelse(grepl("^[12]",s$stage[ix]),"I/II",NA)
 stopifnot(!anyDuplicated(d$patientId))
 co[[if(isC)"CPTAC" else if(k=="Moffitt_GEO_array")"GSE71729" else "GSE57495"]]=d
}
saveRDS(co,"clinical.rds")
tab=list(); models=list()
fit=function(d,k,label,form){
 f=coxph(form,data=d,x=TRUE,singular.ok=FALSE)
 stopifnot(all(is.finite(coef(f))))
 s=summary(f);ci=s$conf.int["z",]
 data.frame(cohort=k,model=label,n=f$n,deaths=f$nevent,b=coef(f)["z"],se=s$coefficients["z",3],HR=ci[1],low=ci[3],high=ci[4],p=s$coefficients["z",5],PH=cox.zph(f)$table["z",3])
}
for(k in names(co)){
 d=co[[k]]
 tab[[k]]=do.call(rbind,lapply(c("age","sex","stage","grade","event"),function(j){
 if(!j%in%names(d))return(data.frame(cohort=k,N=nrow(d),variable=j,level="Unavailable",value=NA))
 v=d[[j]]
 if(j=="age")return(data.frame(cohort=k,N=nrow(d),variable=j,level="median [IQR]",value=sprintf("%.1f [%.1f, %.1f]",median(v,na.rm=T),quantile(v,.25,na.rm=T),quantile(v,.75,na.rm=T))))
 t=table(v,useNA="always")
 data.frame(cohort=k,N=nrow(d),variable=j,level=ifelse(is.na(names(t)),"Missing",names(t)),value=sprintf("%d (%.1f%%)",t,100*t/nrow(d)))
 }))
 models[[k]]=fit(d,k,"univariable",Surv(time_months,event)~z)
 if(k%in%c("TCGA","QCMG","CPTAC"))models[[paste0(k,"adj")]]=fit(d,k,"adjusted",Surv(time_months,event)~z+age+sex+stage+grade)
}
s=readRDS("input/TCGA_PAAD.rds")$sampInfo
d=merge(co$TCGA,s,by.x="patientId",by.y="Patient")
stopifnot(!anyDuplicated(d$patientId))
d=subset(d,Filter_by=="whitelist")
models$ductal=fit(subset(d,Histological.type.by.RHH=="Ductal adenocarcinoma"),"TCGA","ductal histology",Surv(time_months,event)~z)
models$review=fit(d,"TCGA","reviewed",Surv(time_months,event)~z)
models$pure=fit(subset(d,Purity.Class.high.or.low=="high"),"TCGA","high purity",Surv(time_months,event)~z)
models$sub=fit(d,"TCGA","subtype and purity",Surv(time_months,event)~z+Moffitt.Clusters+ABSOLUTE.Purity)
m=do.call(rbind,models)
write.csv(m,"cox.csv",row.names=FALSE)
write.csv(do.call(rbind,tab),"Table1.csv",row.names=FALSE)
r=metafor::rma(b,sei=se,data=subset(m,model=="univariable"),method="REML",test="knha")
write.csv(data.frame(HR=exp(r$b[1]),low=exp(r$ci.lb),high=exp(r$ci.ub),p=r$pval,I2=r$I2,tau2=r$tau2),"meta.csv",row.names=FALSE)
for(k in names(co)){
 d=co[[k]]
 perf=function(d){
 roc=timeROC::timeROC(T=d$time_months,delta=d$event,marker=d$z,cause=1,weighting="marginal",times=24,iid=FALSE)
 c(C=unname(concordance(Surv(time_months,event)~z,d,reverse=TRUE)$concordance),AUC24=unname(tail(roc$AUC,1)))
 }
 b=replicate(500,perf(d[sample.int(nrow(d),replace=TRUE),]))
 write.csv(cbind(est=perf(d),t(apply(b,1,quantile,c(.025,.975),na.rm=TRUE)),valid=rowSums(is.finite(b))),paste0(k,"_perf.csv"))
 units(d$time_months)="Month"
 f=cph(Surv(time_months,event)~z,data=d,x=TRUE,y=TRUE,surv=TRUE,time.inc=24)
 cal=calibrate(f,cmethod="KM",method="boot",u=24,m=floor(nrow(d)/3),B=500)
 write.csv(unclass(cal),paste0(k,"_cal.csv"))
 d$risk=1-as.numeric(survest(f,newdata=d,times=24)$surv)
 dc=dcurves::dca(Surv(time_months,event)~risk,data=d,time=24,thresholds=seq(0,.99,.01))
 write.csv(dc$dca,paste0(k,"_dca.csv"),row.names=FALSE)
 write.csv(d[,c("patientId","time_months","event","z","risk")],paste0(k,"_os.csv"),row.names=FALSE)
}
writeLines(capture.output(warnings()),"clinical_warnings.txt")
