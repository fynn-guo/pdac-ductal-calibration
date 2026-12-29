# Cohort-specific Cox summaries. Paired contrasts are optional in the revised analysis.
suppressPackageStartupMessages(library(survival))
args=commandArgs(TRUE)
co=readRDS(file.path(args[1],"clinical.rds"))
res=list()
for(k in names(co)){
 d=co[[k]]
 getb=function(x){
  model=coxph(Surv(d$time_months,d$event)~x,ties="efron")
  c(unname(coef(model)),sqrt(vcov(model)[1,1]))
 }
 a=getb(d$z)
 b=getb(d$moffitt_basal_z)
 res[[k]]=data.frame(cohort=k,n=nrow(d),deaths=sum(d$event),beta_PDAC8=a[1],se_PDAC8=a[2],beta_Moffitt=b[1],se_Moffitt=b[2])
}
tab=do.call(rbind,res)
original=read.csv("summary_results/bayes_layer2_cohort_inputs.csv")
stopifnot(all(tab$cohort==original$cohort),max(abs(tab[,-1]-original[,2:7]))<1e-6)
write.csv(tab,file.path(args[1],"verified_cohort_estimates.csv"),row.names=FALSE)
