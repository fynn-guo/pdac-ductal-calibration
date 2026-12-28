x=readRDS("input/CPTAC_exp.rds")
p=read.csv("input/protein.csv")
print(head(p))
s=x$sampInfo
print(length(intersect(p$id,s$submitter_id)))
print(length(intersect(p$sample,s$samples)))
ix=which(s$sample_type=="Primary Tumor")
stopifnot(!anyDuplicated(s$submitter_id[ix]),!anyDuplicated(p[c("gene","id")]))
r=do.call(rbind,lapply(strsplit("SPP1 B2M CD74 IFI44L CXCL6 SLCO2A1 CXCL11 CXCL10 FOSL1"," ")[[1]],function(g){
 a=p[p$gene==g,]
 v=a$value[match(s$submitter_id[ix],a$id)]
 m=colMeans(x$ex[which(x$featInfo$SYMBOL==g),ix,drop=FALSE])
 z=if(sum(is.finite(v))>=10)cor.test(m,v,method="spearman",exact=FALSE) else list(estimate=NA,p.value=NA)
 data.frame(gene=g,n=sum(is.finite(v)),rho=z$estimate,p=z$p.value)
}))
r$q=p.adjust(r$p,"BH")
write.csv(r,"paired.csv",row.names=FALSE)
