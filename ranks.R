args=commandArgs(TRUE)
if(length(args)!=2)stop("Rscript ranks.R input_folder work_folder")
dest=normalizePath(args[2])
setwd(args[1])
co=readRDS(file.path(dest,"clinical.rds"))
mat=list()
for(k in c("TCGA","QCMG")){
 x=as.matrix(read.delim(paste0(k,".tsv.gz"),row.names=1,check.names=FALSE))
 id=co[[k]]$sampleId
 if(!all(id%in%colnames(x)))id=co[[k]]$patientId
 stopifnot(length(id)==nrow(co[[k]]),all(id%in%colnames(x)))
 mat[[k]]=x[,id,drop=FALSE]
}
for(k in c("GSE71729","GSE57495","CPTAC")){
 file=c(GSE71729="Moffitt_GEO_array",GSE57495="Chen_GEO_array",CPTAC="CPTAC_exp")[[k]]
 x=readRDS(paste0("input/",file,".rds"))
 s=x$sampInfo
 keep=if(k=="CPTAC") s$sample_type=="Primary Tumor" else s$specimen_type%in%c("Primary","primaryPDAC")
 ix=which(keep&is.finite(s$survivalA)&s$survivalA>0&s$censorA.0yes.1no%in%c("0","1"))
 id=switch(k,CPTAC=s$submitter_id,GSE71729=s$ptIndex,GSE57495=s$geo_accession)
 ind=ix[match(co[[k]]$patientId,id[ix])]
 stopifnot(!anyNA(ind))
 sym=as.character(x$featInfo$SYMBOL)
 use=!is.na(sym)&nzchar(sym)
 a=as.matrix(x$ex[use,ind,drop=FALSE])
 b=rowsum(a,sym[use],na.rm=TRUE)
 mat[[k]]=b/rowsum(is.finite(a)*1,sym[use])
}
common=Reduce(intersect,lapply(mat,rownames))
print(length(common))
for(k in names(mat)){
 x=mat[[k]][common,]
 print(c(k,nrow(x),sum(!is.finite(x))))
 colnames(x)=as.character(co[[k]]$patientId)
 write.csv(apply(x,2,rank),gzfile(file.path(dest,paste0(k,"_ranks.csv.gz"))))
}
