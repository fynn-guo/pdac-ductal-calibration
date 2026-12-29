args=commandArgs(TRUE)
dest=normalizePath(args[2])
setsdir=normalizePath("summary_results")
setwd(args[1])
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
sets <- read.csv(file.path(setsdir,"sets.csv"), stringsAsFactors = FALSE)
basal_genes <- sets$values[sets$ind == "Moffitt.Basal.25"]
class_genes <- sets$values[sets$ind == "Moffitt.Classical.25"]
pdac8_genes <- strsplit("SPP1 B2M CD74 IFI44L CXCL6 SLCO2A1 CXCL11 CXCL10", " ")[[1]]

score_mat <- function(mat, gset, linear = FALSE) {
  # mat: genes x samples
  avail <- intersect(gset, rownames(mat))
  sub <- mat[avail, , drop = FALSE]
  if (linear) {
    stopifnot(min(sub, na.rm = TRUE) >= 0)
    sub <- log2(1 + sub)
  }
  # Keep finite rows
  ok <- apply(sub, 1, function(r) all(is.finite(r)) && sd(r) > 0)
  sub <- sub[ok, , drop = FALSE]
  z_g <- t(scale(t(sub)))
  list(score = as.numeric(scale(colMeans(z_g))), n_genes = nrow(sub), genes = rownames(sub))
}


cov_rows <- list()

# Load expression matrices for all 5 cohorts aligned to exact clinical.rds patients
for (k in c("TCGA", "QCMG")) {
  d <- co[[k]]
  m <- read.table(gzfile(paste0(k, ".tsv.gz")), header = TRUE, sep = "\t", row.names = 1, check.names = FALSE)
  mat <- as.matrix(m)
  # Match columns to d$patientId or d$sampleId
  if (all(d$sampleId %in% colnames(mat))) {
    mat <- mat[, d$sampleId, drop = FALSE]
  } else if (all(d$patientId %in% colnames(mat))) {
    mat <- mat[, d$patientId, drop = FALSE]
  } else {
    stop(paste("Cannot align columns for", k))
  }
  # Note: bulk.py already wrote log2(1+RSEM) for TCGA.tsv.gz? Verify max value!
  is_lin <- max(mat, na.rm = TRUE) > 100
  sb <- score_mat(mat, basal_genes, linear = is_lin)
  sc <- score_mat(mat, class_genes, linear = is_lin)
  d$moffitt_basal_z <- sb$score
  d$moffitt_classical_z <- sc$score
  d$moffitt_diff_z <- as.numeric(scale(sb$score - sc$score))
  co[[k]] <- d
  cov_rows[[k]] <- data.frame(cohort = k, n = nrow(d), basal_genes = sb$n_genes, classical_genes = sc$n_genes, linear_detected = is_lin)
}

for (nm in names(c(GSE71729 = "Moffitt_GEO_array", GSE57495 = "Chen_GEO_array", CPTAC = "CPTAC_exp"))) {
  src <- c(GSE71729 = "Moffitt_GEO_array", GSE57495 = "Chen_GEO_array", CPTAC = "CPTAC_exp")[[nm]]
  x <- readRDS(paste0("input/", src, ".rds"))
  s <- x$sampInfo
  isC <- (src == "CPTAC_exp")
  ix <- if (isC) s$sample_type == "Primary Tumor" else s$specimen_type %in% c("Primary", "primaryPDAC")
  ix <- which(ix & is.finite(s$survivalA) & s$survivalA > 0 & s$censorA.0yes.1no %in% c("0", "1"))
  pids <- if (isC) s$submitter_id[ix] else if (src == "Moffitt_GEO_array") s$ptIndex[ix] else s$geo_accession[ix]
  d <- co[[nm]]
  ord <- match(d$patientId, pids)
  stopifnot(all(!is.na(ord)))
  ix_ord <- ix[ord]
  a <- as.matrix(x$ex[, ix_ord, drop = FALSE])
  syms <- as.character(x$featInfo$SYMBOL)
  agg_genes <- function(gset) {
    out <- list()
    for (g in gset) {
      w <- which(syms == g)
      if (length(w) > 0) out[[g]] <- colMeans(a[w, , drop = FALSE], na.rm = TRUE)
    }
    do.call(rbind, out)
  }
  mb <- agg_genes(basal_genes)
  mc <- agg_genes(class_genes)
  sb <- score_mat(mb, rownames(mb), linear = isC)
  sc <- score_mat(mc, rownames(mc), linear = isC)
  d$moffitt_basal_z <- sb$score
  d$moffitt_classical_z <- sc$score
  d$moffitt_diff_z <- as.numeric(scale(sb$score - sc$score))
  co[[nm]] <- d
  cov_rows[[nm]] <- data.frame(cohort = nm, n = nrow(d), basal_genes = sb$n_genes, classical_genes = sc$n_genes, linear_detected = isC)
}


for (k in names(co)) write.csv(co[[k]],file.path(dest,paste0("bayes_export_",k,".csv")),row.names=FALSE)
saveRDS(co,file.path(dest,"clinical.rds"))
