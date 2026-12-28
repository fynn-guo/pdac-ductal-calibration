.libPaths(c("Rlib", .libPaths()))
library(survival)
library(rms)
library(metafor)
library(timeROC)
set.seed(20261227)

sets <- read.csv("sets.csv", stringsAsFactors = FALSE)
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

co <- readRDS("clinical.rds")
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

saveRDS(co, "clinical_with_moffitt.rds")
cov_df <- do.call(rbind, cov_rows)
write.csv(cov_df, "moffitt_gene_coverage.csv", row.names = FALSE)
print(cov_df)

# Fit Cox, C-index, 24m IPCW AUC for PDAC8, Moffitt_Basal, Moffitt_Diff, and Joint (PDAC8 + Moffitt_Basal)
bench_rows <- list()
joint_rows <- list()
for (k in names(co)) {
  d <- co[[k]]
  for (mname in c("PDAC8", "Moffitt_Basal", "Moffitt_Diff")) {
    col <- if (mname == "PDAC8") "z" else if (mname == "Moffitt_Basal") "moffitt_basal_z" else "moffitt_diff_z"
    d$marker <- d[[col]]
    f <- coxph(Surv(time_months, event) ~ marker, data = d)
    sm <- summary(f); ci <- sm$conf.int["marker", ]
    ph <- cox.zph(f)$table["marker", 3]
    perf_fn <- function(dd) {
      roc <- timeROC::timeROC(T = dd$time_months, delta = dd$event, marker = dd$marker, cause = 1, weighting = "marginal", times = 24, iid = FALSE)
      c(C = unname(concordance(Surv(time_months, event) ~ marker, dd, reverse = TRUE)$concordance),
        AUC24 = unname(tail(roc$AUC, 1)))
    }
    est <- perf_fn(d)
    boots <- replicate(500, perf_fn(d[sample.int(nrow(d), replace = TRUE), ]))
    qC <- quantile(boots["C", ], c(0.025, 0.975), na.rm = TRUE)
    qA <- quantile(boots["AUC24", ], c(0.025, 0.975), na.rm = TRUE)
    bench_rows[[length(bench_rows) + 1]] <- data.frame(
      cohort = k, marker = mname, n = f$n, deaths = f$nevent,
      b = unname(coef(f)["marker"]), se = sm$coefficients["marker", 3],
      HR = ci[1], low = ci[3], high = ci[4], p = sm$coefficients["marker", 5], PH = ph,
      C_est = est["C"], C_low = qC[1], C_high = qC[2],
      AUC24_est = est["AUC24"], AUC24_low = qA[1], AUC24_high = qA[2],
      rho_with_PDAC8 = suppressWarnings(cor(d$z, d$marker, method = "spearman"))
    )
  }
  # Joint incremental test: does PDAC8 add to Moffitt_Basal?
  f_base <- coxph(Surv(time_months, event) ~ moffitt_basal_z, data = d)
  f_joint <- coxph(Surv(time_months, event) ~ moffitt_basal_z + z, data = d)
  lrt <- anova(f_base, f_joint)
  sj <- summary(f_joint)
  c_base <- unname(concordance(f_base)$concordance)
  c_joint <- unname(concordance(f_joint)$concordance)
  joint_rows[[k]] <- data.frame(
    cohort = k, n = nrow(d), deaths = sum(d$event),
    HR_basal_joint = sj$conf.int["moffitt_basal_z", 1], p_basal_joint = sj$coefficients["moffitt_basal_z", 5],
    HR_PDAC8_joint = sj$conf.int["z", 1], p_PDAC8_joint = sj$coefficients["z", 5],
    LRT_p_add_PDAC8 = lrt[2, 4],
    C_basal = c_base, C_joint = c_joint, delta_C = c_joint - c_base
  )
}
bench_df <- do.call(rbind, bench_rows)
joint_df <- do.call(rbind, joint_rows)
write.csv(bench_df, "moffitt_benchmark_cohorts.csv", row.names = FALSE)
write.csv(joint_df, "moffitt_incremental_joint.csv", row.names = FALSE)

# REML Knapp-Hartung meta-analysis per marker
meta_rows <- list()
for (mname in c("PDAC8", "Moffitt_Basal", "Moffitt_Diff")) {
  sub <- subset(bench_df, marker == mname)
  r <- metafor::rma(b, sei = se, data = sub, method = "REML", test = "knha")
  meta_rows[[mname]] <- data.frame(
    marker = mname, HR = exp(r$b[1]), low = exp(r$ci.lb), high = exp(r$ci.ub),
    p = r$pval, I2 = r$I2, tau2 = r$tau2,
    mean_C = mean(sub$C_est), median_C = median(sub$C_est),
    mean_AUC24 = mean(sub$AUC24_est), n_sig_p05 = sum(sub$p < 0.05)
  )
}
meta_df <- do.call(rbind, meta_rows)
write.csv(meta_df, "moffitt_benchmark_meta.csv", row.names = FALSE)
print("=== 5-COHORT BENCHMARK META-ANALYSIS ===")
print(meta_df)
print("=== 5-COHORT BY COHORT (PDAC8 vs MOFFITT_BASAL) ===")
print(bench_df[bench_df$marker %in% c("PDAC8", "Moffitt_Basal"), c("cohort", "marker", "HR", "low", "high", "p", "C_est", "AUC24_est", "rho_with_PDAC8")])
print("=== JOINT INCREMENTAL (PDAC8 + MOFFITT_BASAL) ===")
print(joint_df)

# Fix rms calibration warning cleanly using continuous HARE calibration (cmethod='hare') for all 5 cohorts!
warn_log <- character()
withCallingHandlers({
  for (k in names(co)) {
    d <- co[[k]]
    units(d$time_months) <- "Month"
    dd <- datadist(d); options(datadist = "dd")
    for (mname in c("PDAC8", "Moffitt_Basal")) {
      d$score_tmp <- if (mname == "PDAC8") d$z else d$moffitt_basal_z
      f <- cph(Surv(time_months, event) ~ score_tmp, data = d, x = TRUE, y = TRUE, surv = TRUE, time.inc = 24)
      cal_hare <- calibrate(f, cmethod = "hare", method = "boot", u = 24, B = 500)
      out_df <- as.data.frame(unclass(cal_hare))
      write.csv(out_df, paste0(k, "_", mname, "_cal_hare.csv"), row.names = FALSE)
    }
  }
}, warning = function(w) {
  warn_log <<- c(warn_log, conditionMessage(w))
  invokeRestart("muffleWarning")
})
writeLines(if (length(warn_log)) warn_log else "NO_WARNINGS", "clinical_warnings_fixed.txt")
cat("CALIBRATION HARE WARNINGS COUNT:", length(warn_log), "\n")
