#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(survival)
  library(jsonlite)
})

`%||%` <- function(x, y) if (is.null(x) || length(x) == 0) y else x

args <- commandArgs(FALSE)
script_arg <- sub("^--file=", "", args[grep("^--file=", args)[1]] %||% "")
out_arg <- sub("^--outdir=", "", args[grep("^--outdir=", args)[1]] %||% "")
if (nzchar(out_arg)) {
  base_dir <- normalizePath(out_arg, mustWork = FALSE)
} else if (nzchar(script_arg)) {
  base_dir <- normalizePath(file.path(dirname(script_arg), "..", "..", "03_results", "clinical_validation"), mustWork = FALSE)
} else {
  base_dir <- normalizePath(file.path(getwd(), "03_results", "clinical_validation"), mustWork = FALSE)
}
data_dir <- file.path(base_dir, "data")
table_dir <- file.path(base_dir, "tables")
dir.create(data_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(table_dir, recursive = TRUE, showWarnings = FALSE)

genes <- c("SPP1", "B2M", "CD74", "IFI44L", "CXCL6", "SLCO2A1", "CXCL11", "CXCL10")
entrez <- c(SPP1 = 6696, B2M = 567, CD74 = 972, IFI44L = 10964, CXCL6 = 6372,
            SLCO2A1 = 6578, CXCL11 = 6373, CXCL10 = 3627)

theme_cols <- c(score = "#C3423F", clinical = "#235789", combined = "#2F8F5B", stage = "#6D597A")

cbio_get <- function(path) {
  url <- paste0("https://www.cbioportal.org/api/", path)
  fromJSON(url, simplifyDataFrame = TRUE)
}

cbio_post <- function(path, body) {
  url <- paste0("https://www.cbioportal.org/api/", path)
  tmp <- tempfile(fileext = ".json")
  writeLines(toJSON(body, auto_unbox = TRUE), tmp)
  on.exit(unlink(tmp), add = TRUE)
  txt <- system2("curl", c("-s", "-X", "POST", url, "-H", "Content-Type:application/json", "--data-binary", paste0("@", tmp)), stdout = TRUE)
  if (length(txt) == 0) return(data.frame())
  fromJSON(paste(txt, collapse = "\n"), simplifyDataFrame = TRUE)
}

clean_stage <- function(x) {
  y <- toupper(trimws(as.character(x)))
  y <- gsub("STAGE ", "", y)
  y <- gsub("[ABC]$", "", y)
  y[grepl("^IV", y)] <- "IV"
  y[grepl("^III", y)] <- "III"
  y[grepl("^II", y)] <- "II"
  y[grepl("^I$", y)] <- "I"
  y[y %in% c("", "NA", "NAN", "UNKNOWN")] <- NA
  factor(y, levels = c("I", "II", "III", "IV"))
}

read_tcga_cbio <- function() {
  expr <- cbio_expr("paad_tcga_pan_can_atlas_2018", "paad_tcga_pan_can_atlas_2018_rna_seq_v2_mrna",
                    "paad_tcga_pan_can_atlas_2018_rna_seq_v2_mrna")
  pclin <- cbio_clinical("paad_tcga_pan_can_atlas_2018", "PATIENT")
  names(pclin) <- sub("^value\\.", "", names(pclin))
  sclin <- cbio_clinical("paad_tcga_pan_can_atlas_2018", "SAMPLE")
  names(sclin) <- sub("^value\\.", "", names(sclin))
  m <- merge(expr, pclin, by = "patientId", all.x = TRUE)
  if (nrow(sclin) > 0 && "sampleId" %in% names(sclin)) m <- merge(m, sclin, by = "sampleId", all.x = TRUE)
  m <- m[!duplicated(m$patientId), ]
  m$time_months <- suppressWarnings(as.numeric(m$OS_MONTHS))
  status <- toupper(m$OS_STATUS)
  m$event <- ifelse(grepl("DECEASED|DEAD|1:", status), 1, ifelse(grepl("LIVING|ALIVE|0:", status), 0, NA))
  m$age <- suppressWarnings(as.numeric(m$AGE))
  m$sex <- factor(m$SEX)
  m$stage <- clean_stage(m$AJCC_PATHOLOGIC_TUMOR_STAGE)
  grade_col <- intersect(c("GRADE", "TUMOR_GRADE"), names(m))[1]
  m$grade <- if (!is.na(grade_col)) clean_grade(m[[grade_col]]) else factor(NA)
  therapy_raw <- paste(m$HISTORY_NEOADJUVANT_TRTYN, m$RADIATION_THERAPY, sep = ";")
  m$therapy <- factor(ifelse(grepl("YES", therapy_raw, ignore.case = TRUE), "Any recorded", "None/unknown"))
  m$dataset <- "TCGA-PAAD PanCancer Atlas"
  m <- m[!is.na(m$time_months) & m$time_months > 0 & !is.na(m$event) & !is.na(m$PDAC8_score), ]
  m
}

clean_grade <- function(x) {
  y <- toupper(trimws(as.character(x)))
  y <- gsub("G", "", y)
  y <- ifelse(grepl("1", y), "G1", ifelse(grepl("2", y), "G2", ifelse(grepl("3|4", y), "G3/4", NA)))
  factor(y, levels = c("G1", "G2", "G3/4"))
}

cbio_expr <- function(study, profile, sample_list) {
  x <- cbio_post(paste0("molecular-profiles/", profile, "/molecular-data/fetch?projection=DETAILED"),
                 list(entrezGeneIds = as.integer(entrez), sampleListId = sample_list))
  if (!is.data.frame(x) || nrow(x) == 0) stop("No expression returned for ", study)
  x$gene_symbol <- if (is.data.frame(x$gene) && "hugoGeneSymbol" %in% names(x$gene)) {
    x$gene$hugoGeneSymbol
  } else {
    vapply(x$gene, function(g) g$hugoGeneSymbol %||% NA_character_, character(1))
  }
  wide <- reshape(x[, c("sampleId", "patientId", "gene_symbol", "value")],
                  idvar = c("sampleId", "patientId"), timevar = "gene_symbol", direction = "wide")
  names(wide) <- sub("^value\\.", "", names(wide))
  missing <- setdiff(genes, names(wide))
  if (length(missing) > 0) stop("Missing cBio genes for ", study, ": ", paste(missing, collapse = ", "))
  mat <- as.matrix(wide[, genes, drop = FALSE])
  storage.mode(mat) <- "numeric"
  wide$PDAC8_score <- as.numeric(rowMeans(scale(mat), na.rm = TRUE))
  wide
}

cbio_clinical <- function(study, type = "PATIENT") {
  cache <- file.path(data_dir, paste0(study, "_", tolower(type), "_clinical.json"))
  if (!file.exists(cache)) {
    url <- paste0("https://www.cbioportal.org/api/studies/", study, "/clinical-data?clinicalDataType=", type, "&projection=SUMMARY")
    txt <- system2("curl", c("-s", url), stdout = TRUE)
    writeLines(txt, cache)
  }
  x <- fromJSON(cache, simplifyDataFrame = TRUE)
  if (nrow(x) == 0) return(data.frame())
  idcol <- if ("patientId" %in% names(x)) "patientId" else "sampleId"
  reshape(x[, c(idcol, "clinicalAttributeId", "value")], idvar = idcol,
          timevar = "clinicalAttributeId", direction = "wide")
}

read_qcmg_cbio <- function() {
  expr <- cbio_expr("paad_qcmg_uq_2016", "paad_qcmg_uq_2016_rna_seq_mrna", "paad_qcmg_uq_2016_rna_seq_v2_mrna")
  pclin <- cbio_clinical("paad_qcmg_uq_2016", "PATIENT")
  names(pclin) <- sub("^value\\.", "", names(pclin))
  sclin <- cbio_clinical("paad_qcmg_uq_2016", "SAMPLE")
  names(sclin) <- sub("^value\\.", "", names(sclin))
  m <- merge(expr, pclin, by = "patientId", all.x = TRUE)
  if (nrow(sclin) > 0 && "sampleId" %in% names(sclin)) m <- merge(m, sclin, by = "sampleId", all.x = TRUE)
  m$time_months <- suppressWarnings(as.numeric(m$DAYS_TO_LAST_FOLLOWUP)) / 30.4375
  status <- toupper(m$STATUS)
  m$event <- ifelse(status %in% c("DOD", "DOC", "DECEASED - OF UNKNOWN CAUSE"), 1,
                    ifelse(status %in% c("NED", "AWD", "ALIVE - DISEASE STATUS UNKNOWN", "LOST TO FOLLOW UP"), 0, NA))
  m$age <- suppressWarnings(as.numeric(m$AGE))
  m$sex <- factor(m$SEX)
  m$stage <- clean_stage(m$AJCC_PATHOLOGIC_TUMOR_STAGE)
  grade_col <- intersect(c("TUMOR_GRADE", "GRADE"), names(m))[1]
  m$grade <- if (!is.na(grade_col)) clean_grade(m[[grade_col]]) else factor(NA)
  m$therapy <- factor("Unavailable")
  m$dataset <- "QCMG/ICGC RNA-seq"
  m <- m[!is.na(m$time_months) & m$time_months > 0 & !is.na(m$event) & !is.na(m$PDAC8_score), ]
  m
}

fit_models <- function(d) {
  d$score_z <- as.numeric(scale(d$PDAC8_score))
  vars <- c("age", "sex", "stage", "grade", "therapy")
  vars <- vars[vapply(vars, function(v) sum(!is.na(d[[v]])) >= 20 && length(unique(na.omit(d[[v]]))) > 1, logical(1))]
  f_score <- as.formula("Surv(time_months, event) ~ score_z")
  f_stage <- if ("stage" %in% vars) as.formula("Surv(time_months, event) ~ stage") else f_score
  f_clin <- as.formula(paste("Surv(time_months, event) ~", paste(vars, collapse = " + ")))
  f_comb <- as.formula(paste("Surv(time_months, event) ~ score_z +", paste(vars, collapse = " + ")))
  list(score = coxph(f_score, data = d, x = TRUE),
       stage = coxph(f_stage, data = d, x = TRUE),
       clinical = coxph(f_clin, data = d, x = TRUE),
       combined = coxph(f_comb, data = d, x = TRUE),
       covariates = vars)
}

cox_table <- function(fit, model_name) {
  s <- summary(fit)
  data.frame(model = model_name, term = rownames(s$coef),
             HR = s$coef[, "exp(coef)"],
             CI_low = s$conf.int[, "lower .95"], CI_high = s$conf.int[, "upper .95"],
             P = s$coef[, "Pr(>|z|)"], row.names = NULL, check.names = FALSE)
}

cindex_one <- function(fit) {
  sc <- predict(fit, type = "lp")
  y <- model.response(model.frame(fit))
  1 - survival::concordance(y ~ sc)$concordance
}

km_plot <- function(d, path) {
  d$risk_group <- ifelse(d$PDAC8_score >= median(d$PDAC8_score, na.rm = TRUE), "High PDAC8", "Low PDAC8")
  fit <- survfit(Surv(time_months, event) ~ risk_group, data = d)
  lr <- survdiff(Surv(time_months, event) ~ risk_group, data = d)
  p <- 1 - pchisq(lr$chisq, length(lr$n) - 1)
  pdf(path, width = 5.2, height = 4.3)
  plot(fit, col = c(theme_cols[["score"]], "#444444"), lwd = 2, xlab = "Overall survival (months)",
       ylab = "Survival probability", mark.time = TRUE, conf.int = FALSE)
  legend("topright", legend = names(fit$strata), col = c(theme_cols[["score"]], "#444444"), lwd = 2, bty = "n")
  text(max(d$time_months, na.rm = TRUE) * 0.05, 0.14, sprintf("Log-rank P = %.3g", p), adj = 0)
  title(unique(d$dataset))
  dev.off()
}

roc_at_time <- function(time, event, marker, t0) {
  keep <- !is.na(time) & !is.na(event) & !is.na(marker) & (time >= t0 | event == 1)
  time <- time[keep]; event <- event[keep]; marker <- marker[keep]
  y <- ifelse(event == 1 & time <= t0, 1, 0)
  if (length(unique(y)) < 2) return(list(fpr = NA, tpr = NA, auc = NA, n = length(y)))
  ord <- order(marker, decreasing = TRUE)
  y <- y[ord]
  tp <- cumsum(y == 1); fp <- cumsum(y == 0)
  tpr <- c(0, tp / sum(y == 1), 1)
  fpr <- c(0, fp / sum(y == 0), 1)
  auc <- sum(diff(fpr) * (head(tpr, -1) + tail(tpr, -1)) / 2)
  list(fpr = fpr, tpr = tpr, auc = auc, n = length(y))
}

roc_plot <- function(d, fits, path, t0 = 24) {
  pdf(path, width = 5.2, height = 4.3)
  plot(0, 0, type = "n", xlim = c(0, 1), ylim = c(0, 1), xlab = "1 - specificity", ylab = "Sensitivity",
       main = paste0(unique(d$dataset), ": ", t0, "-month ROC"))
  abline(0, 1, lty = 2, col = "grey70")
  labs <- c()
  lab_cols <- c()
  for (nm in names(fits)) {
    mk <- predict(fits[[nm]], type = "lp")
    ysurv <- model.response(model.frame(fits[[nm]]))
    r <- roc_at_time(ysurv[, "time"], ysurv[, "status"], mk, t0)
    if (!is.na(r$auc)) {
      lines(r$fpr, r$tpr, lwd = 2, col = theme_cols[[nm]] %||% "black")
      labs <- c(labs, sprintf("%s AUC=%.3f", nm, r$auc))
      lab_cols <- c(lab_cols, theme_cols[[nm]] %||% "black")
    }
  }
  if (length(labs) > 0) {
    legend("bottomright", legend = labs, lwd = 2, col = lab_cols, bty = "n", cex = 0.85)
  } else {
    text(0.5, 0.5, "Insufficient evaluable cases at this time point")
  }
  dev.off()
}

calibration_plot <- function(d, fit, path, t0 = 24) {
  sf <- survfit(fit)
  base_surv <- summary(sf, times = t0, extend = TRUE)$surv
  lp <- predict(fit, type = "lp")
  pred_risk <- 1 - base_surv ^ exp(lp)
  ysurv <- model.response(model.frame(fit))
  dat <- data.frame(time = ysurv[, "time"], event = ysurv[, "status"], pred = pred_risk)
  dat$bin <- cut(dat$pred, breaks = quantile(dat$pred, probs = seq(0, 1, length.out = 5), na.rm = TRUE),
                 include.lowest = TRUE, labels = FALSE)
  obs <- do.call(rbind, lapply(split(dat, dat$bin), function(z) {
    km <- survfit(Surv(time, event) ~ 1, data = z)
    s <- summary(km, times = t0, extend = TRUE)$surv
    data.frame(pred = mean(z$pred, na.rm = TRUE), observed = 1 - s, n = nrow(z))
  }))
  pdf(path, width = 4.6, height = 4.3)
  plot(obs$pred, obs$observed, pch = 19, cex = 1.2, col = theme_cols[["combined"]],
       xlim = c(0, max(obs$pred, obs$observed, na.rm = TRUE) * 1.1),
       ylim = c(0, max(obs$pred, obs$observed, na.rm = TRUE) * 1.1),
       xlab = paste0("Predicted ", t0, "-month mortality"),
       ylab = paste0("Observed ", t0, "-month mortality"),
       main = paste0(unique(d$dataset), ": calibration"))
  abline(0, 1, lty = 2, col = "grey60")
  text(obs$pred, obs$observed, labels = paste0("n=", obs$n), pos = 3, cex = 0.75)
  dev.off()
}

dca_plot <- function(d, fits, path, t0 = 24) {
  risks <- lapply(fits, function(fit) {
    sf <- survfit(fit)
    base_surv <- summary(sf, times = t0, extend = TRUE)$surv
    1 - base_surv ^ exp(predict(fit, type = "lp"))
  })
  thresholds <- seq(0.05, 0.6, by = 0.01)
  pdf(path, width = 5.2, height = 4.3)
  dataset_label <- if (grepl("TCGA", unique(d$dataset))) "TCGA-PAAD" else "QCMG/ICGC"
  plot(thresholds, rep(NA, length(thresholds)), type = "n", ylim = c(-0.05, 0.35),
       xlab = "Threshold probability", ylab = "Net benefit",
       main = paste0(dataset_label, ": ", t0, "-month DCA"))
  abline(h = 0, col = "grey60", lty = 2)
  y0surv <- model.response(model.frame(fits[[length(fits)]]))
  y0 <- ifelse(y0surv[, "status"] == 1 & y0surv[, "time"] <= t0, 1, ifelse(y0surv[, "time"] >= t0, 0, NA))
  keep <- !is.na(y0)
  prev <- mean(y0[keep] == 1)
  lines(thresholds, prev - (1 - prev) * thresholds / (1 - thresholds), col = "grey40", lwd = 1.5, lty = 3)
  labs <- c("Treat all")
  cols <- c("grey40")
  for (nm in names(risks)) {
    ysurv <- model.response(model.frame(fits[[nm]]))
    y <- ifelse(ysurv[, "status"] == 1 & ysurv[, "time"] <= t0, 1, ifelse(ysurv[, "time"] >= t0, 0, NA))
    keep <- !is.na(y)
    r <- risks[[nm]][keep]
    nb <- sapply(thresholds, function(pt) {
      pred <- r >= pt
      tp <- sum(pred & y[keep] == 1) / length(y[keep])
      fp <- sum(pred & y[keep] == 0) / length(y[keep])
      tp - fp * pt / (1 - pt)
    })
    lines(thresholds, nb, col = theme_cols[[nm]] %||% "black", lwd = 2)
    labs <- c(labs, nm); cols <- c(cols, theme_cols[[nm]] %||% "black")
  }
  legend("topright", legend = labs, col = cols, lwd = c(1.5, rep(2, length(fits))), lty = c(3, rep(1, length(fits))), bty = "n", cex = 0.85)
  dev.off()
}

run_dataset <- function(d, prefix) {
  write.csv(d, file.path(table_dir, paste0(prefix, "_analysis_dataset.csv")), row.names = FALSE)
  fits <- fit_models(d)
  tbl <- do.call(rbind, Map(cox_table, fits[c("score", "stage", "clinical", "combined")], names(fits[c("score", "stage", "clinical", "combined")])))
  write.csv(tbl, file.path(table_dir, paste0(prefix, "_cox_models.csv")), row.names = FALSE)
  cidx <- data.frame(model = names(fits[c("score", "stage", "clinical", "combined")]),
                     C_index = vapply(fits[c("score", "stage", "clinical", "combined")], cindex_one, numeric(1)))
  write.csv(cidx, file.path(table_dir, paste0(prefix, "_cindex.csv")), row.names = FALSE)
  km_plot(d, file.path(base_dir, paste0(prefix, "_KM_PDAC8_score.pdf")))
  roc_plot(d, fits[c("score", "stage", "clinical", "combined")], file.path(base_dir, paste0(prefix, "_timeROC_24m.pdf")), 24)
  calibration_plot(d, fits$combined, file.path(base_dir, paste0(prefix, "_calibration_24m_combined.pdf")), 24)
  dca_plot(d, fits[c("score", "stage", "clinical", "combined")], file.path(base_dir, paste0(prefix, "_DCA_24m.pdf")), 24)
  list(fits = fits, cox = tbl, cindex = cidx, n = nrow(d), events = sum(d$event == 1, na.rm = TRUE),
       covariates = fits$covariates)
}

tcga <- read_tcga_cbio()
qcmg <- read_qcmg_cbio()
res_tcga <- run_dataset(tcga, "Fig6_TCGA")
res_qcmg <- run_dataset(qcmg, "Fig6_QCMG")

summary <- rbind(
  data.frame(dataset = "TCGA-PAAD", n = res_tcga$n, events = res_tcga$events,
             covariates = paste(res_tcga$covariates, collapse = ";")),
  data.frame(dataset = "QCMG/ICGC RNA-seq", n = res_qcmg$n, events = res_qcmg$events,
             covariates = paste(res_qcmg$covariates, collapse = ";"))
)
write.csv(summary, file.path(table_dir, "Fig6_dataset_summary.csv"), row.names = FALSE)

sink(file.path(base_dir, "Fig6_README_results.txt"))
cat("PDAC8 clinical validation run\n")
cat("Generated:", format(Sys.time()), "\n\n")
cat("Score definition: mean of per-gene z-scored expression for SPP1, B2M, CD74, IFI44L, CXCL6, SLCO2A1, CXCL11, CXCL10.\n")
cat("This is a reproducible 8-gene score because the manuscript did not provide a deployable Random Forest probability formula for external bulk cohorts.\n\n")
print(summary)
cat("\nTCGA Cox models:\n")
print(res_tcga$cox)
cat("\nTCGA C-index:\n")
print(res_tcga$cindex)
cat("\nQCMG Cox models:\n")
print(res_qcmg$cox)
cat("\nQCMG C-index:\n")
print(res_qcmg$cindex)
sink()

message("Done. Outputs saved to: ", base_dir)
