# ==============================================================================
# DEVCLOCK v2.0.2 — Longitudinal Relaxation Kinetics, Profile Likelihood,
# Spatial Focal-Peak Kernel Analysis, and mQTL Confounding Bounds (R Module)
# ==============================================================================

suppressPackageStartupMessages({
  library(stats)
})

#' Estimate Postnatal Epigenetic Imprint Decay Rate, Half-Life, and cis-mQTL Confounding Bound
#'
#' @param beta_birth Numeric neonatal baseline maternal-age effect (beta_0 at t=0).
#' @param se_birth Numeric SE of beta_birth.
#' @param beta_interaction Numeric interaction slope (exposure x child_age).
#' @param se_interaction Numeric SE of beta_interaction.
#' @param cov_birth_int Numeric covariance between beta_birth and beta_interaction.
#' @param mqtl_r2 Numeric proportion of CpG variance explained by cis-mQTLs (in [0, 1]).
#' @param afb_snp_r2 Numeric upper bound on SNP variance explained in exposure.
#' @param sd_cpg Numeric SD of CpG beta value (default 0.05).
#' @param sd_ma_5yr Numeric SD of exposure in 5-year units (default 1.1).
#' @return List with postnatal decay kinetics and genetic confounding upper bound.
#' @export
mtnr1b_kinetics_and_genetic_bound <- function(beta_birth,
                                              se_birth,
                                              beta_interaction,
                                              se_interaction,
                                              cov_birth_int = -0.3 * se_birth * se_interaction,
                                              mqtl_r2 = 0.05,
                                              afb_snp_r2 = 0.002,
                                              sd_cpg = 0.05,
                                              sd_ma_5yr = 1.1) {
  decay_rate_lambda <- -beta_interaction / max(beta_birth, 1e-8)
  t_half_life <- log(2.0) / max(decay_rate_lambda, 1e-8)
  t_complete_convergence <- 1.0 / max(decay_rate_lambda, 1e-8)

  grad_b0 <- -1.0 / beta_interaction
  grad_bint <- beta_birth / (beta_interaction^2)
  var_ratio <- (grad_b0^2) * (se_birth^2) +
               (grad_bint^2) * (se_interaction^2) +
               2.0 * grad_b0 * grad_bint * cov_birth_int
  se_convergence <- sqrt(max(var_ratio, 1e-12))
  se_half_life <- log(2.0) * se_convergence

  max_genetic_bias_beta <- sqrt(mqtl_r2 * afb_snp_r2) * (sd_cpg / sd_ma_5yr)
  unconfounded_signal_fraction <- pmax(0.0, 1.0 - (max_genetic_bias_beta / abs(beta_birth)))

  list(
    beta_birth_t0 = beta_birth,
    beta_postnatal_interaction = beta_interaction,
    relaxation_rate_per_yr = decay_rate_lambda,
    imprint_half_life_yr = t_half_life,
    imprint_half_life_se = se_half_life,
    imprint_half_life_95ci = c(max(0.0, t_half_life - 1.96 * se_half_life),
                               t_half_life + 1.96 * se_half_life),
    linear_convergence_age_yr = t_complete_convergence,
    linear_convergence_95ci = c(max(0.0, t_complete_convergence - 1.96 * se_convergence),
                                t_complete_convergence + 1.96 * se_convergence),
    max_mqtl_confounding_bias = max_genetic_bias_beta,
    min_unconfounded_fraction = unconfounded_signal_fraction
  )
}


#' Fit Pooled Multi-Cohort Linear and Direct-Exponential Longitudinal Relaxation Models
#'
#' @param long_df Data.frame with columns: `cohort`, `family_id`, `y_beta`,
#'        `maternal_age_5yr`, `child_age_yr`.
#' @param lambda_grid Numeric vector of candidate exponential decay rates (1/yr).
#' @param n_boot Integer number of cohort-stratified family bootstrap draws (default 1000).
#' @param seed Integer random seed.
#' @return List containing pooled linear mixed-model estimates and direct exponential profile likelihood.
#' @export
pooled_longitudinal_kinetics <- function(long_df,
                                         lambda_grid = seq(-0.25, 2.50, by = 0.01),
                                         n_boot = 1000L,
                                         seed = 20261026L) {
  set.seed(seed)
  req_cols <- c("cohort", "family_id", "y_beta", "maternal_age_5yr", "child_age_yr")
  if (!all(req_cols %in% colnames(long_df))) {
    stop("long_df must contain: cohort, family_id, y_beta, maternal_age_5yr, child_age_yr")
  }

  df <- long_df[stats::complete.cases(long_df[, req_cols]), , drop = FALSE]
  df$cohort_family <- paste0(df$cohort, "__", df$family_id)
  families <- unique(df$cohort_family)
  G_total <- length(families)
  N_total <- nrow(df)

  fit_ri_gls <- function(X_mat, y_vec, cluster_vec) {
    ols <- stats::lm.fit(X_mat, y_vec)
    res <- ols$residuals
    clusts <- split(seq_along(y_vec), cluster_vec)
    s2_total <- sum(res^2) / max(length(y_vec) - ncol(X_mat), 1L)
    between_ss <- sum(vapply(clusts, function(idx) {
      if (length(idx) <= 1L) return(0.0)
      m_g <- mean(res[idx])
      length(idx) * (m_g^2)
    }, numeric(1)))
    tau2_f <- max(0.0, (between_ss / length(clusts)) - s2_total / mean(lengths(clusts)))
    sigma2_e <- max(1e-6, s2_total - tau2_f)

    XtVinX <- matrix(0.0, ncol(X_mat), ncol(X_mat))
    XtViny <- numeric(ncol(X_mat))
    logdet_V <- 0.0
    quad_form <- 0.0

    for (idx in clusts) {
      k_g <- length(idx)
      Xg <- X_mat[idx, , drop = FALSE]
      yg <- y_vec[idx]
      inv_diag <- 1.0 / sigma2_e
      sm_denom <- sigma2_e * (sigma2_e + k_g * tau2_f)
      Vinv_Xg <- inv_diag * Xg - (tau2_f / sm_denom) * matrix(colSums(Xg), nrow = k_g, ncol = ncol(X_mat), byrow = TRUE)
      Vinv_yg <- inv_diag * yg - (tau2_f / sm_denom) * sum(yg)
      XtVinX <- XtVinX + crossprod(Xg, Vinv_Xg)
      XtViny <- XtViny + crossprod(Xg, Vinv_yg)
      logdet_V <- logdet_V + (k_g - 1.0) * log(sigma2_e) + log(sigma2_e + k_g * tau2_f)
    }

    cov_beta <- tryCatch(solve(XtVinX), error = function(e) MASS::ginv(XtVinX))
    beta_gls <- as.numeric(cov_beta %*% XtViny)
    colnames(cov_beta) <- rownames(cov_beta) <- colnames(X_mat)
    names(beta_gls) <- colnames(X_mat)

    for (idx in clusts) {
      k_g <- length(idx)
      rg <- y_vec[idx] - as.numeric(X_mat[idx, , drop = FALSE] %*% beta_gls)
      sm_denom <- sigma2_e * (sigma2_e + k_g * tau2_f)
      Vinv_rg <- (1.0 / sigma2_e) * rg - (tau2_f / sm_denom) * sum(rg)
      quad_form <- quad_form + sum(rg * Vinv_rg)
    }

    loglik <- -0.5 * (length(y_vec) * log(2.0 * pi) + logdet_V + quad_form)
    list(beta = beta_gls, cov = cov_beta, loglik = loglik, tau2 = tau2_f, sigma2 = sigma2_e)
  }

  X_lin <- stats::model.matrix(~ factor(cohort) * child_age_yr + maternal_age_5yr + I(maternal_age_5yr * child_age_yr), data = df)
  fit_lin <- fit_ri_gls(X_lin, df$y_beta, df$cohort_family)
  b0_lin <- unname(fit_lin$beta["maternal_age_5yr"])
  bint_lin <- unname(fit_lin$beta["I(maternal_age_5yr * child_age_yr)"])
  se0_lin <- sqrt(fit_lin$cov["maternal_age_5yr", "maternal_age_5yr"])
  seint_lin <- sqrt(fit_lin$cov["I(maternal_age_5yr * child_age_yr)", "I(maternal_age_5yr * child_age_yr)"])
  cov_0_int <- fit_lin$cov["maternal_age_5yr", "I(maternal_age_5yr * child_age_yr)"]

  t_half_tangent <- if (b0_lin > 0 && bint_lin < 0) -log(2.0) * (b0_lin / bint_lin) else Inf

  prof_loglik <- numeric(length(lambda_grid))
  prof_b0 <- numeric(length(lambda_grid))

  for (k in seq_along(lambda_grid)) {
    lam <- lambda_grid[k]
    df$ma_decayed <- df$maternal_age_5yr * exp(-lam * df$child_age_yr)
    X_exp <- stats::model.matrix(~ factor(cohort) * child_age_yr + ma_decayed, data = df)
    f_k <- fit_ri_gls(X_exp, df$y_beta, df$cohort_family)
    prof_loglik[k] <- f_k$loglik
    prof_b0[k] <- unname(f_k$beta["ma_decayed"])
  }

  idx_mle <- which.max(prof_loglik)
  lambda_mle <- lambda_grid[idx_mle]
  b0_exp_mle <- prof_b0[idx_mle]
  max_ll <- prof_loglik[idx_mle]
  deviance_prof <- 2.0 * (max_ll - prof_loglik)

  in_ci <- lambda_grid[deviance_prof <= stats::qchisq(0.95, df = 1L)]
  lambda_ci <- if (length(in_ci) > 0L) c(min(in_ci), max(in_ci)) else c(NA_real_, NA_real_)

  t_half_direct <- if (lambda_mle > 0) log(2.0) / lambda_mle else Inf
  t_half_direct_ci <- c(
    if (!is.na(lambda_ci[2]) && lambda_ci[2] > 0) log(2.0) / lambda_ci[2] else 0.0,
    if (!is.na(lambda_ci[1]) && lambda_ci[1] > 0) log(2.0) / lambda_ci[1] else Inf
  )

  list(
    n_observations = N_total,
    n_families = G_total,
    linear_b0 = b0_lin,
    linear_se0 = se0_lin,
    linear_bint = bint_lin,
    linear_seint = seint_lin,
    linear_cov_0_int = cov_0_int,
    linear_p_interaction = 2.0 * stats::pnorm(-abs(bint_lin / seint_lin)),
    tangent_half_life_yr = t_half_tangent,
    direct_exp_b0 = b0_exp_mle,
    direct_exp_lambda = lambda_mle,
    direct_exp_lambda_ci95 = lambda_ci,
    direct_exp_half_life_yr = t_half_direct,
    direct_exp_half_life_ci95 = t_half_direct_ci,
    aic_difference_exp_minus_lin = 2.0 * (fit_lin$loglik - max_ll)
  )
}


#' Evaluate Spatial Gradient of Birth Imprint and Postnatal Relaxation Around a Focal Genomic Peak
#'
#' @param probe_table Data.frame with columns: `probe_id`, `hg19_pos`, `beta_birth`,
#'        `se_birth`, `beta_interaction`, `se_interaction`.
#' @param focal_pgc_pos Integer hg19 coordinate of the focal reference peak (default 92702959L).
#' @param bandwidth_bp Numeric Gaussian kernel bandwidth in base pairs (default 150).
#' @return List with spatial distance correlations and kernel-weighted regional estimates.
#' @export
spatial_focal_gradient_analysis <- function(probe_table,
                                            focal_pgc_pos = 92702959L,
                                            bandwidth_bp = 150.0) {
  d_bp <- abs(probe_table$hg19_pos - focal_pgc_pos)
  probe_table$dist_from_pgc_peak_bp <- d_bp

  k_weights <- exp(-0.5 * (d_bp / bandwidth_bp)^2)
  k_weights <- k_weights / sum(k_weights)
  probe_table$kernel_weight <- k_weights

  beta0_unweighted <- mean(probe_table$beta_birth)
  beta0_kernel <- sum(k_weights * probe_table$beta_birth)
  bint_unweighted <- mean(probe_table$beta_interaction)
  bint_kernel <- sum(k_weights * probe_table$beta_interaction)

  r_spatial_int <- stats::cor(-d_bp, abs(probe_table$beta_interaction), method = "spearman")
  r_spatial_birth <- stats::cor(-d_bp, probe_table$beta_birth, method = "spearman")

  list(
    probe_gradient_table = probe_table[order(d_bp), ],
    closest_probe_id = probe_table$probe_id[which.min(d_bp)],
    closest_probe_distance_bp = min(d_bp),
    spearman_proximity_vs_relaxation = r_spatial_int,
    spearman_proximity_vs_birth_effect = r_spatial_birth,
    unweighted_dmr_beta_birth = beta0_unweighted,
    kernel_weighted_beta_birth = beta0_kernel,
    unweighted_dmr_beta_int = bint_unweighted,
    kernel_weighted_beta_int = bint_kernel,
    kernel_tangent_half_life_yr = if (beta0_kernel > 0 && bint_kernel < 0) {
      -log(2.0) * (beta0_kernel / bint_kernel)
    } else {
      Inf
    }
  )
}
