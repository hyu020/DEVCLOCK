# ==============================================================================
# DEVCLOCK v2.0.2 — Domain-Shift Calibration, Precision-Weighted Wild-t
# Bootstrap, and Cross-Stage Resetting Quotient (R Module)
# ==============================================================================

suppressPackageStartupMessages({
  library(stats)
})

#' Correct Proportional Domain-Shift Bias and Non-Linear Link Compression
#'
#' @param clock_pred Numeric vector of predicted clock age.
#' @param ref_age Numeric vector of reference chronological/gestational age.
#' @param exposure Numeric vector of primary exposure.
#' @param clock_type Character: "linear_ga" or "horvath_nonlinear".
#' @param adult_age_thresh Numeric threshold for Horvath log-linear transform (default 20).
#' @return A list with naive AA slope, conditional calibrated slope, and ILLS latent slope.
#' @export
domain_shift_calibration_analysis <- function(clock_pred,
                                              ref_age,
                                              exposure,
                                              clock_type = c("linear_ga", "horvath_nonlinear"),
                                              adult_age_thresh = 20.0) {
  clock_type <- match.arg(clock_type)

  cal_fit <- stats::lm(clock_pred ~ ref_age)
  alpha_0 <- unname(coef(cal_fit)[1])
  alpha_1 <- unname(coef(cal_fit)[2])
  prop_bias <- alpha_1 - 1.0

  aa_naive <- clock_pred - ref_age
  fit_naive <- summary(stats::lm(aa_naive ~ exposure))$coefficients["exposure", ]
  fit_cond <- summary(stats::lm(clock_pred ~ exposure + ref_age))$coefficients["exposure", ]

  ga_on_exp_slope <- unname(coef(stats::lm(ref_age ~ exposure))[2])
  analytical_naive_bias <- prop_bias * ga_on_exp_slope

  ills_fit <- NULL
  if (clock_type == "horvath_nonlinear") {
    eta_latent <- ifelse(
      clock_pred < 0,
      log(pmax((clock_pred + 1.0) / (adult_age_thresh + 1.0), 1e-6)),
      (clock_pred) / (adult_age_thresh + 1.0)
    )
    ills_fit <- summary(stats::lm(eta_latent ~ exposure + ref_age))$coefficients["exposure", ]
  }

  list(
    calibration_intercept = alpha_0,
    calibration_slope = alpha_1,
    proportional_bias = prop_bias,
    analytical_naive_aa_bias = analytical_naive_bias,
    empirical_naive_aa_bias = unname(fit_naive["Estimate"] - fit_cond["Estimate"]),
    naive_aa_estimate = unname(fit_naive["Estimate"]),
    naive_aa_se = unname(fit_naive["Std. Error"]),
    naive_aa_p = unname(fit_naive["Pr(>|t|)"]),
    calibrated_cond_estimate = unname(fit_cond["Estimate"]),
    calibrated_cond_se = unname(fit_cond["Std. Error"]),
    calibrated_cond_p = unname(fit_cond["Pr(>|t|)"]),
    ills_latent_result = ills_fit
  )
}


#' Precision-Weighted Cluster Wild-t Bootstrap Inference
#'
#' @param y Numeric vector of clock outcomes.
#' @param exposure Numeric vector of primary exposure.
#' @param covariates Optional numeric matrix/data.frame of adjustment variables.
#' @param sample_imputation_var Numeric vector of posterior imputation variances s_i^2.
#' @param cluster_id Optional vector of family/cluster identifiers.
#' @param B Integer number of bootstrap replicates (default 1999).
#' @param weight_type Character: "webb6" or "rademacher".
#' @param seed Integer random seed.
#' @return List with point estimate, precision-weighted SE, wild-t p-value, and 95% CI.
#' @export
precision_weighted_wild_t_boot <- function(y,
                                           exposure,
                                           covariates = NULL,
                                           sample_imputation_var = NULL,
                                           cluster_id = NULL,
                                           B = 1999L,
                                           weight_type = c("webb6", "rademacher"),
                                           seed = 20261026L) {
  weight_type <- match.arg(weight_type)
  set.seed(seed)

  n <- length(y)
  if (is.null(sample_imputation_var)) sample_imputation_var <- rep(0.0, n)
  if (is.null(cluster_id)) cluster_id <- seq_len(n)

  if (is.null(covariates)) {
    X <- cbind(Intercept = 1.0, exposure = exposure)
  } else {
    X <- as.matrix(cbind(Intercept = 1.0, exposure = exposure, covariates))
  }
  p <- ncol(X)
  j_exp <- 2L

  ols_fit <- stats::lm.fit(X, y)
  sigma_eps2 <- max(sum(ols_fit$residuals^2) / max(n - p, 1L) - mean(sample_imputation_var), 1e-6)

  prec_w <- 1.0 / (sigma_eps2 + pmax(sample_imputation_var, 0.0))
  prec_w <- prec_w / mean(prec_w)
  sqrt_w <- sqrt(prec_w)

  Xw <- X * sqrt_w
  yw <- y * sqrt_w
  XtX_inv <- solve(crossprod(Xw))
  beta_hat <- as.numeric(XtX_inv %*% crossprod(Xw, yw))
  resid_w <- yw - as.numeric(Xw %*% beta_hat)

  clusters <- unique(cluster_id)
  G <- length(clusters)
  clust_idx <- split(seq_len(n), cluster_id)

  compute_cr_se <- function(res_vec) {
    meat <- matrix(0.0, nrow = p, ncol = p)
    for (g_indices in clust_idx) {
      Xg <- Xw[g_indices, , drop = FALSE]
      ug <- res_vec[g_indices]
      score_g <- crossprod(Xg, ug)
      meat <- meat + tcrossprod(score_g)
    }
    dof_scale <- (G / max(G - 1.0, 1.0)) * ((n - 1.0) / max(n - p, 1.0))
    V_cr <- dof_scale * (XtX_inv %*% meat %*% XtX_inv)
    sqrt(max(V_cr[j_exp, j_exp], 1e-16))
  }

  X0w <- Xw[, -j_exp, drop = FALSE]
  beta_0 <- solve(crossprod(X0w), crossprod(X0w, yw))
  yhat_0w <- as.numeric(X0w %*% beta_0)
  resid_0w <- yw - yhat_0w

  h_diag <- rowSums((Xw %*% XtX_inv) * Xw)
  resid_0w_adj <- resid_0w / sqrt(pmax(1.0 - h_diag, 0.1))

  se_obs <- compute_cr_se(resid_w / sqrt(pmax(1.0 - h_diag, 0.1)))
  t_obs <- beta_hat[j_exp] / se_obs

  webb_vals <- c(-sqrt(1.5), -1.0, -sqrt(0.5), sqrt(0.5), 1.0, sqrt(1.5))
  t_boot <- numeric(B)

  for (b in seq_len(B)) {
    if (weight_type == "webb6") {
      v_g <- sample(webb_vals, size = G, replace = TRUE)
    } else {
      v_g <- sample(c(-1.0, 1.0), size = G, replace = TRUE)
    }
    names(v_g) <- as.character(clusters)
    v_i <- v_g[as.character(cluster_id)]

    u_star <- resid_0w_adj * v_i
    y_star <- yhat_0w + u_star

    beta_star <- as.numeric(XtX_inv %*% crossprod(Xw, y_star))
    resid_star <- (y_star - as.numeric(Xw %*% beta_star)) / sqrt(pmax(1.0 - h_diag, 0.1))
    se_star <- compute_cr_se(resid_star)
    t_boot[b] <- beta_star[j_exp] / se_star
  }

  p_wild <- (1.0 + sum(abs(t_boot) >= abs(t_obs))) / (B + 1.0)
  q_crit <- stats::quantile(abs(t_boot), probs = 0.95, names = FALSE)
  ci_low <- beta_hat[j_exp] - q_crit * se_obs
  ci_high <- beta_hat[j_exp] + q_crit * se_obs

  list(
    estimate = beta_hat[j_exp],
    se = se_obs,
    t_stat = t_obs,
    p_wild_t = p_wild,
    ci_95_low = ci_low,
    ci_95_high = ci_high,
    n_samples = n,
    n_clusters = G,
    mean_imputation_var = mean(sample_imputation_var)
  )
}


#' Quantify the Cross-Stage Epigenetic Resetting Quotient (CSRQ)
#'
#' @param stage_estimates Data.frame with columns: `stage`, `cohort`, `beta`, `se`, `n`.
#' @param rope_margin Equivalence margin Delta (default 0.15 SD per 5 yr).
#' @return Data.frame of stage-pooled meta-analysis results, CSRQ metrics, TOST p-values, and ROPE mass.
#' @export
cross_stage_resetting_quotient <- function(stage_estimates, rope_margin = 0.15) {
  stages <- unique(stage_estimates$stage)
  meta_list <- list()

  for (st in stages) {
    sub <- stage_estimates[stage_estimates$stage == st, , drop = FALSE]
    k <- nrow(sub)
    w_fe <- 1.0 / (sub$se^2)
    beta_fe <- sum(w_fe * sub$beta) / sum(w_fe)

    if (k > 1L) {
      Q <- sum(w_fe * (sub$beta - beta_fe)^2)
      c_val <- sum(w_fe) - sum(w_fe^2) / sum(w_fe)
      tau2 <- max(0.0, (Q - (k - 1.0)) / max(c_val, 1e-12))
      w_re <- 1.0 / (sub$se^2 + tau2)
      beta_re <- sum(w_re * sub$beta) / sum(w_re)
      se_re_classic <- sqrt(1.0 / sum(w_re))
      q_hksj <- sum(w_re * (sub$beta - beta_re)^2) / (k - 1.0)
      se_re <- se_re_classic * sqrt(max(1.0, q_hksj))
      df_t <- k - 1L
      p_diff <- 2.0 * stats::pt(-abs(beta_re / se_re), df = df_t)
      t_upper <- (beta_re - rope_margin) / se_re
      t_lower <- (beta_re + rope_margin) / se_re
      p_tost <- max(stats::pt(t_upper, df = df_t, lower.tail = TRUE),
                    stats::pt(t_lower, df = df_t, lower.tail = FALSE))
    } else {
      tau2 <- 0.0
      beta_re <- sub$beta[1]
      se_re <- sub$se[1]
      df_t <- max(sub$n[1] - 2L, 1L)
      p_diff <- 2.0 * stats::pt(-abs(beta_re / se_re), df = df_t)
      p_tost <- max(stats::pt((beta_re - rope_margin) / se_re, df = df_t, lower.tail = TRUE),
                    stats::pt((beta_re + rope_margin) / se_re, df = df_t, lower.tail = FALSE))
    }

    grid_theta <- seq(-1.5, 1.5, length.out = 2001)
    prior_dens <- stats::dcauchy(grid_theta, location = 0.0, scale = 0.354)
    lik_dens <- stats::dnorm(grid_theta, mean = beta_re, sd = se_re)
    post_unnorm <- prior_dens * lik_dens
    post_prob <- post_unnorm / sum(post_unnorm)
    rope_prob <- sum(post_prob[abs(grid_theta) <= rope_margin])

    meta_list[[st]] <- data.frame(
      stage = st,
      k_cohorts = k,
      total_n = sum(sub$n),
      pooled_beta = beta_re,
      pooled_se = se_re,
      tau2 = tau2,
      p_difference = p_diff,
      p_tost_equivalence = p_tost,
      bayesian_rope_prob = rope_prob,
      stringsAsFactors = FALSE
    )
  }

  res_df <- do.call(rbind, meta_list)
  rownames(res_df) <- NULL

  if ("Stage0_Maternal" %in% res_df$stage) {
    beta_mat <- res_df$pooled_beta[res_df$stage == "Stage0_Maternal"]
    res_df$csrq_resetting_efficiency <- pmax(0.0, 1.0 - abs(res_df$pooled_beta) / max(abs(beta_mat), 1e-6))
  } else {
    res_df$csrq_resetting_efficiency <- NA_real_
  }

  res_df
}


#' Decompose Meta-Analytic Precision and Effect Shifts Across Sample Track and Scoring Method
#'
#' @param cohort_stats Data.frame with columns: `track_method_id`, `beta`, `se`, `n`.
#' @param equiv_margin Numeric equivalence margin Delta (default 0.20 SD).
#' @return Data.frame comparing cells of the factorial decomposition.
#' @export
decompose_expansion_vs_method <- function(cohort_stats, equiv_margin = 0.20) {
  run_reml_hksj <- function(df_sub, label) {
    k <- nrow(df_sub)
    w_fe <- 1.0 / (df_sub$se^2)
    b_fe <- sum(w_fe * df_sub$beta) / sum(w_fe)
    Q <- sum(w_fe * (df_sub$beta - b_fe)^2)
    c_val <- sum(w_fe) - sum(w_fe^2) / sum(w_fe)
    tau2 <- if (k > 1L) max(0.0, (Q - (k - 1.0)) / max(c_val, 1e-12)) else 0.0
    w_re <- 1.0 / (df_sub$se^2 + tau2)
    b_re <- sum(w_re * df_sub$beta) / sum(w_re)
    se_re <- sqrt(1.0 / sum(w_re))
    if (k > 1L) {
      q_hksj <- sum(w_re * (df_sub$beta - b_re)^2) / (k - 1.0)
      se_re <- se_re * sqrt(max(1.0, q_hksj))
    }
    df_t <- max(k - 1L, 1L)
    t_crit <- stats::qt(0.975, df = df_t)
    p_diff <- 2.0 * stats::pt(-abs(b_re / se_re), df = df_t)
    p_tost <- max(
      stats::pt((b_re - equiv_margin) / se_re, df = df_t, lower.tail = TRUE),
      stats::pt((b_re + equiv_margin) / se_re, df = df_t, lower.tail = FALSE)
    )
    data.frame(
      cell_label = label,
      k_cohorts = k,
      total_n = sum(df_sub$n),
      pooled_beta = b_re,
      pooled_se = se_re,
      ci95_low = b_re - t_crit * se_re,
      ci95_high = b_re + t_crit * se_re,
      ci_width = 2.0 * t_crit * se_re,
      p_diff = p_diff,
      p_tost_unadj = p_tost,
      stringsAsFactors = FALSE
    )
  }

  cells <- unique(cohort_stats$track_method_id)
  do.call(rbind, lapply(cells, function(cid) {
    sub <- cohort_stats[cohort_stats$track_method_id == cid, , drop = FALSE]
    run_reml_hksj(sub, cid)
  }))
}
