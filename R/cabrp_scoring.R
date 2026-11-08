# ==============================================================================
# DEVCLOCK v2.0.2 — Covariance-Anchored Bayesian Ridge Projection (CABRP),
# Conformal Interval Calibration, and Exposure-Slope Identifiability (R Module)
# ==============================================================================

suppressPackageStartupMessages({
  library(stats)
})

#' Compute Epigenetic Clock Scores via Mean-Centered Covariance-Anchored Bayesian
#' Ridge Projection (CABRP) and Compare Against Direct Weight Rescaling (DWR)
#'
#' @param beta_mat Numeric matrix (probes x samples) of methylation beta values (with NAs).
#' @param weights Named numeric vector of clock CpG weights (excluding intercept).
#' @param intercept Numeric scalar clock intercept w_0.
#' @param ref_mean Optional named numeric vector of reference probe means.
#' @param ref_cov Optional numeric covariance matrix among clock probes.
#' @param ridge_lambda Numeric shrinkage intensity in [0, 1] (default 0.15).
#' @param dwr_max_missing_weight Numeric threshold above which DWR excludes a sample (default 0.20).
#' @return A list containing data.frame `scores` and `diagnostics`.
#' @export
cabrp_clock_score <- function(beta_mat,
                              weights,
                              intercept = 0.0,
                              ref_mean = NULL,
                              ref_cov = NULL,
                              ridge_lambda = 0.15,
                              dwr_max_missing_weight = 0.20) {
  common_probes <- intersect(names(weights), rownames(beta_mat))
  if (length(common_probes) == 0L) {
    stop("No overlapping probes between clock weights and beta_mat.")
  }

  all_probes <- names(weights)
  P <- length(all_probes)
  N <- ncol(beta_mat)
  X <- matrix(NA_real_, nrow = P, ncol = N,
              dimnames = list(all_probes, colnames(beta_mat)))
  X[common_probes, ] <- beta_mat[common_probes, , drop = FALSE]

  w <- as.numeric(weights[all_probes])
  names(w) <- all_probes
  total_abs_w <- sum(abs(w))

  if (is.null(ref_mean)) {
    mu <- rowMeans(X, na.rm = TRUE)
    mu[is.na(mu)] <- 0.5
  } else {
    mu <- rep(0.5, P)
    names(mu) <- all_probes
    ov_mu <- intersect(all_probes, names(ref_mean))
    mu[ov_mu] <- ref_mean[ov_mu]
  }

  if (is.null(ref_cov)) {
    X_imp_temp <- X
    for (j in seq_len(P)) {
      na_idx <- is.na(X_imp_temp[j, ])
      if (any(na_idx)) X_imp_temp[j, na_idx] <- mu[j]
    }
    S_emp <- stats::cov(t(X_imp_temp))
    S_emp[is.na(S_emp)] <- 0.0
    diag_S <- diag(S_emp)
    diag_S[diag_S <= 1e-8] <- 1e-4
    diag(S_emp) <- diag_S
    Sigma <- (1.0 - ridge_lambda) * S_emp + ridge_lambda * diag(diag_S, nrow = P)
  } else {
    Sigma <- ref_cov[all_probes, all_probes, drop = FALSE]
  }

  base_anchor <- intercept + sum(w * mu)
  X_centered <- X - mu

  dwr_score <- rep(NA_real_, N)
  dwr_centered_score <- rep(NA_real_, N)
  cabrp_score <- rep(NA_real_, N)
  cabrp_var <- rep(0.0, N)
  miss_weight_frac <- rep(0.0, N)

  for (i in seq_len(N)) {
    xi <- X[, i]
    obs <- !is.na(xi)
    miss <- !obs
    w_obs_abs <- sum(abs(w[obs]))
    miss_frac <- 1.0 - (w_obs_abs / total_abs_w)
    miss_weight_frac[i] <- miss_frac

    if (miss_frac <= dwr_max_missing_weight && w_obs_abs > 0) {
      rescale_factor <- total_abs_w / w_obs_abs
      dwr_score[i] <- intercept + rescale_factor * sum(w[obs] * xi[obs])
      dwr_centered_score[i] <- base_anchor + rescale_factor * sum(w[obs] * X_centered[obs, i])
    }

    if (all(obs)) {
      cabrp_score[i] <- intercept + sum(w * xi)
      cabrp_var[i] <- 0.0
    } else if (sum(obs) == 0L) {
      cabrp_score[i] <- base_anchor
      cabrp_var[i] <- as.numeric(t(w) %*% Sigma %*% w)
    } else {
      d_obs <- X_centered[obs, i]
      w_obs <- w[obs]
      w_miss <- w[miss]

      Sigma_OO <- Sigma[obs, obs, drop = FALSE]
      Sigma_MO <- Sigma[miss, obs, drop = FALSE]
      Sigma_MM <- Sigma[miss, miss, drop = FALSE]

      proj_weights <- tryCatch(
        solve(Sigma_OO, t(Sigma_MO) %*% w_miss),
        error = function(e) MASS::ginv(Sigma_OO) %*% (t(Sigma_MO) %*% w_miss)
      )

      pred_miss_contrib <- as.numeric(t(proj_weights) %*% d_obs)
      cabrp_score[i] <- base_anchor + sum(w_obs * d_obs) + pred_miss_contrib

      cond_var <- as.numeric(t(w_miss) %*% Sigma_MM %*% w_miss -
                             t(w_miss) %*% Sigma_MO %*% proj_weights)
      cabrp_var[i] <- max(0.0, cond_var)
    }
  }

  mean_shift_energy <- sum((w * mu)^2)
  bio_var_energy <- sum((w^2) * diag(Sigma))
  instability_amplification_ratio <- mean_shift_energy / max(bio_var_energy, 1e-12)

  scores_df <- data.frame(
    sample_id = colnames(beta_mat),
    dwr_score = dwr_score,
    dwr_centered_score = dwr_centered_score,
    cabrp_score = cabrp_score,
    cabrp_se = sqrt(cabrp_var),
    cabrp_var = cabrp_var,
    missing_weight_frac = miss_weight_frac,
    dwr_retained = !is.na(dwr_score),
    stringsAsFactors = FALSE
  )

  list(
    scores = scores_df,
    diagnostics = list(
      n_probes_total = P,
      n_probes_present = length(common_probes),
      mean_shift_energy = mean_shift_energy,
      bio_var_energy = bio_var_energy,
      instability_amplification_ratio = instability_amplification_ratio
    )
  )
}


#' Partition Exposure Slope Shift Under Probe Loss Into Mean-Shift, Projection,
#' and Sample Selection Components
#'
#' @param full_scores Numeric vector of baseline full-probe clock scores (length N).
#' @param dwr_scores Numeric vector of masked DWR scores (with NAs for excluded samples).
#' @param dwr_centered_scores Numeric vector of masked mean-centered DWR scores.
#' @param cabrp_scores Numeric vector of masked CABRP scores.
#' @param exposure Numeric vector of primary exposure.
#' @param covariates Optional numeric matrix/data.frame of covariates.
#' @return Named list of standardized slope shifts (in units of baseline full-sample SE).
#' @export
decompose_probe_loss_slope <- function(full_scores,
                                       dwr_scores,
                                       dwr_centered_scores,
                                       cabrp_scores,
                                       exposure,
                                       covariates = NULL) {
  fit_slope <- function(y, idx) {
    if (is.null(covariates)) {
      df <- data.frame(y = y[idx], x = exposure[idx])
    } else {
      df <- cbind(data.frame(y = y[idx], x = exposure[idx]), covariates[idx, , drop = FALSE])
    }
    m <- stats::lm(y ~ ., data = df)
    coefs <- summary(m)$coefficients
    list(beta = unname(coefs["x", "Estimate"]),
         se = unname(coefs["x", "Std. Error"]))
  }

  all_idx <- which(!is.na(full_scores) & !is.na(exposure))
  ret_idx <- which(!is.na(dwr_scores) & !is.na(exposure))

  base_fit <- fit_slope(full_scores, all_idx)
  beta_full_A <- base_fit$beta
  se_full_A <- base_fit$se

  if (length(ret_idx) < 10L) {
    return(list(
      retained_fraction = length(ret_idx) / length(all_idx),
      delta_total_dwr_se = NA_real_,
      delta_mean_shift_se = NA_real_,
      delta_projection_se = NA_real_,
      delta_selection_se = NA_real_,
      delta_cabrp_total_se = (fit_slope(cabrp_scores, all_idx)$beta - beta_full_A) / se_full_A
    ))
  }

  beta_full_R <- fit_slope(full_scores, ret_idx)$beta
  beta_dwr_R <- fit_slope(dwr_scores, ret_idx)$beta
  beta_cent_R <- fit_slope(dwr_centered_scores, ret_idx)$beta
  beta_cabrp_A <- fit_slope(cabrp_scores, all_idx)$beta

  delta_mean_shift <- (beta_dwr_R - beta_cent_R) / se_full_A
  delta_projection <- (beta_cent_R - beta_full_R) / se_full_A
  delta_selection <- (beta_full_R - beta_full_A) / se_full_A
  delta_total_dwr <- (beta_dwr_R - beta_full_A) / se_full_A
  delta_cabrp_total <- (beta_cabrp_A - beta_full_A) / se_full_A

  list(
    retained_fraction = length(ret_idx) / length(all_idx),
    delta_total_dwr_se = delta_total_dwr,
    delta_mean_shift_se = delta_mean_shift,
    delta_projection_se = delta_projection,
    delta_selection_se = delta_selection,
    delta_algorithm_se = delta_mean_shift + delta_projection,
    delta_cabrp_total_se = delta_cabrp_total
  )
}


#' Calibrate CABRP Single-Sample Prediction Intervals Using Observed-Probe
#' Mahalanobis Residual Energy, Finite-Reference Variance, and Conformal Scaling
#'
#' @param cabrp_pred Numeric vector of CABRP point predictions (length N).
#' @param naive_cond_var Numeric vector of conditional variances s_{i,cond}^2.
#' @param mahalanobis_obs_ratio Numeric vector of observed-probe Mahalanobis energy ratios.
#' @param n_ref Integer sample size of the independent reference training cohort.
#' @param n_obs_probes Integer vector of observed probe counts |O_i| per sample.
#' @param calib_scores Optional numeric vector of held-out calibration nonconformity scores.
#' @param alpha Numeric significance level (default 0.05).
#' @return Data.frame with uncalibrated vs calibrated SEs and 95% interval bounds.
#' @export
conformal_order_statistic <- function(scores, alpha = 0.05) {
  if (!is.numeric(scores) || anyNA(scores) || any(scores < 0) || length(alpha) != 1L ||
      !is.finite(alpha) || alpha <= 0 || alpha >= 1) {
    stop("Nonnegative, non-missing calibration scores and 0 < alpha < 1 are required.")
  }
  k <- ceiling((length(scores) + 1) * (1 - alpha))
  if (k > length(scores)) Inf else sort(scores, partial = k)[k]
}

calibrate_cabrp_prediction_intervals <- function(cabrp_pred,
                                                 naive_cond_var,
                                                 mahalanobis_obs_ratio = NULL,
                                                 n_ref = 250L,
                                                 n_obs_probes = 100L,
                                                 calib_scores = NULL,
                                                 alpha = 0.05) {
  N <- length(cabrp_pred)
  if (is.null(mahalanobis_obs_ratio)) {
    mahalanobis_obs_ratio <- rep(1.0, N)
  }
  if (length(n_obs_probes) == 1L) {
    n_obs_probes <- rep(n_obs_probes, N)
  }

  inputs <- list(cabrp_pred, naive_cond_var, mahalanobis_obs_ratio, n_ref, n_obs_probes)
  if (any(!vapply(inputs, function(z) is.numeric(z) && all(is.finite(z)) &&
                  length(z) %in% c(1L, N), logical(1))) ||
      any(naive_cond_var < 0) || any(mahalanobis_obs_ratio < 0) ||
      any(n_ref <= 1) || any(n_obs_probes < 0) || !is.finite(alpha) || alpha <= 0 || alpha >= 1)
    stop("Invalid calibration inputs.")
  prior_df <- 20.0
  kappa_i <- (prior_df * 1.0 + n_obs_probes * pmax(mahalanobis_obs_ratio, 0.2)) /
             (prior_df + n_obs_probes)
  kappa_i <- pmax(1.0, kappa_i)

  ref_factor <- 1.0 + (1.0 / n_ref)
  var_mahal <- naive_cond_var * kappa_i * ref_factor
  se_uncalibrated <- sqrt(pmax(naive_cond_var, 0.0))
  se_mahal <- sqrt(pmax(var_mahal, 0.0))

  df_eff <- pmax(pmin(n_ref - 1.0, n_obs_probes), 5.0)
  q_parametric <- stats::qt(1.0 - alpha / 2.0, df = df_eff)

  crit_mult <- if (is.null(calib_scores)) q_parametric else conformal_order_statistic(calib_scores, alpha)
  half_width <- rep(0, N)
  ii <- se_mahal > 0
  half_width[ii] <- (se_mahal * rep(crit_mult, length.out = N))[ii]

  se_calibrated <- half_width / stats::qnorm(1.0 - alpha / 2.0)

  data.frame(
    cabrp_pred = cabrp_pred,
    se_uncalibrated = se_uncalibrated,
    se_calibrated = se_calibrated,
    ci95_uncal_low = cabrp_pred - 1.96 * se_uncalibrated,
    ci95_uncal_high = cabrp_pred + 1.96 * se_uncalibrated,
    ci95_cal_low = cabrp_pred - half_width,
    ci95_cal_high = cabrp_pred + half_width,
    scaled_sd = se_mahal,
    q = crit_mult,
    half_width = half_width,
    interval_method = if (is.null(calib_scores)) "parametric" else "split_conformal",
    scale_inflation_factor = ifelse(se_uncalibrated > 1e-12, se_calibrated / se_uncalibrated, 1.0)
  )
}


#' Evaluate Exposure-Slope Identifiability and Orthogonal Innovation Attenuation
#' Across Distributed Co-Methylated vs. Adversarial Orthogonal Regimes
#'
#' @param P Integer number of clock probes (default 100).
#' @param N Integer sample size (default 400).
#' @param dropout_rate Numeric missing probe fraction (default 0.20).
#' @param scenario Character: "distributed_comethylated" or "adversarial_missing_orthogonal".
#' @param true_beta Numeric true exposure slope (default 0.10).
#' @param seed Integer random seed.
#' @return List of theoretical vs empirical slopes, score R^2, conditional information, and bias error.
#' @export
simulate_slope_identifiability_theorem <- function(
    P = 100L,
    N = 400L,
    dropout_rate = 0.20,
    scenario = c("distributed_comethylated", "adversarial_missing_orthogonal"),
    true_beta = 0.10,
    seed = 20261026L) {
  scenario <- match.arg(scenario)
  set.seed(seed)

  w <- rep(1.0 / sqrt(P), P)
  X_exp <- stats::rnorm(N, mean = 0.0, sd = 1.0)

  m_miss <- max(1L, round(P * dropout_rate))
  miss_idx <- seq_len(m_miss)
  obs_idx <- setdiff(seq_len(P), miss_idx)

  if (scenario == "distributed_comethylated") {
    F_lat <- 0.8 * matrix(stats::rnorm(N * 3), nrow = N, ncol = 3)
    Load <- matrix(stats::rnorm(P * 3, mean = 0.5, sd = 0.2), nrow = P, ncol = 3)
    gamma_exp <- rep(true_beta / sum(w), P)
    Noise <- matrix(stats::rnorm(P * N, sd = 0.15), nrow = P, ncol = N)
    D_mat <- tcrossprod(Load, F_lat) + tcrossprod(gamma_exp, X_exp) + Noise
  } else {
    F_bg <- stats::rnorm(N, sd = 1.2)
    Load_bg <- rep(0.6, P)
    gamma_exp <- rep(0.0, P)
    gamma_exp[miss_idx] <- true_beta / sum(w[miss_idx])
    Noise <- matrix(stats::rnorm(P * N, sd = 0.15), nrow = P, ncol = N)
    D_mat <- tcrossprod(Load_bg, F_bg) + tcrossprod(gamma_exp, X_exp) + Noise
  }

  C_full <- as.numeric(crossprod(w, D_mat))

  Sigma_PP <- stats::cov(t(D_mat)) + diag(0.05, P)
  Sigma_OO <- Sigma_PP[obs_idx, obs_idx, drop = FALSE]
  Sigma_MO <- Sigma_PP[miss_idx, obs_idx, drop = FALSE]
  Sigma_MM <- Sigma_PP[miss_idx, miss_idx, drop = FALSE]

  proj_mat <- Sigma_MO %*% solve(Sigma_OO)
  D_obs <- D_mat[obs_idx, , drop = FALSE]
  D_miss_true <- D_mat[miss_idx, , drop = FALSE]
  D_miss_hat <- proj_mat %*% D_obs

  E_orth <- D_miss_true - D_miss_hat
  C_hat_marginal <- as.numeric(crossprod(w[obs_idx], D_obs) + crossprod(w[miss_idx], D_miss_hat))

  beta_full <- unname(coef(stats::lm(C_full ~ X_exp))[2])
  beta_marginal <- unname(coef(stats::lm(C_hat_marginal ~ X_exp))[2])
  orth_loss_term <- -as.numeric(crossprod(w[miss_idx], E_orth))
  theorem2_predicted_bias <- stats::cov(X_exp, orth_loss_term) / stats::var(X_exp)
  empirical_bias <- beta_marginal - beta_full

  var_total <- as.numeric(t(w) %*% Sigma_PP %*% w)
  var_cond <- as.numeric(t(w[miss_idx]) %*% (Sigma_MM - proj_mat %*% t(Sigma_MO)) %*% w[miss_idx])
  cond_info_fraction <- 1.0 - (var_cond / var_total)

  list(
    scenario = scenario,
    dropout_rate = dropout_rate,
    score_r2 = stats::cor(C_full, C_hat_marginal)^2,
    cond_info_fraction = cond_info_fraction,
    beta_full_observed = beta_full,
    beta_marginal_cabrp = beta_marginal,
    empirical_slope_bias = empirical_bias,
    theorem2_exact_bias = theorem2_predicted_bias,
    theorem2_identity_error = abs(empirical_bias - theorem2_predicted_bias)
  )
}
