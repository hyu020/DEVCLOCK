# DEVCLOCK User Guide and Methodological Reference

**Package:** `devclock` (Python & R)  
**Version:** 2.0.2

**Author:** Huichuan Yu (`yuhch5@mail.sysu.edu.cn`), The Sixth Affiliated Hospital, Sun Yat-sen University

---

## Table of Contents

1. [Introduction and Scope](#1-introduction-and-scope)
2. [Mathematical Foundations](#2-mathematical-foundations)
3. [Python API Reference](#3-python-api-reference)
4. [R API Reference](#4-r-api-reference)
5. [Integration with MethylOmni and EVG](#5-integration-with-methylomni-and-evg)

---

## 1. Introduction and Scope

`DEVCLOCK` provides statistical estimators for cross-platform epigenetic clock scoring, missing-probe uncertainty propagation, domain-shift calibration, and longitudinal relaxation modeling. It is designed for studies where DNA methylation clocks are evaluated across multiple array platforms (HM27, HM450, EPIC v1, EPIC v2, MSA) or across distinct biological stages (maternal blood, placenta, neonatal cord blood, and childhood follow-up).

---

## 2. Mathematical Foundations

### 2.1 Why Direct Weight Rescaling (DWR) Fails Under Individual-Level Probe Dropout

Standard Direct Weight Rescaling computes:
$$
\hat{C}_i^{\text{DWR}} = w_0 + \frac{\sum_{j=1}^P |w_j|}{\sum_{j \in O_i} |w_j|} \sum_{j \in O_i} w_j \beta_{ij}.
$$
Because $\beta_{ij}$ has non-zero reference expectation $\mu_j \in (0, 1)$, dropping probe $k \notin O_i$ introduces a sample-specific offset:
$$
\delta_i^{\text{DWR}} \approx -w_k \mu_k + \frac{|w_k|}{\sum_{j \in O_i}|w_j|} \sum_{j \in O_i} w_j \mu_j,
$$
whose variance scales with the uncentered mean-shift energy $\sum_j w_j^2 \mu_j^2$ rather than the biological variance energy $\sum_j w_j^2 \sigma_j^2$. The magnitude depends on probe means, variances and the missingness mechanism; the synthetic benchmark illustrates one such regime.

### 2.2 Covariance-Anchored Bayesian Ridge Projection (CABRP)

CABRP anchors every sample at the reference expectation $w_0 + w^\top \mu_{\text{ref}}$ and projects missing deviations $d_{i,M} = \beta_{i,M} - \mu_{\text{ref},M}$ from observed deviations $d_{i,O} = \beta_{i,O} - \mu_{\text{ref},O}$ using a diagonal-shrunk reference covariance $\Sigma_{\text{ref}} = (1 - \lambda) S_{\text{ref}} + \lambda \operatorname{diag}(S_{\text{ref}})$:
$$
\hat{C}_i^{\text{CABRP}} = w_0 + w^\top \mu_{\text{ref}} + w_O^\top d_{i,O} + w_M^\top \Sigma_{MO} \Sigma_{OO}^{-1} d_{i,O}.
$$
When clock dimension $P$ is large (e.g., PC-clocks with thousands of CpGs), `low_rank_reference()` and `score_lowrank()` represent $\Sigma_{\text{ref}} = F F^\top + \operatorname{diag}(D)$ and evaluate the exact Woodbury posterior in $O(|O_i| r^2)$ time.

### 2.3 Mahalanobis and Conformal Prediction Interval Calibration

Raw Gaussian conditional variance $s_{i,\text{cond}}^2 = w_M^\top (\Sigma_{MM} - \Sigma_{MO}\Sigma_{OO}^{-1}\Sigma_{OM}) w_M$ is calibrated via:
$$
s_{i,\text{scaled}} = s_{i,\text{cond}} \sqrt{\kappa_i \left(1 + \frac{1}{N_{\text{ref}}}\right)}, \qquad
\kappa_i = \max\!\left(1, \frac{\nu_0 + |O_i| \max(r_{i,\text{Mahal}}, 0.2)}{\nu_0 + |O_i|}\right),
$$
where $r_{i,\text{Mahal}}$ is the normalized observed-probe Mahalanobis energy, combined with Student-$t$ or split-conformal order statistics (`conformal_order_statistic()`).

### 2.4 Domain-Shift Calibration and Omitted-Slope Identity

If $\hat{C}_i = \alpha_0 + \alpha_1 G_i + \beta_{\text{cond}} A_i + \varepsilon_i$ and gestational/chronological age satisfies $G_i = \gamma_0 + \gamma A_i + u_i$, then regressing the naive difference score $\hat{C}_i - G_i$ on exposure $A_i$ yields:
$$
\hat{\beta}_{\text{naive AA}} - \hat{\beta}_{\text{cond}} = (\alpha_1 - 1) \hat{\gamma}.
$$
`domain_shift_calibration_analysis()` verifies this identity empirically and provides inverse-link linearization (`horvath_link()`) for clocks using Horvath's piecewise log-linear transformation.

---

## 3. Python API Reference

### `devclock.scoring`
* `fit_reference(x, shrinkage=0.15)` — Estimate reference mean and diagonal-shrunk covariance on a $P \times N$ reference matrix.
* `cabrp_score(beta_mat, weights, intercept=0.0, ref_mean=None, ref_cov=None, ...)` — Compute CABRP, centered DWR, uncentered DWR, and mean-imputed scores alongside conditional variances $s_i^2$.
* `low_rank_reference(train, rank=16, shrinkage=0.15)` & `score_lowrank(x, w, inter, mu, support, F, D)` — Woodbury factor-plus-diagonal CABRP for large clocks.
* `exposure_slope_identity(x, full, pred, covariates=None, weights=None)` — Verify the Frisch–Waugh–Lovell slope-shift identity.
* `decompose_probe_loss_slope(full_scores, dwr_scores, dwr_centered_scores, cabrp_scores, exposure, ...)` — Partition DWR slope shift into mean-shift, projection, and sample-exclusion components.

### `devclock.calibration`
* `horvath_link(age, adult_age=20.0)` & `horvath_inv(eta, adult_age=20.0)` — Horvath forward and inverse link transformations.
* `posterior_output_moments(mean, variance, transform="identity")` — Exact Gaussian moment propagation through linear or Horvath inverse-link transformations.
* `domain_shift_calibration_analysis(clock_pred, ref_age, exposure, clock_type="linear_ga", ...)` — Domain-shift calibration and omitted-slope bias decomposition.
* `conformal_order_statistic(scores, alpha=0.05)` & `calibrate_cabrp_prediction_intervals(pred, var, mahal_ratio, n_ref, n_obs, ...)` — Calibrated single-sample prediction intervals.

### `devclock.inference`
* `regression(y, exposure, covariates=None, cluster_id=None, weights=None)` — WLS regression with automatic rank-deficient nuisance pruning and HC3 / CR1 cluster-robust inference.
* `precision_weighted_wild_t_bootstrap(y, exposure, covariates=None, sample_imputation_var=None, cluster_id=None, n_boot=1999, weight_type="webb6", ...)` — Working inverse-variance weighted wild cluster bootstrap-$t$.
* `reml_meta(beta, se, n=None, individual_df=None)` — REML random-effects meta-analysis with modified Hartung–Knapp–Sidik–Jonkman (mHKSJ) standard errors.
* `tost(beta, se, df, margin)` — Two-one-sided equivalence test $P$ value.
* `bayesian_random_effects(beta, se, margins=(0.10, 0.15, 0.20, 0.30), ...)` — Exact 2D Gauss–Legendre quadrature for hierarchical normal-normal ROPE posterior probabilities and $\text{BF}_{01}$.
* `fieller_ratio(...)` & `cross_stage_resetting_quotient(stage_estimates, rope_margin=0.15)` — Fieller confidence sets and Cross-Stage Resetting Quotient (CSRQ).

### `devclock.kinetics`
* `sufficient(X, y, groups)` & `fit_ri(...)` — Family-cluster sufficient statistics and concentrated Gaussian ML/REML random-intercept solver.
* `profile_exponential(X, y, groups, names, age, ma, ...)` — Exact profile likelihood for direct exponential relaxation rate $\lambda$ and half-life $t_{1/2} = \ln(2)/\lambda$.
* `locus_kinetics_and_genetic_bound(...)` — Local exponential-tangent half-life, linear convergence age, and cis-mQTL genetic confounding upper bound.

---

## 4. R API Reference

* `R/cabrp_scoring.R`: `cabrp_clock_score()`, `decompose_probe_loss_slope()`, `calibrate_cabrp_prediction_intervals()`, `simulate_slope_identifiability_theorem()`
* `R/calibration_inference.R`: `domain_shift_calibration_analysis()`, `precision_weighted_wild_t_boot()`, `cross_stage_resetting_quotient()`, `decompose_expansion_vs_method()`
* `R/kinetics.R`: `mtnr1b_kinetics_and_genetic_bound()`, `pooled_longitudinal_kinetics()`, `spatial_focal_gradient_analysis()`

---

## 5. Integration with MethylOmni and EVG

1. **Clock scoring with missing-probe recovery (`MethylOmni` + `DEVCLOCK`):** Compute 70+ epigenetic clock scores and sample-specific CABRP conditional variances via `MethylOmni::compute_clocks_v2()`.
2. **Cross-fitted subspace visibility (`EVG`):** Export probe-level methylation matrices, clock weight matrices, and score matrices via `MethylOmni::export_evg_inputs()` into `evg` to quantify cross-fitted total quadratic information $V_{\text{total}}$, clock subspace visibility $V_S$, and Schur conditional missing-probe coherence bounds.

## Prediction interval interpretation

Without calibration scores, intervals use the stated parametric scale adjustment
and t critical value; they are not split-conformal intervals. For split conformal
calibration, supply held-out nonconformity scores
`abs(full_score - reconstructed_score) / scaled_sd`, computed with the same
fixed reference and scaling rule as the target. Calibration and target samples
must be exchangeable. The quantile is the order statistic at
`ceil((n_cal + 1) * (1 - alpha))`, without interpolation. If its rank exceeds
the calibration sample size, the interval is unbounded wherever conditional
variance is positive. Zero conditional variance gives zero width in the fixed
reference model; this does not account for reference estimation or domain shift.
R and Python use the same rule in version 2.0.2. A single simulation's observed
coverage is illustrative, not proof of coverage in a new cohort.
