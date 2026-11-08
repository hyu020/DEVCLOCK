## 2.0.2 — 2026-11-08

- Align R and Python split-conformal intervals using the finite-sample order statistic, including small and empty calibration sets.
- Separate parametric uncertainty adjustment from conformal calibration and validate alpha and variance inputs.
- Include tutorial plotting code and an independent calibration sample in the notebook.
- Quote Docker package constraints and test R/Python parity and notebook execution in continuous integration.

# Changelog

## v2.0.1 (2026-11-08)

* Added Observed-Probe Mahalanobis and Split-Conformal prediction interval calibration (`calibrate_cabrp_prediction_intervals`, `conformal_order_statistic`) in both Python and R.
* Added exact Frisch–Waugh–Lovell exposure-slope identifiability verification (`exposure_slope_identity`, `simulate_slope_identifiability_theorem`).
* Added low-rank Woodbury factor-plus-diagonal CABRP reference and scoring (`low_rank_reference`, `score_lowrank`) for large probe sets.
* Added concentrated Gaussian family random-intercept mixed-effects solver (`sufficient`, `fit_ri`) and direct exponential decay profile likelihood (`profile_exponential`, `pooled_longitudinal_kinetics`).
* Added user guide and vignette (`vignettes/DEVCLOCK.Rmd`, `docs/DEVCLOCK_User_Guide.md`), reproducible Jupyter Notebook (`notebooks/DEVCLOCK_Workflow_Tutorial.ipynb`), Conda environment (`environment.yml`), and Docker container (`Dockerfile`).

## v2.0.0

* Initial release of Covariance-Anchored Bayesian Ridge Projection (`cabrp_score`), three-way probe-loss slope decomposition (`decompose_probe_loss_slope`), domain-shift calibration (`domain_shift_calibration_analysis`), precision-weighted wild cluster bootstrap-t (`precision_weighted_wild_t_bootstrap`), REML + mHKSJ meta-analysis (`reml_meta`), TOST equivalence (`tost`), hierarchical Bayesian ROPE/BF01 (`bayesian_random_effects`), Fieller ratio sets (`fieller_ratio`), and Cross-Stage Resetting Quotient (`cross_stage_resetting_quotient`).
