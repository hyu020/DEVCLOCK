"""
DEVCLOCK: Developmental & Cross-Platform Epigenetic Clock Calibration Framework
================================================================================

A statistical and algorithmic toolkit for epigenetic clock analysis across
developmental stages and array platforms:

1. Covariance-Anchored Bayesian Ridge Projection (CABRP) and low-rank factor-plus-diagonal
   missing-probe reconstruction (`cabrp_score`, `low_rank_reference`, `score_lowrank`).
2. Mahalanobis and split-conformal prediction interval calibration and exact
   exposure-slope identifiability analysis (`calibrate_cabrp_prediction_intervals`,
   `conformal_order_statistic`, `exposure_slope_identity`, `decompose_probe_loss_slope`).
3. Domain-shift calibration, Horvath nonlinear link transformation, heteroskedastic/cluster-robust
   regression, precision-weighted wild cluster bootstrap-t, REML + mHKSJ meta-analysis,
   two-one-sided equivalence testing (TOST), and hierarchical Bayesian ROPE/BF01 inference
   (`domain_shift_calibration_analysis`, `horvath_link`, `horvath_inv`, `regression`,
   `precision_weighted_wild_t_bootstrap`, `reml_meta`, `tost`, `bayesian_random_effects`,
   `fieller_ratio`, `cross_stage_resetting_quotient`).
4. Longitudinal family mixed-effects relaxation kinetics, profile likelihood for direct
   exponential decay rates, and local tangent half-life / mQTL confounding bounds
   (`sufficient`, `fit_ri`, `profile_exponential`, `locus_kinetics_and_genetic_bound`,
   `compute_marginal_effect_curve`).
"""

from .scoring import (
    CABRPResult,
    cabrp_score,
    low_rank_reference,
    score_lowrank,
    decompose_probe_loss_slope,
    exposure_slope_identity,
)
from .calibration import (
    horvath_inv,
    horvath_link,
    domain_shift_calibration_analysis,
    conformal_order_statistic,
    calibrate_cabrp_prediction_intervals,
)
from .inference import (
    regression,
    precision_weighted_wild_t_bootstrap,
    precision_weighted_wild_t_boot,
    reml_meta,
    tost,
    bayesian_random_effects,
    fieller_ratio,
    cross_stage_resetting_quotient,
)
from .kinetics import (
    sufficient,
    fit_ri,
    profile_exponential,
    locus_kinetics_and_genetic_bound,
    mtnr1b_kinetics_and_genetic_bound,
    compute_marginal_effect_curve,
    compute_marginal_maternal_effect_curve,
)

__version__ = "2.0.1"

__all__ = [
    "CABRPResult",
    "cabrp_score",
    "low_rank_reference",
    "score_lowrank",
    "decompose_probe_loss_slope",
    "exposure_slope_identity",
    "horvath_inv",
    "horvath_link",
    "domain_shift_calibration_analysis",
    "conformal_order_statistic",
    "calibrate_cabrp_prediction_intervals",
    "regression",
    "precision_weighted_wild_t_bootstrap",
    "precision_weighted_wild_t_boot",
    "reml_meta",
    "tost",
    "bayesian_random_effects",
    "fieller_ratio",
    "cross_stage_resetting_quotient",
    "sufficient",
    "fit_ri",
    "profile_exponential",
    "locus_kinetics_and_genetic_bound",
    "mtnr1b_kinetics_and_genetic_bound",
    "compute_marginal_effect_curve",
    "compute_marginal_maternal_effect_curve",
]
