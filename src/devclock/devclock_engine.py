"""Unified flat namespace re-exporting all DEVCLOCK v2.0.2 estimators."""
from __future__ import annotations

from .scoring import (
    CABRPResult,
    cabrp_clock_score,
    cabrp_score,
    decompose_probe_loss_slope,
    exposure_slope_identity,
    fit_reference,
    low_rank_reference,
    score_lowrank,
)
from .calibration import (
    calibrate_cabrp_prediction_intervals,
    conformal_order_statistic,
    domain_shift_calibration_analysis,
    horvath_inv,
    horvath_inverse,
    horvath_link,
    posterior_output_moments,
)
from .inference import (
    adjust_p,
    bayesian_random_effects,
    cross_stage_resetting_quotient,
    fieller_ratio,
    precision_weighted_wild_t_boot,
    precision_weighted_wild_t_bootstrap,
    regression,
    reml_meta,
    tost,
)
from .kinetics import (
    compute_marginal_effect_curve,
    compute_marginal_maternal_effect_curve,
    fit_ri,
    locus_kinetics_and_genetic_bound,
    mtnr1b_kinetics_and_genetic_bound,
    profile_exponential,
    sufficient,
)

VERSION = "2.0.2"

__all__ = [
    "VERSION",
    "CABRPResult",
    "fit_reference",
    "cabrp_clock_score",
    "cabrp_score",
    "low_rank_reference",
    "score_lowrank",
    "exposure_slope_identity",
    "decompose_probe_loss_slope",
    "horvath_link",
    "horvath_inverse",
    "horvath_inv",
    "posterior_output_moments",
    "domain_shift_calibration_analysis",
    "conformal_order_statistic",
    "calibrate_cabrp_prediction_intervals",
    "adjust_p",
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
