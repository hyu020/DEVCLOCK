"""Domain-shift calibration, Horvath nonlinear link transformation, and conformal intervals."""
from __future__ import annotations

from typing import Optional, Tuple
import numpy as np
from scipy import stats


def horvath_link(age: np.ndarray, adult_age: float = 20.0) -> np.ndarray:
    """Horvath piecewise logarithmic-linear link transformation F(age)."""
    x = np.asarray(age, float)
    out = np.full(x.shape, np.nan)
    ok = np.isfinite(x) & (x > -1.0)
    young = ok & (x < adult_age)
    old = ok & ~young
    out[young] = np.log((x[young] + 1.0) / (adult_age + 1.0))
    out[old] = (x[old] - adult_age) / (adult_age + 1.0)
    return out


def horvath_inverse(eta: np.ndarray, adult_age: float = 20.0) -> np.ndarray:
    """Inverse Horvath link transformation F^{-1}(eta) mapping linear predictor to chronological age."""
    x = np.asarray(eta, float)
    out = np.empty(x.shape)
    young = x < 0.0
    out[young] = (adult_age + 1.0) * np.exp(x[young]) - 1.0
    out[~young] = (adult_age + 1.0) * x[~young] + adult_age
    return out


horvath_inv = horvath_inverse


def posterior_output_moments(
    mean: np.ndarray,
    variance: np.ndarray,
    transform: str = "identity",
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Gaussian posterior moments propagated through linear or Horvath nonlinear transformations."""
    m = np.asarray(mean, float)
    v = np.maximum(np.asarray(variance, float), 0.0)
    if transform == "divide_7":
        return m / 7.0, v / 49.0
    if transform not in ["anti_trafo", "anti_trafo_divide_12"]:
        return m, v
    out = horvath_inverse(m)
    ov = np.zeros_like(v)
    active = v > 1e-14
    mm = m[active]
    vv = v[active]
    s = np.sqrt(vv)
    pp = stats.norm.cdf(mm / s)
    pn = 1.0 - pp
    phi = stats.norm.pdf(mm / s)
    ep = mm * pp + s * phi
    e2p = (mm * mm + vv) * pp + mm * s * phi
    en = np.exp(mm + vv / 2.0) * stats.norm.cdf((-mm - vv) / s)
    e2n = np.exp(2.0 * mm + 2.0 * vv) * stats.norm.cdf((-mm - 2.0 * vv) / s)
    avg = 21.0 * (en + ep) + 20.0 * pp - pn
    second = 441.0 * e2n - 42.0 * en + pn + 441.0 * e2p + 840.0 * ep + 400.0 * pp
    out[active] = avg
    ov[active] = np.maximum(0.0, second - avg * avg)
    if transform == "anti_trafo_divide_12":
        return out / 12.0, ov / 144.0
    return out, ov


def domain_shift_calibration_analysis(
    clock_pred: np.ndarray,
    ref_age: np.ndarray,
    exposure: np.ndarray,
    clock_type: str = "linear_ga",
    covariates: Optional[np.ndarray] = None,
    cluster_id: Optional[np.ndarray] = None,
) -> dict:
    """Evaluate domain-shift calibration slope and omitted-slope bias between naive age acceleration
    (C_hat - Age) and conditional age-adjusted regression (C_hat ~ Exposure + Age + Covariates).
    """
    from .inference import regression

    y = np.asarray(clock_pred, float)
    g = np.asarray(ref_age, float)
    a = np.asarray(exposure, float)
    z = np.empty((len(y), 0)) if covariates is None else np.asarray(covariates, float).reshape(len(y), -1)
    ok = np.isfinite(y) & np.isfinite(g) & np.isfinite(a) & np.isfinite(z).all(axis=1)
    y, g, a, z = y[ok], g[ok], a[ok], z[ok]
    groups = None if cluster_id is None else np.asarray(cluster_id)[ok]
    if len(y) < 8 or np.std(g) < 1e-9:
        raise ValueError("Reference age lacks sufficient variation or sample size (< 8).")
    naive = regression(y - g, a, z, groups)
    cond = regression(y, a, np.column_stack([g, z]), groups)
    marginal = stats.linregress(g, y)
    conditional_alpha = float(cond["coefficients"][2])
    gamma = float(regression(g, a, z, groups)["estimate"])
    empirical = float(naive["estimate"] - cond["estimate"])
    analytical = float((conditional_alpha - 1.0) * gamma)
    result = dict(
        n_samples=int(len(y)),
        calibration_intercept=float(marginal.intercept),
        calibration_slope=float(marginal.slope),
        conditional_age_slope=conditional_alpha,
        proportional_bias=float(marginal.slope - 1.0),
        analytical_naive_aa_bias=analytical,
        empirical_naive_aa_bias=empirical,
        omitted_slope_identity_error=float(empirical - analytical),
        naive_aa_estimate=float(naive["estimate"]),
        naive_aa_se=float(naive["se"]),
        calibrated_cond_estimate=float(cond["estimate"]),
        calibrated_cond_se=float(cond["se"]),
        MAE=float(np.abs(y - g).mean()),
        RMSE=float(np.sqrt(np.mean((y - g) ** 2))),
        mean_bias=float(np.mean(y - g)),
        pearson_r=float(marginal.rvalue),
    )
    if clock_type == "horvath_nonlinear":
        eta = horvath_link(y)
        r = regression(eta, a, np.column_stack([g, z]), groups)
        result.update(
            ills_estimate=float(r["estimate"]),
            ills_se=float(r["se"]),
            ills_p=float(r["p_two_sided"]),
            ills_n=int(r["n_samples"]),
            invalid_inverse_n=int((~np.isfinite(eta)).sum()),
        )
    return result


def conformal_order_statistic(scores: np.ndarray, alpha: float = 0.05) -> float:
    """Finite-sample split-conformal quantile at rank ceil((n + 1) * (1 - alpha))."""
    scores = np.asarray(scores, float)
    if scores.ndim != 1 or np.isnan(scores).any() or (scores < 0).any() or not 0 < alpha < 1:
        raise ValueError("Nonnegative, non-missing one-dimensional nonconformity scores required.")
    k = int(np.ceil((len(scores) + 1) * (1.0 - alpha)))
    return np.inf if k > len(scores) else float(np.partition(scores, k - 1)[k - 1])


def calibrate_cabrp_prediction_intervals(
    pred: np.ndarray,
    var: np.ndarray,
    mahal_ratio: np.ndarray,
    n_ref: int | np.ndarray,
    n_obs: int | np.ndarray,
    calib_scores: Optional[np.ndarray] = None,
    alpha: float = 0.05,
) -> dict:
    """Calibrate single-sample CABRP prediction intervals using observed-probe Mahalanobis
    energy scaling, finite-reference adjustment (1 + 1/n_ref), and optional split-conformal quantiles.
    """
    pred, var, ratio, nr, no = np.broadcast_arrays(
        *map(lambda v: np.asarray(v, float), (pred, var, mahal_ratio, n_ref, n_obs))
    )
    if (
        not 0 < alpha < 1
        or not all(np.isfinite(x).all() for x in [pred, var, ratio, nr, no])
        or (var < 0).any()
        or (ratio < 0).any()
        or (nr <= 1).any()
        or (no < 0).any()
    ):
        raise ValueError("Invalid calibration inputs.")
    kappa = np.maximum(1.0, (20.0 + no * np.maximum(ratio, 0.2)) / (20.0 + no))
    scaled = np.sqrt(var * kappa * (1.0 + 1.0 / nr))
    q = (
        stats.t.ppf(1.0 - alpha / 2.0, np.maximum(5.0, np.minimum(nr - 1.0, no)))
        if calib_scores is None
        else conformal_order_statistic(calib_scores, alpha)
    )
    half = np.multiply(scaled, q, out=np.zeros_like(scaled), where=scaled > 0)
    return dict(
        conditional_sd=np.sqrt(var),
        kappa=kappa,
        scaled_sd=scaled,
        q=q,
        half_width=half,
        low=pred - half,
        high=pred + half,
    )
