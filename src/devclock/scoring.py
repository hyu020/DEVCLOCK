"""Covariance-Anchored Bayesian Ridge Projection (CABRP) and low-rank clock scoring."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np
from scipy import linalg, stats

_PRECISION_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}


def fit_reference(x: np.ndarray, shrinkage: float = 0.15) -> Tuple[np.ndarray, Optional[np.ndarray], dict]:
    """Fit probe reference mean vector and diagonal-shrunk covariance matrix on a P x N reference matrix.

    Probes that are entirely absent in the reference matrix remain marked as unsupported
    (NaN in ``mu``) and are never silently assigned an arbitrary constant such as 0.5.
    """
    x = np.asarray(x, float)
    n = np.sum(np.isfinite(x), axis=1)
    mu = np.divide(np.nansum(x, axis=1), n, out=np.full(len(n), np.nan), where=n > 0)
    z = np.where(np.isfinite(x), x, mu[:, None])
    supported = np.isfinite(mu)
    if not supported.all():
        return mu, None, {"unsupported_probes": int((~supported).sum())}
    s = np.atleast_2d(np.cov(z, ddof=1))
    diag = np.maximum(np.diag(s), 1e-8)
    cov = (1.0 - shrinkage) * s + shrinkage * np.diag(diag)
    return mu, cov, {
        "unsupported_probes": 0,
        "n_reference": int(x.shape[1]),
        "shrinkage": float(shrinkage),
        "covariance_method": "fixed_diagonal_shrinkage",
    }


@dataclass
class CABRPResult:
    """Container for CABRP and baseline clock scoring outputs across N samples."""
    dwr_score: np.ndarray
    dwr_centered_score: np.ndarray
    mean_imputed_score: np.ndarray
    cabrp_score: np.ndarray
    cabrp_se: np.ndarray
    cabrp_var: np.ndarray
    missing_weight_frac: np.ndarray
    dwr_retained: np.ndarray
    informative: np.ndarray
    mean_shift_energy: float
    bio_var_energy: float
    instability_amplification_ratio: float


def cabrp_clock_score(
    beta_mat: np.ndarray,
    weights: np.ndarray,
    intercept: float = 0.0,
    ref_mean: Optional[np.ndarray] = None,
    ref_cov: Optional[np.ndarray] = None,
    ridge_lambda: float = 0.15,
    dwr_max_missing_weight: float = 0.15,
    dwr_max_missing_fraction: float = 0.20,
) -> CABRPResult:
    """Compute Covariance-Anchored Bayesian Ridge Projection (CABRP) scores on the linear predictor scale.

    Parameters
    ----------
    beta_mat : np.ndarray
        (P x N) DNA methylation beta matrix (probes by samples). Missing entries are NaN.
    weights : np.ndarray
        (P,) clock weight vector aligned with rows of ``beta_mat``.
    intercept : float
        Clock intercept on the linear predictor scale.
    ref_mean : np.ndarray
        (P,) reference probe mean vector estimated on an independent training/reference panel.
    ref_cov : np.ndarray
        (P x P) shrinkage-regularised reference probe covariance matrix.
    ridge_lambda : float
        Shrinkage parameter used when ``ref_cov`` is constructed (retained for API compatibility).
    dwr_max_missing_weight : float
        Maximum missing absolute weight fraction allowed before Direct Weight Rescaling (DWR) drops a sample.
    dwr_max_missing_fraction : float
        Maximum missing probe count fraction allowed before DWR drops a sample.

    Returns
    -------
    CABRPResult
        Dataclass containing ``cabrp_score``, ``cabrp_se``, ``cabrp_var``, ``dwr_score``,
        ``dwr_centered_score``, ``mean_imputed_score``, retention masks, and mean-shift vs.
        biological variance diagnostic energies.
    """
    x = np.asarray(beta_mat, float)
    w = np.asarray(weights, float).reshape(-1)
    if x.ndim != 2 or len(w) != x.shape[0]:
        raise ValueError("P x N input matrix beta_mat and P weights are required.")
    if not np.all(np.isfinite(w)) or np.abs(w).sum() <= 0:
        raise ValueError("Clock weights must be finite with positive L1 norm.")
    if ref_mean is None or ref_cov is None:
        raise ValueError(
            "Explicit independent or held-out ref_mean and ref_cov are required; "
            "call fit_reference() on designated reference data."
        )
    mu = np.asarray(ref_mean, float)
    if not np.all(np.isfinite(mu)):
        raise ValueError("Reference mean contains unsupported (NaN) probes; use score_lowrank() or filter probes.")
    s = np.asarray(ref_cov, float)
    if s.shape != (len(w), len(w)) or not np.all(np.isfinite(s)):
        raise ValueError("Invalid reference covariance matrix shape or non-finite entries.")
    s = 0.5 * (s + s.T)

    cached = _PRECISION_CACHE.get(id(ref_cov))
    if cached is not None and cached[0] is ref_cov:
        precision = cached[1]
    else:
        c = linalg.cho_factor(s, lower=True, check_finite=False)
        precision = linalg.cho_solve(c, np.eye(len(w)), check_finite=False)
        if len(_PRECISION_CACHE) >= 8:
            _PRECISION_CACHE.pop(next(iter(_PRECISION_CACHE)))
        _PRECISION_CACHE[id(ref_cov)] = (ref_cov, precision)

    obs = np.isfinite(x)
    observed_weight = np.abs(w) @ obs
    missing_weight = 1.0 - observed_weight / np.abs(w).sum()
    keep = (
        (missing_weight <= dwr_max_missing_weight + 1e-12)
        & (1.0 - obs.mean(axis=0) <= dwr_max_missing_fraction + 1e-12)
        & (observed_weight > 0)
    )
    scale = np.divide(np.abs(w).sum(), observed_weight, out=np.zeros(x.shape[1]), where=observed_weight > 0)
    anchor = intercept + w @ mu
    dev = np.where(obs, x - mu[:, None], 0.0)
    raw = np.where(obs, x, 0.0)
    dwr = np.where(keep, intercept + scale * (w @ raw), np.nan)
    centered = np.where(keep, anchor + scale * (w @ dev), np.nan)
    mean_score = anchor + w @ dev
    score = mean_score.copy()
    var = np.zeros(x.shape[1])
    qd = precision @ dev

    masks: Dict[Tuple[int, ...], list] = {}
    for i in range(x.shape[1]):
        missing = np.flatnonzero(~obs[:, i])
        masks.setdefault(tuple(missing), []).append(i)

    for key, indices in masks.items():
        if not key:
            continue
        m = np.array(key)
        ix = np.array(indices)
        if len(m) == len(w):
            score[ix] = anchor
            var[ix] = float(w @ s @ w)
            continue
        qm = precision[np.ix_(m, m)]
        f = linalg.cho_factor(qm, lower=True, check_finite=False)
        z = linalg.cho_solve(f, w[m], check_finite=False)
        score[ix] -= z @ qd[np.ix_(m, ix)]
        var[ix] = max(0.0, float(w[m] @ z))

    e0 = float(np.sum((w * mu) ** 2))
    e1 = float((w * w) @ np.diag(s))
    return CABRPResult(
        dwr_score=dwr,
        dwr_centered_score=centered,
        mean_imputed_score=mean_score,
        cabrp_score=score,
        cabrp_se=np.sqrt(var),
        cabrp_var=var,
        missing_weight_frac=missing_weight,
        dwr_retained=keep,
        informative=obs.any(axis=0),
        mean_shift_energy=e0,
        bio_var_energy=e1,
        instability_amplification_ratio=e0 / e1 if e1 > 0 else np.nan,
    )


cabrp_score = cabrp_clock_score


def low_rank_reference(
    train: np.ndarray,
    rank: int = 16,
    shrinkage: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit a low-rank factor-plus-diagonal covariance referenceSigma = F F' + diag(D) on P x N training data."""
    train = np.asarray(train, float)
    n = np.isfinite(train).sum(axis=1)
    mu = np.divide(np.nansum(train, axis=1), n, out=np.full(len(n), np.nan), where=n > 0)
    support = np.isfinite(mu)
    z = np.where(np.isfinite(train[support]), train[support], mu[support, None]) - mu[support, None]
    gram = z.T @ z / max(1, train.shape[1] - 1)
    eig, U = linalg.eigh(gram)
    order = np.argsort(eig)[::-1][: min(rank, max(1, train.shape[1] - 1))]
    loading = (z @ U[:, order]) / np.sqrt(max(1, train.shape[1] - 1))
    variance = np.maximum(np.mean(z * z, axis=1) * train.shape[1] / max(1, train.shape[1] - 1), 1e-8)
    F = np.sqrt(1.0 - shrinkage) * loading
    D = np.maximum(variance - (F * F).sum(axis=1), variance * shrinkage)
    return mu, support, F, D, eig[order]


def score_lowrank(
    x: np.ndarray,
    w: np.ndarray,
    inter: float,
    mu: np.ndarray,
    support: np.ndarray,
    F: np.ndarray,
    D: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast Woodbury factor-plus-diagonal CABRP scoring for high-dimensional clocks."""
    x = np.asarray(x, float)
    w = np.asarray(w, float)
    xs = x[support]
    ws = w[support]
    ms = mu[support]
    n = x.shape[1]
    obs = np.isfinite(xs)
    buckets: Dict[bytes, list] = {}
    for j in range(n):
        buckets.setdefault(np.packbits(obs[:, j]).tobytes(), []).append(j)
    y = np.empty(n)
    var = np.empty(n)
    anchor = inter + ws @ ms
    for key, ii in buckets.items():
        o = np.unpackbits(np.frombuffer(key, dtype=np.uint8), count=len(ws)).astype(bool)
        missing = ~o
        if not missing.any():
            y[ii] = inter + ws @ xs[:, ii]
            var[ii] = 0.0
            continue
        K = np.eye(F.shape[1]) + F[o].T @ (F[o] / D[o, None])
        cf = linalg.cho_factor(K, lower=True, check_finite=False)
        dev = xs[np.ix_(o, ii)] - ms[o, None]
        posterior_factor = linalg.cho_solve(cf, F[o].T @ (dev / D[o, None]), check_finite=False)
        wm = ws[missing]
        lm = wm @ F[missing]
        y[ii] = anchor + ws[o] @ dev + lm @ posterior_factor
        var[ii] = float((wm * wm) @ D[missing] + lm @ linalg.cho_solve(cf, lm, check_finite=False))

    bad = ~support
    unsupported = np.zeros(n)
    if bad.any():
        finite = np.isfinite(x[bad])
        unsupported = (~finite).T @ np.abs(w[bad])
        y += w[bad] @ np.where(finite, x[bad], 0.0)
    return y, var, unsupported


def exposure_slope_identity(
    x: np.ndarray,
    full: np.ndarray,
    pred: np.ndarray,
    covariates: Optional[np.ndarray] = None,
    weights: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """Verify the exact Frisch-Waugh-Lovell exposure-slope difference identity:
    beta(C_hat) - beta(C) == Cov_w(x_tilde, C_hat - C) / Var_w(x_tilde).
    """
    x, full, pred = map(lambda a: np.asarray(a, float), (x, full, pred))
    C = np.ones((len(x), 1)) if covariates is None else np.column_stack([np.ones(len(x)), covariates])
    w = np.ones(len(x)) if weights is None else np.asarray(weights, float)
    xr = x - C @ np.linalg.lstsq(C * np.sqrt(w[:, None]), x * np.sqrt(w), rcond=None)[0]
    den = float(np.sum(w * xr * xr))
    b = lambda y: float(np.sum(w * xr * y) / den)
    return b(pred) - b(full), b(pred - full)


def decompose_probe_loss_slope(
    full_scores: np.ndarray,
    dwr_scores: np.ndarray,
    dwr_centered_scores: np.ndarray,
    cabrp_scores: np.ndarray,
    exposure: np.ndarray,
    covariates: Optional[np.ndarray] = None,
    cluster_id: Optional[np.ndarray] = None,
) -> dict:
    """Decompose DWR exposure-slope distortion into mean-shift, projection, and sample-selection components."""
    from .inference import regression

    ys = [np.asarray(v, float) for v in [full_scores, dwr_scores, dwr_centered_scores, cabrp_scores]]
    a = np.asarray(exposure, float)
    n = len(a)
    z = np.empty((n, 0)) if covariates is None else np.asarray(covariates, float).reshape(n, -1)
    allok = np.isfinite(ys[0]) & np.isfinite(a) & np.isfinite(z).all(axis=1)
    ret = allok & np.isfinite(ys[1]) & np.isfinite(ys[2])

    def get(y, ok):
        return regression(y[ok], a[ok], z[ok], None if cluster_id is None else np.asarray(cluster_id)[ok])

    base = get(ys[0], allok)
    se = base["se"]
    b = base["estimate"]
    cabok = allok & np.isfinite(ys[3])
    answer = dict(
        retained_fraction=float(ret.sum() / allok.sum()),
        n_all=int(allok.sum()),
        n_retained=int(ret.sum()),
        beta_full_all=b,
        se_full_all=se,
        delta_cabrp_total_se=float((get(ys[3], cabok)["estimate"] - get(ys[0], cabok)["estimate"]) / se),
        delta_total_dwr_se=np.nan,
        delta_mean_shift_se=np.nan,
        delta_projection_se=np.nan,
        delta_selection_se=np.nan,
        decomposition_error=np.nan,
    )
    try:
        f = get(ys[0], ret)["estimate"]
        d = get(ys[1], ret)["estimate"]
        c = get(ys[2], ret)["estimate"]
        answer.update(
            delta_total_dwr_se=float((d - b) / se),
            delta_mean_shift_se=float((d - c) / se),
            delta_projection_se=float((c - f) / se),
            delta_selection_se=float((f - b) / se),
        )
        answer["decomposition_error"] = float(
            answer["delta_total_dwr_se"]
            - sum(answer[k] for k in ["delta_mean_shift_se", "delta_projection_se", "delta_selection_se"])
        )
    except ValueError:
        pass
    return answer
