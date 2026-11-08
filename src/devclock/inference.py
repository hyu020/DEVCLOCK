"""Robust regression, wild cluster bootstrap-t, REML/mHKSJ meta-analysis, TOST, and Bayesian ROPE."""
from __future__ import annotations

from typing import Optional, Sequence
import numpy as np
from scipy import optimize, stats


def adjust_p(p: Sequence[float] | np.ndarray, method: str = "holm") -> np.ndarray:
    """Multiple testing adjustment (Holm step-down, Benjamini-Hochberg, or Benjamini-Yekutieli)."""
    p = np.asarray(p, float)
    out = np.full(p.shape, np.nan)
    ix = np.flatnonzero(np.isfinite(p))
    if not len(ix):
        return out
    order = np.argsort(p[ix])
    v = p[ix][order]
    m = len(v)
    if method.lower() == "holm":
        z = np.maximum.accumulate(v * (m - np.arange(m)))
    else:
        z = np.minimum.accumulate((v * m / np.arange(1, m + 1))[::-1])[::-1]
        if method.lower() == "by":
            z *= np.sum(1.0 / np.arange(1, m + 1))
    out[ix[order]] = np.minimum(z, 1.0)
    return out


def regression(
    y: np.ndarray,
    exposure: np.ndarray,
    covariates: Optional[np.ndarray] = None,
    cluster_id: Optional[np.ndarray] = None,
    weights: Optional[np.ndarray] = None,
) -> dict:
    """Weighted least squares with HC3 heteroskedasticity-robust SEs (independent samples)
    or CR1 cluster-robust SEs (when ``cluster_id`` has repeated family/cluster identifiers).
    """
    y = np.asarray(y, float)
    a = np.asarray(exposure, float)
    z = np.empty((len(y), 0)) if covariates is None else np.asarray(covariates, float).reshape(len(y), -1)
    x = np.column_stack([np.ones(len(y)), a, z])
    v = np.ones(len(y)) if weights is None else np.asarray(weights, float)
    valid = np.isfinite(y) & np.isfinite(x).all(axis=1) & np.isfinite(v) & (v > 0)
    x = x[valid]
    yy = y[valid]
    v = v[valid]
    groups = None if cluster_id is None else np.asarray(cluster_id)[valid]
    if len(yy) < x.shape[1] + 3 or np.std(x[:, 1]) < 1e-12:
        raise ValueError("Insufficient estimable design or non-varying exposure.")
    selected = [0, 1]
    if np.linalg.matrix_rank(x[:, :2]) < 2:
        raise ValueError("Primary exposure is collinear with the intercept.")
    for j in range(2, x.shape[1]):
        if np.linalg.matrix_rank(x[:, selected + [j]]) > len(selected):
            selected.append(j)
    x = x[:, selected]
    sw = np.sqrt(v)
    xw = x * sw[:, None]
    yw = yy * sw
    bread = np.linalg.pinv(xw.T @ xw)
    b = bread @ xw.T @ yw
    e = yw - xw @ b
    h = np.sum((xw @ bread) * xw, axis=1)
    n, p = x.shape
    df = n - p
    if groups is not None and len(np.unique(groups)) < n:
        ug, gi = np.unique(groups, return_inverse=True)
        g = len(ug)
        if g < 3:
            raise ValueError("Fewer than three independent clusters.")
        scores = np.zeros((g, p))
        np.add.at(scores, gi, xw * e[:, None])
        meat = scores.T @ scores * g / (g - 1.0) * (n - 1.0) / (n - p)
        df = g - 1
        method = "CR1_cluster_t"
    else:
        scores = xw * (e / np.maximum(1.0 - h, 1e-8))[:, None]
        meat = scores.T @ scores
        method = "HC3_t"
        g = n
    vc = bread @ meat @ bread
    se = float(np.sqrt(max(vc[1, 1], 0.0)))
    crit = float(stats.t.ppf(0.975, df))
    return dict(
        estimate=float(b[1]),
        se=se,
        df=int(df),
        ci_low=float(b[1] - crit * se),
        ci_high=float(b[1] + crit * se),
        p_two_sided=float(2.0 * stats.t.sf(abs(b[1] / se), df)) if se > 0 else np.nan,
        n_samples=int(n),
        n_clusters=int(g),
        se_method=method,
        coefficients=b,
        vcov=vc,
        residuals=yy - x @ b,
        design=x,
        valid=valid,
        hat=h,
        max_hat=float(h.max()),
    )


def precision_weighted_wild_t_bootstrap(
    y: np.ndarray,
    exposure: np.ndarray,
    covariates: Optional[np.ndarray] = None,
    sample_imputation_var: Optional[np.ndarray] = None,
    cluster_id: Optional[np.ndarray] = None,
    n_boot: int = 1999,
    weight_type: str = "webb6",
    seed: int = 20261026,
    precision_weighting: bool = True,
    return_draws: bool = False,
) -> dict:
    """Precision-weighted wild cluster bootstrap-t with Webb 6-point or Rademacher multipliers.

    Fits a working heteroskedastic variance model ``sigma^2 + s_i^2`` when ``sample_imputation_var``
    is supplied, computes restricted null wild-t P values, and constructs unrestricted centered
    bootstrap-t 95% confidence intervals with CR1 cluster studentization.
    """
    y = np.asarray(y, float)
    a = np.asarray(exposure, float)
    n = len(y)
    z = np.empty((n, 0)) if covariates is None else np.asarray(covariates, float).reshape(n, -1)
    s2 = np.zeros(n) if sample_imputation_var is None else np.asarray(sample_imputation_var, float)
    group = np.arange(n) if cluster_id is None else np.asarray(cluster_id)
    ok = np.isfinite(y) & np.isfinite(a) & np.isfinite(z).all(axis=1) & np.isfinite(s2) & (s2 >= 0)
    y, a, z, s2, group = y[ok], a[ok], z[ok], s2[ok], group[ok]
    x = np.column_stack([np.ones(len(y)), a, z])
    sel = [0, 1]
    for j in range(2, x.shape[1]):
        if np.linalg.matrix_rank(x[:, sel + [j]]) > len(sel):
            sel.append(j)
    x = x[:, sel]
    n, p = x.shape
    if n < p + 3 or np.linalg.matrix_rank(x) < p:
        raise ValueError("Insufficient design rank or sample size for wild bootstrap.")
    residual = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    scale = max(float(np.mean(residual ** 2)), 1e-12)
    if precision_weighting and np.any(s2 > 0):
        def objective(logv: float) -> float:
            vv = np.exp(logv) + s2
            sw_loc = 1.0 / np.sqrt(vv)
            bb = np.linalg.lstsq(x * sw_loc[:, None], y * sw_loc, rcond=None)[0]
            return float(np.sum(np.log(vv) + (y - x @ bb) ** 2 / vv))

        sol = optimize.minimize_scalar(
            objective, bounds=(np.log(scale * 1e-5), np.log(scale * 100.0)), method="bounded"
        )
        variance = np.exp(sol.x) + s2
    else:
        variance = np.ones(n)
    w = 1.0 / variance
    w /= w.mean()
    sw = np.sqrt(w)
    xw = x * sw[:, None]
    yw = y * sw
    bread = np.linalg.pinv(xw.T @ xw)
    L = bread @ xw.T
    b = L @ yw
    fitted = xw @ b
    resid = yw - fitted
    ug, gi = np.unique(group, return_inverse=True)
    G = len(ug)
    if G < 3:
        raise ValueError("Fewer than three independent clusters.")
    ids = [np.flatnonzero(gi == g) for g in range(G)]

    def se_many(residual_matrix: np.ndarray) -> np.ndarray:
        rr = np.asarray(residual_matrix)
        rr = rr[:, None] if rr.ndim == 1 else rr
        influence = (xw @ bread[:, 1])[:, None] * rr
        sums = np.stack([influence[ii].sum(axis=0) for ii in ids])
        return np.sqrt(np.maximum((sums * sums).sum(axis=0) * G / (G - 1.0) * (n - 1.0) / (n - p), 1e-20))

    se = float(se_many(resid)[0])
    tobs = float(b[1] / se)
    x0 = np.delete(xw, 1, axis=1)
    br0 = np.linalg.pinv(x0.T @ x0)
    f0 = x0 @ (br0 @ x0.T @ yw)
    r0 = yw - f0
    rng = np.random.default_rng(seed)
    grid = (
        np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])
        if weight_type == "webb6"
        else np.array([-1.0, 1.0])
    )
    tnull = []
    tcenter = []
    for lo in range(0, n_boot, 256):
        count = min(256, n_boot - lo)
        v = rng.choice(grid, size=(G, count))[gi]
        for origin, r, center, out in [(f0, r0, 0.0, tnull), (fitted, resid, b[1], tcenter)]:
            ys = origin[:, None] + r[:, None] * v
            bs = L @ ys
            rs = ys - xw @ bs
            out.extend((bs[1] - center) / se_many(rs))
    tnull = np.asarray(tnull)
    tcenter = np.asarray(tcenter)
    qlo, qhi = np.quantile(tcenter, [0.025, 0.975])
    answer = dict(
        estimate=float(b[1]),
        se=se,
        t_stat=tobs,
        p_wild_t=float((1 + np.sum(np.abs(tnull) >= abs(tobs))) / (n_boot + 1)),
        ci_95_low=float(b[1] - qhi * se),
        ci_95_high=float(b[1] - qlo * se),
        n_samples=int(n),
        n_clusters=int(G),
        n_boot=int(n_boot),
        effective_n=float(w.sum() ** 2 / (w @ w)),
        weighting="working_inverse_variance" if precision_weighting else "unweighted",
        se_method="CR1_cluster",
        interval_method="unrestricted_centered_bootstrap_t",
    )
    if return_draws:
        answer.update(t_null=tnull, t_centered=tcenter)
    return answer


precision_weighted_wild_t_boot = precision_weighted_wild_t_bootstrap


def reml_meta(
    beta: Sequence[float] | np.ndarray,
    se: Sequence[float] | np.ndarray,
    n: Optional[Sequence[int] | np.ndarray] = None,
    individual_df: Optional[Sequence[float] | np.ndarray] = None,
) -> dict:
    """Restricted maximum likelihood (REML) random-effects meta-analysis with modified
    Hartung-Knapp-Sidik-Jonkman (mHKSJ) small-sample standard errors.
    """
    b = np.asarray(beta, float)
    v = np.asarray(se, float) ** 2
    ok = np.isfinite(b) & np.isfinite(v) & (v > 0)
    b, v = b[ok], v[ok]
    k = len(b)
    if not k:
        raise ValueError("No finite cohort estimates with positive variance.")
    if k == 1:
        tau = 0.0
        mu = float(b[0])
        s = float(np.sqrt(v[0]))
        df = float(np.asarray(individual_df)[ok][0]) if individual_df is not None else 30.0
    else:
        def nll(t: float) -> float:
            w = 1.0 / (v + t)
            m = w @ b / w.sum()
            return 0.5 * float(np.log(v + t).sum() + np.log(w.sum()) + np.sum(w * (b - m) ** 2))

        upper = max(float(np.var(b)) * 100.0, float(v.max()) * 100.0, 1e-7)
        opt = optimize.minimize_scalar(nll, bounds=(0.0, upper), method="bounded", options={"xatol": 1e-13})
        tau = float(opt.x) if nll(opt.x) < nll(0.0) else 0.0
        w = 1.0 / (v + tau)
        mu = float(w @ b / w.sum())
        q = float(np.sum(w * (b - mu) ** 2) / (k - 1.0))
        s = float(np.sqrt(max(1.0, q) / w.sum()))
        df = float(k - 1)
    wf = 1.0 / v
    mf = float(wf @ b / wf.sum())
    Q = float(np.sum(wf * (b - mf) ** 2))
    crit = float(stats.t.ppf(0.975, df))
    return dict(
        k_cohorts=int(k),
        total_n=int(np.asarray(n)[ok].sum()) if n is not None else 0,
        pooled_beta=mu,
        pooled_se=s,
        df=df,
        tau2=tau,
        Q=Q,
        I2=max(0.0, (Q - k + 1.0) / Q) * 100.0 if Q > 0 and k > 1 else 0.0,
        ci_low=float(mu - crit * s),
        ci_high=float(mu + crit * s),
        p_difference=float(2.0 * stats.t.sf(abs(mu / s), df)),
        meta_method="REML_mHKSJ" if k > 1 else "single_cohort",
    )


def tost(beta: float, se: float, df: float, margin: float) -> float:
    """Two-one-sided equivalence test (TOST) P value against symmetric margin [-margin, +margin]."""
    return float(max(stats.t.cdf((beta - margin) / se, df), stats.t.sf((beta + margin) / se, df)))


def bayesian_random_effects(
    beta: Sequence[float] | np.ndarray,
    se: Sequence[float] | np.ndarray,
    margins: Sequence[float] = (0.10, 0.15, 0.20, 0.30),
    effect_scale: float = 0.354,
    tau_scale: float = 0.50,
    points: int = 121,
) -> dict:
    """Hierarchical normal-normal random-effects model integrated by Gauss-Legendre quadrature
    under a Cauchy(0, effect_scale) effect prior and Half-Cauchy(0, tau_scale) heterogeneity prior.
    Returns exact ROPE posterior probabilities and Bayes factor BF01 favoring the point null.
    """
    b = np.asarray(beta, float)
    s = np.asarray(se, float)
    ok = np.isfinite(b) & np.isfinite(s) & (s > 0)
    b, s = b[ok], s[ok]
    node, ww = np.polynomial.legendre.leggauss(points)
    angle = node * np.pi / 2.0
    mu = effect_scale * np.tan(angle)
    wm = ww / 2.0
    tangle = (node + 1.0) * np.pi / 4.0
    tau = tau_scale * np.tan(tangle)
    wt = ww / 2.0
    variance = s[:, None, None] ** 2 + tau[None, None, :] ** 2
    loglik = (-0.5 * (np.log(2.0 * np.pi * variance) + (b[:, None, None] - mu[None, :, None]) ** 2 / variance)).sum(
        axis=0
    )
    maximum = float(loglik.max())
    density = np.exp(loglik - maximum)
    joint = density * wm[:, None] * wt[None, :]
    norm = float(joint.sum())
    post = joint / norm

    def evidence_interval(lo: float, hi: float) -> float:
        mm = (node + 1.0) * (hi - lo) / 2.0 + lo
        weights = ww * (hi - lo) / 2.0 * stats.cauchy.pdf(mm, scale=effect_scale)
        vv = s[:, None, None] ** 2 + tau[None, None, :] ** 2
        ll = (-0.5 * (np.log(2.0 * np.pi * vv) + (b[:, None, None] - mm[None, :, None]) ** 2 / vv)).sum(axis=0)
        return float(np.sum(np.exp(ll - maximum) * weights[:, None] * wt[None, :]) / norm)

    v0 = s[:, None] ** 2 + tau[None, :] ** 2
    l0 = (-0.5 * (np.log(2.0 * np.pi * v0) + b[:, None] ** 2 / v0)).sum(axis=0)
    bf01 = float(np.sum(np.exp(l0 - maximum) * wt) / norm)
    return dict(
        **{"rope_" + str(m): min(1.0, evidence_interval(-m, m)) for m in margins},
        BF01=bf01,
        posterior_mean=float(np.sum(post * mu[:, None])),
        effect_prior_scale=effect_scale,
        tau_prior_scale=tau_scale,
        integration_points=points,
    )


def fieller_ratio(
    numerator: float,
    denominator: float,
    var_numerator: float,
    var_denominator: float,
    covariance: float = 0.0,
    alpha: float = 0.05,
    critical_value: Optional[float] = None,
) -> dict:
    """Exact Fieller confidence set for a ratio of two Gaussian estimators (identifying bounded
    intervals, two unbounded rays, half-lines, or the entire real line).
    """
    q = (stats.norm.ppf(1.0 - alpha / 2.0) if critical_value is None else critical_value) ** 2
    A = denominator ** 2 - q * var_denominator
    B = -2.0 * (numerator * denominator - q * covariance)
    C = numerator ** 2 - q * var_numerator
    disc = B * B - 4.0 * A * C
    if disc < 0:
        return dict(topology="all_real" if A < 0 else "empty", low=np.nan, high=np.nan)
    if abs(A) < 1e-15:
        return dict(topology="half_line", low=np.nan, high=np.nan)
    lo, hi = sorted([(-B - np.sqrt(disc)) / (2.0 * A), (-B + np.sqrt(disc)) / (2.0 * A)])
    return dict(topology="bounded" if A > 0 else "two_unbounded_rays", low=float(lo), high=float(hi))


def cross_stage_resetting_quotient(stage_estimates: Sequence[dict], rope_margin: float = 0.15) -> list[dict]:
    """Compute same-scale Cross-Stage Resetting Quotient (CSRQ) and Fieller ratio topology across developmental stages."""
    rows = list(stage_estimates)
    endpoints = {r.get("endpoint", "single") for r in rows}
    if len(endpoints) > 1:
        raise ValueError("A single endpoint/scale is required; do not pool distinct clocks as cohorts.")
    answer = []
    for stage in sorted({r["stage"] for r in rows}):
        z = [r for r in rows if r["stage"] == stage]
        m = reml_meta(
            [r["beta"] for r in z],
            [r["se"] for r in z],
            [r["n"] for r in z],
            [r.get("df", 30) for r in z],
        )
        m.update(stage=stage, p_tost_equivalence=tost(m["pooled_beta"], m["pooled_se"], m["df"], rope_margin))
        answer.append(m)
    base = next((r for r in answer if r["stage"] in [0, "Stage0_Maternal"]), None)
    for r in answer:
        r["CSRQ"] = np.nan
        r["CSRQ_status"] = "no_stage0"
        if base:
            b, s = base["pooled_beta"], base["pooled_se"]
            critical = float(stats.t.ppf(0.975, min(base["df"], r["df"])))
            ratio = fieller_ratio(r["pooled_beta"], b, r["pooled_se"] ** 2, s * s, critical_value=critical)
            r["ratio_topology"] = ratio["topology"]
            r["CSRQ_status"] = "denominator_not_separated_from_zero"
            r["point_attenuation_percent"] = 100.0 * (1.0 - abs(r["pooled_beta"] / b)) if b else np.nan
            if abs(b) > critical * s:
                r["CSRQ"] = 100.0 * (1.0 - abs(r["pooled_beta"] / b))
                r["CSRQ_status"] = "descriptive_same_scale_attenuation"
            if r is base:
                r["CSRQ"] = 0.0
                r["CSRQ_status"] = "reference_stage"
    return answer
