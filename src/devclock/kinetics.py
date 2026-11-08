"""Longitudinal family mixed-effects relaxation kinetics, profile likelihood, and mQTL bounds."""
from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple
import numpy as np
from scipy import optimize, stats

from .inference import fieller_ratio


def sufficient(X: np.ndarray, y: np.ndarray, groups: Sequence) -> dict:
    """Compute family-cluster sufficient statistics for Gaussian random-intercept mixed models."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    g = np.asarray(groups)
    ids = [np.flatnonzero(g == v) for v in np.unique(g)]
    return dict(
        X=X,
        y=y,
        groups=g,
        ids=ids,
        n=np.array([len(ii) for ii in ids]),
        xtx=np.stack([X[ii].T @ X[ii] for ii in ids]),
        xty=np.stack([X[ii].T @ y[ii] for ii in ids]),
        yty=np.array([y[ii] @ y[ii] for ii in ids]),
        sx=np.stack([X[ii].sum(axis=0) for ii in ids]),
        sy=np.array([y[ii].sum() for ii in ids]),
    )


def fit_ri(
    X: Optional[np.ndarray] = None,
    y: Optional[np.ndarray] = None,
    groups: Optional[Sequence] = None,
    counts: Optional[np.ndarray] = None,
    reml: bool = True,
    prepared: Optional[dict] = None,
) -> dict:
    """Fit exact Gaussian random-intercept mixed model ``y = X beta + u_family + e`` via ML or REML."""
    d = sufficient(X, y, groups) if prepared is None else prepared
    G = len(d["n"])
    cnt = np.ones(G) if counts is None else np.asarray(counts, float)
    n = int(cnt @ d["n"])
    p = d["X"].shape[1]
    XtX = np.einsum("g,gij->ij", cnt, d["xtx"])
    Xty = cnt @ d["xty"]
    yty = float(cnt @ d["yty"])
    sx = d["sx"]
    sy = d["sy"]
    ng = d["n"]

    def evaluate(rho: float, details: bool = False):
        f = cnt * rho / (1.0 + rho * ng)
        A = XtX - np.einsum("g,gi,gj->ij", f, sx, sx)
        q = Xty - np.einsum("g,gi,g->i", f, sx, sy)
        yy = yty - np.sum(f * sy * sy)
        sign, logdet = np.linalg.slogdet(A)
        if sign <= 0:
            return np.inf if not details else None
        try:
            b = np.linalg.solve(A, q)
        except np.linalg.LinAlgError:
            return np.inf if not details else None
        rss = max(float(yy - b @ q), 1e-20)
        df = n - p if reml else n
        ld = float(np.sum(cnt * np.log1p(rho * ng)))
        obj = 0.5 * (ld + df * np.log(rss / df) + (logdet if reml else 0.0))
        if details:
            s2 = rss / df
            return dict(
                coefficients=b,
                vcov=s2 * np.linalg.inv(A),
                sigma_e2=s2,
                sigma_family2=rho * s2,
                rho=rho,
                n_samples=n,
                n_families=int(np.sum(cnt)),
                objective=obj,
                loglik=-0.5 * (ld + n * (np.log(2.0 * np.pi * rss / n) + 1.0)),
                prepared=d,
            )
        return obj

    sol = optimize.minimize_scalar(
        lambda t: evaluate(np.exp(t)), bounds=(-14.0, 12.0), method="bounded", options={"xatol": 1e-6}
    )
    rho = float(np.exp(sol.x)) if sol.fun < evaluate(0.0) else 0.0
    answer = evaluate(rho, True)
    if answer is None:
        raise ValueError("Singular family mixed-model design.")
    return answer


def profile_exponential(
    X: np.ndarray,
    y: np.ndarray,
    groups: Sequence,
    names: list[str],
    age: np.ndarray,
    ma: np.ndarray,
    exposure_col: str = "maternal_age5",
    interaction_col: str = "maternal_age5:child_age_years",
) -> Tuple[dict, list[dict]]:
    """Profile likelihood over direct exponential decay rate ``lambda`` in a longitudinal family mixed model."""
    i = names.index(exposure_col)
    j = names.index(interaction_col)
    nuisance = np.delete(np.asarray(X, float), [i, j], axis=1)
    ma = np.asarray(ma, float) - np.mean(ma)
    age = np.asarray(age, float)
    trace: list[dict] = []

    def at(lam: float, record: bool = False) -> dict:
        predictor = ma * np.exp(-lam * age)
        fit = fit_ri(np.column_stack([nuisance, predictor]), y, groups, reml=False)
        if record:
            trace.append(
                dict(
                    lambda_per_year=float(lam),
                    loglik=float(fit["loglik"]),
                    beta_birth=float(fit["coefficients"][-1]),
                )
            )
        return fit

    grid = np.r_[-2.0, -1.0, -0.5, -0.2, 0.0, np.geomspace(0.01, 20.0, 60)]
    vals = np.array([at(v, True)["loglik"] for v in grid])
    best = int(np.argmax(vals))
    lo = grid[max(best - 1, 0)]
    hi = grid[min(best + 1, len(grid) - 1)]
    opt = optimize.minimize_scalar(lambda lam: -at(lam)["loglik"], bounds=(lo, hi), method="bounded")
    lam = float(opt.x)
    fit = at(lam, True)
    threshold = fit["loglik"] - stats.chi2.ppf(0.95, 1) / 2.0
    supported = grid[vals >= threshold]
    lower = float(supported.min()) if len(supported) else np.nan
    upper = float(supported.max()) if len(supported) else np.nan
    half = float(np.log(2.0) / lam) if lam > 0 else np.nan
    half_low = float(np.log(2.0) / upper) if upper > 0 else np.nan
    half_high = float(np.log(2.0) / lower) if lower > 0 else np.inf
    linear = fit_ri(X, y, groups, reml=False)
    klinear = X.shape[1] + 2
    kexp = (X.shape[1] - 1) + 2 + 1
    result = dict(
        lambda_per_year=lam,
        exponential_half_life_yr=half,
        exponential_half_life_ci_low=half_low,
        exponential_half_life_ci_high=half_high,
        lambda_profile_low=lower,
        lambda_profile_high=upper,
        beta_birth=float(fit["coefficients"][-1]),
        AIC_exponential=float(-2.0 * fit["loglik"] + 2.0 * kexp),
        AIC_linear=float(-2.0 * linear["loglik"] + 2.0 * klinear),
        delta_AIC_exponential_minus_linear=float(
            (-2.0 * fit["loglik"] + 2.0 * kexp) - (-2.0 * linear["loglik"] + 2.0 * klinear)
        ),
        profile_hits_lower_boundary=bool(lower == grid.min()),
        profile_hits_upper_boundary=bool(upper == grid.max()),
        status="positive_decay_profile" if lam > 0 else "growth_or_no_positive_decay",
    )
    return result, trace


def locus_kinetics_and_genetic_bound(
    beta_birth: float,
    se_birth: float,
    beta_interaction: float,
    se_interaction: float,
    cov_birth_int: Optional[float] = None,
    mqtl_r2: Optional[float] = None,
    afb_snp_r2: Optional[float] = None,
    sd_cpg: Optional[float] = None,
    sd_ma_5yr: Optional[float] = None,
) -> dict:
    """Compute local exponential-tangent half-life, linear convergence age, Fieller ratio interval
    topology, and cis-mQTL genetic confounding upper bound for a candidate locus.
    """
    b0 = float(beta_birth)
    bi = float(beta_interaction)
    has_decay = b0 * bi < 0
    ratio = fieller_ratio(
        -b0,
        bi,
        se_birth ** 2,
        se_interaction ** 2,
        -cov_birth_int if cov_birth_int is not None else 0.0,
    )
    r = dict(
        beta_birth_t0=b0,
        beta_postnatal_interaction=bi,
        relaxation_rate_per_yr=-bi / b0 if b0 != 0 else np.nan,
        imprint_half_life_yr=-math.log(2.0) * b0 / bi if has_decay else np.nan,
        imprint_half_life_definition="local_exponential_tangent_approximation",
        linear_half_effect_age_yr=-b0 / (2.0 * bi) if has_decay else np.nan,
        linear_convergence_age_yr=-b0 / bi if has_decay else np.nan,
        ratio_interval_topology=ratio["topology"],
        ratio_low=ratio["low"],
        ratio_high=ratio["high"],
        covariance_status="measured_same_fit" if cov_birth_int is not None else "missing_independence_sensitivity",
        kinetic_status="opposing_baseline_and_interaction" if has_decay else "no_positive_decay_timescale",
        max_mqtl_confounding_bias=np.nan,
    )
    if cov_birth_int is not None and bi != 0:
        g = np.array([-1.0 / bi, b0 / bi ** 2])
        v = np.array([[se_birth ** 2, cov_birth_int], [cov_birth_int, se_interaction ** 2]])
        st = float(np.sqrt(max(0.0, g @ v @ g)))
        r.update(
            imprint_half_life_se=math.log(2.0) * st,
            imprint_half_life_ci_low=r["imprint_half_life_yr"] - 1.96 * math.log(2.0) * st,
            imprint_half_life_ci_high=r["imprint_half_life_yr"] + 1.96 * math.log(2.0) * st,
        )
    if all(v is not None for v in [mqtl_r2, afb_snp_r2, sd_cpg, sd_ma_5yr]):
        if not 0.0 <= mqtl_r2 <= 1.0 or not 0.0 <= afb_snp_r2 < 1.0:
            raise ValueError("Conditional R2 values must lie in [0, 1).")
        r["max_mqtl_confounding_bias"] = float(
            math.sqrt(mqtl_r2 * afb_snp_r2 / (1.0 - afb_snp_r2)) * sd_cpg / sd_ma_5yr
        )
        r["genetic_bound_status"] = "conditional_R2_sensitivity_assumptions"
    return r


mtnr1b_kinetics_and_genetic_bound = locus_kinetics_and_genetic_bound


def compute_marginal_effect_curve(
    linear: Sequence[float],
    exponential: Sequence[float],
    linear_draws: np.ndarray,
    exp_draws: np.ndarray,
    t: np.ndarray,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Evaluate marginal exposure effect trajectory beta(t) across age grid t under linear and
    direct exponential relaxation models with 95% confidence bands from parameter draws.
    """
    t = np.asarray(t, float)
    ld = np.asarray(linear_draws, float)
    ed = np.asarray(exp_draws, float)
    lin = ld[:, 0, None] + ld[:, 1, None] * t
    ex = ed[:, 0, None] * np.exp(-ed[:, 1, None] * t)
    return [
        (name, point, np.quantile(draw, [0.025, 0.975], axis=0))
        for name, point, draw in [
            ("linear", linear[0] + linear[1] * t, lin),
            ("exponential", exponential[0] * np.exp(-exponential[1] * t), ex),
        ]
    ]


compute_marginal_maternal_effect_curve = compute_marginal_effect_curve
