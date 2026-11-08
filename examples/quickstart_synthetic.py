"""Quickstart demonstration of DEVCLOCK v2.0.2 on synthetic methylation data."""

from __future__ import annotations
import numpy as np

from devclock import (
    bayesian_random_effects,
    cabrp_score,
    calibrate_cabrp_prediction_intervals,
    cross_stage_resetting_quotient,
    decompose_probe_loss_slope,
    domain_shift_calibration_analysis,
    exposure_slope_identity,
    locus_kinetics_and_genetic_bound,
    precision_weighted_wild_t_bootstrap,
    profile_exponential,
    reml_meta,
    tost,
)
from devclock.scoring import fit_reference


def main() -> None:
    print("DEVCLOCK 2.0.2 -- Quickstart Synthetic Benchmark")
    print("-" * 64)

    rng = np.random.default_rng(2026)
    p_probes, n_ref, n_cohort = 60, 250, 180

    # 1. Reference panel and CABRP missing-probe recovery
    f_ref = rng.normal(size=(4, n_ref))
    loadings = rng.normal(0.0, 0.07, size=(p_probes, 4))
    mu_ref_true = rng.uniform(0.15, 0.85, size=p_probes)
    x_ref = mu_ref_true[:, None] + loadings @ f_ref + rng.normal(0.0, 0.02, size=(p_probes, n_ref))
    ref_mean, ref_cov, _ = fit_reference(x_ref, shrinkage=0.15)

    exposure = rng.normal(0.0, 1.0, size=n_cohort)
    f_target = rng.normal(size=(4, n_cohort)) + 0.15 * exposure[None, :]
    x_full = mu_ref_true[:, None] + loadings @ f_target + rng.normal(0.0, 0.02, size=(p_probes, n_cohort))
    weights = rng.normal(0.0, 0.4, size=p_probes)
    intercept = 10.0
    score_full = intercept + weights @ x_full

    x_masked = x_full.copy()
    missing_mask = rng.uniform(size=x_masked.shape) < 0.18
    x_masked[missing_mask] = np.nan

    res = cabrp_score(x_masked, weights, intercept=intercept, ref_mean=ref_mean, ref_cov=ref_cov)
    ret = res.dwr_retained
    rmse_cabrp = float(np.sqrt(np.mean((res.cabrp_score - score_full) ** 2)))
    rmse_dwr = float(np.sqrt(np.mean((res.dwr_score[ret] - score_full[ret]) ** 2)))
    print("\n1. Missing-probe clock score recovery (18% random probe dropout):")
    print(f"   DWR retained sample fraction         : {100.0 * ret.mean():.1f}%")
    print(f"   Legacy DWR RMSE (retained samples)   : {rmse_dwr:.4f}")
    print(f"   CABRP RMSE (100% of samples)         : {rmse_cabrp:.4f}")
    print(f"   Mean-shift vs bio-variance ratio     : {res.instability_amplification_ratio:.1f}x")

    # 2. Exact exposure-slope identity & 3-way decomposition
    lhs, rhs = exposure_slope_identity(exposure, score_full, res.cabrp_score)
    dec = decompose_probe_loss_slope(
        score_full, res.dwr_score, res.dwr_centered_score, res.cabrp_score, exposure
    )
    print("\n2. Exposure-slope identifiability & 3-way perturbation decomposition:")
    print(f"   Slope shift identity |LHS - RHS|     : {abs(lhs - rhs):.2e}")
    print(f"   DWR total slope shift (SE units)     : {dec['delta_total_dwr_se']:+.3f} SE")
    print(f"   CABRP total slope shift (SE units)   : {dec['delta_cabrp_total_se']:+.3f} SE")

    # 3. Parametric single-sample prediction intervals (no calibration scores)
    pi = calibrate_cabrp_prediction_intervals(
        pred=res.cabrp_score,
        var=res.cabrp_var,
        mahal_ratio=np.ones(n_cohort),
        n_ref=n_ref,
        n_obs=(~missing_mask).sum(axis=0),
    )
    emp_cov = float(np.mean((score_full >= pi["low"]) & (score_full <= pi["high"])))
    print("\n3. Parametric scale-adjusted 95% prediction intervals:")
    print(f"   Empirical coverage on masked truth   : {100.0 * emp_cov:.1f}%")

    # 4. Domain-shift calibration & precision-weighted wild cluster bootstrap-t
    clusters = np.repeat(np.arange(n_cohort // 3), 3)
    ga = rng.normal(39.0, 1.2, size=n_cohort) - 0.20 * exposure
    cal = domain_shift_calibration_analysis(res.cabrp_score, ga, exposure, cluster_id=clusters)
    wb = precision_weighted_wild_t_bootstrap(
        res.cabrp_score,
        exposure,
        covariates=ga[:, None],
        sample_imputation_var=res.cabrp_var,
        cluster_id=clusters,
        n_boot=399,
        seed=42,
    )
    print("\n4. Domain-shift calibration & precision-weighted wild bootstrap-t:")
    print(f"   Omitted-slope identity error         : {abs(cal['omitted_slope_identity_error']):.2e}")
    print(f"   Wild-t slope estimate                : {wb['estimate']:+.4f} (SE = {wb['se']:.4f}, P = {wb['p_wild_t']:.3f})")

    # 5. REML + mHKSJ meta-analysis, TOST equivalence, Bayesian ROPE, and CSRQ
    stage_rows = [
        dict(stage="Stage0_Maternal", beta=0.44, se=0.05, n=180),
        dict(stage="Stage0_Maternal", beta=0.39, se=0.05, n=210),
        dict(stage="Stage0_Maternal", beta=0.42, se=0.05, n=195),
        dict(stage="Stage2_Neonatal", beta=0.012, se=0.028, n=320),
        dict(stage="Stage2_Neonatal", beta=-0.008, se=0.025, n=410),
        dict(stage="Stage2_Neonatal", beta=0.004, se=0.030, n=290),
    ]
    csrq = cross_stage_resetting_quotient(stage_rows, rope_margin=0.15)
    neo = [r for r in csrq if r["stage"] == "Stage2_Neonatal"][0]
    bayes = bayesian_random_effects([0.012, -0.008, 0.004], [0.028, 0.025, 0.030], margins=(0.15,))
    print("\n5. Cross-stage resetting & equivalence inference:")
    print(f"   Neonatal pooled beta (REML-mHKSJ)    : {neo['pooled_beta']:+.4f} (SE = {neo['pooled_se']:.4f})")
    print(f"   TOST equivalence P (|beta| < 0.15)   : {neo['p_tost_equivalence']:.4f}")
    print(f"   Bayesian ROPE P(|beta| <= 0.15)      : {100.0 * bayes['rope_0.15']:.1f}% (BF01 = {bayes['BF01']:.2f})")
    print(f"   Cross-Stage Resetting Quotient (CSRQ): {neo['CSRQ']:.1f}%")

    # 6. Longitudinal relaxation kinetics
    n_fams = 40
    fam_ids = np.repeat(np.arange(n_fams), 3)
    ages = np.tile(np.array([0.0, 2.5, 5.0]), n_fams)
    ma = np.repeat(rng.normal(size=n_fams), 3)
    u_fam = np.repeat(rng.normal(0.0, 0.02, size=n_fams), 3)
    y_cpg = 0.25 + 0.042 * ma * np.exp(-0.38 * ages) - 0.003 * ages + u_fam + rng.normal(0.0, 0.012, size=len(ages))
    X_des = np.column_stack([np.ones_like(ages), ages, ma, ma * ages])
    names = ["Intercept", "child_age_years", "maternal_age5", "maternal_age5:child_age_years"]
    prof, _ = profile_exponential(X_des, y_cpg, fam_ids, names, ages, ma)
    kin = locus_kinetics_and_genetic_bound(0.042, 0.007, -0.015, 0.004, cov_birth_int=-1e-5, mqtl_r2=0.05, afb_snp_r2=0.002, sd_cpg=0.05, sd_ma_5yr=1.1)
    print("\n6. Longitudinal relaxation profile likelihood & cis-mQTL bound:")
    print(f"   Direct exponential decay rate lambda : {prof['lambda_per_year']:.3f} /yr (half-life = {prof['exponential_half_life_yr']:.2f} yr)")
    print(f"   Local tangent half-life              : {kin['imprint_half_life_yr']:.2f} yr")
    print(f"   Max cis-mQTL confounding bias        : {kin['max_mqtl_confounding_bias']:.5f}")
    print("-" * 64)


if __name__ == "__main__":
    main()
