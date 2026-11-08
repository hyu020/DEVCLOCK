"""Unit test suite for the DEVCLOCK v2.0.1 package."""

from __future__ import annotations
import unittest
import numpy as np

from devclock import (
    bayesian_random_effects,
    cabrp_score,
    calibrate_cabrp_prediction_intervals,
    conformal_order_statistic,
    cross_stage_resetting_quotient,
    decompose_probe_loss_slope,
    domain_shift_calibration_analysis,
    exposure_slope_identity,
    fieller_ratio,
    fit_ri,
    horvath_inv,
    horvath_link,
    locus_kinetics_and_genetic_bound,
    low_rank_reference,
    precision_weighted_wild_t_bootstrap,
    profile_exponential,
    regression,
    reml_meta,
    score_lowrank,
    tost,
)
from devclock.scoring import fit_reference


class TestDEVCLOCKPackage(unittest.TestCase):
    """Comprehensive verification of CABRP scoring, calibration, inference, and kinetics."""

    def test_cabrp_and_lowrank_scoring(self) -> None:
        rng = np.random.default_rng(101)
        p_probes, n_ref, n_test = 40, 200, 80
        f_ref = rng.normal(size=(3, n_ref))
        load = rng.normal(0.0, 0.08, size=(p_probes, 3))
        mu_true = rng.uniform(0.2, 0.8, size=p_probes)
        x_ref = mu_true[:, None] + load @ f_ref + rng.normal(0.0, 0.02, size=(p_probes, n_ref))

        f_test = rng.normal(size=(3, n_test))
        x_test_full = mu_true[:, None] + load @ f_test + rng.normal(0.0, 0.02, size=(p_probes, n_test))
        weights = rng.normal(0.0, 0.5, size=p_probes)
        intercept = 1.25
        full_scores = intercept + weights @ x_test_full

        x_test_masked = x_test_full.copy()
        mask = rng.uniform(size=x_test_masked.shape) < 0.15
        x_test_masked[mask] = np.nan

        ref_mean, ref_cov, meta = fit_reference(x_ref, shrinkage=0.15)
        self.assertEqual(meta["unsupported_probes"], 0)
        res = cabrp_score(x_test_masked, weights, intercept=intercept, ref_mean=ref_mean, ref_cov=ref_cov)

        self.assertEqual(len(res.cabrp_score), n_test)
        self.assertTrue(np.all(np.isfinite(res.cabrp_score)))
        self.assertTrue(np.all(res.cabrp_var >= 0.0))

        rmse_cabrp = float(np.sqrt(np.mean((res.cabrp_score - full_scores) ** 2)))
        ret = res.dwr_retained
        rmse_dwr = float(np.sqrt(np.mean((res.dwr_score[ret] - full_scores[ret]) ** 2)))
        self.assertLess(rmse_cabrp, rmse_dwr)

        mu_lr, sup_lr, F_lr, D_lr, _ = low_rank_reference(x_ref, rank=3, shrinkage=0.15)
        y_lr, var_lr, unsup = score_lowrank(x_test_masked, weights, intercept, mu_lr, sup_lr, F_lr, D_lr)
        self.assertTrue(np.all(np.isfinite(y_lr)))
        self.assertTrue(np.all(var_lr >= 0.0))
        self.assertTrue(np.all(unsup == 0.0))

    def test_exposure_slope_identity_and_decomposition(self) -> None:
        rng = np.random.default_rng(202)
        n = 150
        x = rng.normal(size=n)
        cov = rng.normal(size=(n, 2))
        full = 0.25 * x + cov @ np.array([0.4, -0.2]) + rng.normal(0.0, 0.5, size=n)
        pred = full + 0.08 * x + rng.normal(0.0, 0.1, size=n)
        lhs, rhs = exposure_slope_identity(x, full, pred, covariates=cov)
        self.assertAlmostEqual(lhs, rhs, places=12)

        dwr = pred + rng.normal(0.0, 0.3, size=n)
        dwr[:15] = np.nan
        dwr_cent = pred + rng.normal(0.0, 0.1, size=n)
        dwr_cent[:15] = np.nan
        dec = decompose_probe_loss_slope(full, dwr, dwr_cent, pred, x, covariates=cov)
        self.assertAlmostEqual(dec["decomposition_error"], 0.0, places=12)

    def test_calibration_and_conformal_intervals(self) -> None:
        ages = np.array([0.0, 5.0, 15.0, 25.0, 45.0])
        eta = horvath_link(ages)
        ages_back = horvath_inv(eta)
        np.testing.assert_allclose(ages, ages_back, atol=1e-12)

        rng = np.random.default_rng(303)
        n = 120
        ga = rng.normal(39.5, 1.2, size=n)
        exp = rng.normal(0.0, 1.0, size=n)
        ga = ga - 0.25 * exp
        pred = 12.0 + 0.70 * ga + 0.02 * exp + rng.normal(0.0, 0.4, size=n)
        cal = domain_shift_calibration_analysis(pred, ga, exp, clock_type="linear_ga")
        self.assertAlmostEqual(cal["omitted_slope_identity_error"], 0.0, places=12)

        scores = np.abs(rng.normal(size=100))
        q = conformal_order_statistic(scores, alpha=0.05)
        self.assertTrue(np.isfinite(q) and q > 0)
        pi = calibrate_cabrp_prediction_intervals(
            pred=np.zeros(10),
            var=np.full(10, 0.04),
            mahal_ratio=np.ones(10),
            n_ref=200,
            n_obs=50,
            calib_scores=scores,
        )
        self.assertTrue(np.all(pi["high"] > pi["low"]))

    def test_inference_meta_and_resetting_quotient(self) -> None:
        rng = np.random.default_rng(404)
        n_fams = 30
        clusters = np.repeat(np.arange(n_fams), 4)
        n = len(clusters)
        exp = rng.normal(size=n)
        cov = rng.normal(size=(n, 2))
        y = 0.15 * exp + cov @ np.array([0.2, -0.1]) + np.repeat(rng.normal(0, 0.3, n_fams), 4) + rng.normal(0, 0.5, n)
        s2 = rng.uniform(0.01, 0.05, size=n)

        reg = regression(y, exp, covariates=cov, cluster_id=clusters)
        self.assertEqual(reg["se_method"], "CR1_cluster_t")

        wb = precision_weighted_wild_t_bootstrap(
            y, exp, covariates=cov, sample_imputation_var=s2, cluster_id=clusters, n_boot=199, seed=42
        )
        self.assertTrue(0.0 < wb["p_wild_t"] <= 1.0)
        self.assertLess(wb["ci_95_low"], wb["ci_95_high"])

        betas = np.array([0.01, -0.02, 0.015, -0.005, 0.008])
        ses = np.array([0.04, 0.05, 0.035, 0.045, 0.04])
        meta = reml_meta(betas, ses, n=[100] * 5)
        self.assertEqual(meta["meta_method"], "REML_mHKSJ")
        p_eq = tost(meta["pooled_beta"], meta["pooled_se"], meta["df"], margin=0.15)
        self.assertLess(p_eq, 0.05)

        bayes = bayesian_random_effects(betas, ses, margins=(0.15, 0.20))
        self.assertGreater(bayes["rope_0.15"], 0.80)
        self.assertGreater(bayes["BF01"], 1.0)

        stage_rows = [
            dict(stage="Stage0_Maternal", beta=0.45, se=0.04, n=200),
            dict(stage="Stage0_Maternal", beta=0.42, se=0.04, n=180),
            dict(stage="Stage0_Maternal", beta=0.44, se=0.04, n=220),
            dict(stage="Stage2_Neonatal", beta=0.01, se=0.03, n=400),
            dict(stage="Stage2_Neonatal", beta=-0.01, se=0.03, n=350),
            dict(stage="Stage2_Neonatal", beta=0.005, se=0.03, n=380),
        ]
        csrq = cross_stage_resetting_quotient(stage_rows, rope_margin=0.15)
        neo = [r for r in csrq if r["stage"] == "Stage2_Neonatal"][0]
        self.assertGreater(neo["CSRQ"], 90.0)

    def test_longitudinal_kinetics_and_fieller(self) -> None:
        rng = np.random.default_rng(505)
        n_fams = 35
        groups = np.repeat(np.arange(n_fams), 3)
        age = np.tile(np.array([0.0, 2.0, 5.0]), n_fams)
        ma = np.repeat(rng.normal(size=n_fams), 3)
        u = np.repeat(rng.normal(0.0, 0.02, size=n_fams), 3)
        y = 0.30 + 0.045 * ma * np.exp(-0.40 * age) - 0.003 * age + u + rng.normal(0.0, 0.01, size=len(age))
        X = np.column_stack([np.ones_like(age), age, ma, ma * age])
        names = ["Intercept", "child_age_years", "maternal_age5", "maternal_age5:child_age_years"]

        prof, trace = profile_exponential(X, y, groups, names, age, ma)
        self.assertGreater(prof["lambda_per_year"], 0.0)
        self.assertTrue(np.isfinite(prof["exponential_half_life_yr"]))
        self.assertGreater(len(trace), 10)

        kin = locus_kinetics_and_genetic_bound(
            beta_birth=0.042,
            se_birth=0.008,
            beta_interaction=-0.016,
            se_interaction=0.004,
            cov_birth_int=-1e-5,
            mqtl_r2=0.05,
            afb_snp_r2=0.002,
            sd_cpg=0.05,
            sd_ma_5yr=1.1,
        )
        self.assertGreater(kin["imprint_half_life_yr"], 0.0)
        self.assertLess(kin["max_mqtl_confounding_bias"], 0.01)
        f_set = fieller_ratio(0.042, 0.016, 0.008 ** 2, 0.004 ** 2)
        self.assertEqual(f_set["topology"], "bounded")


if __name__ == "__main__":
    unittest.main()
