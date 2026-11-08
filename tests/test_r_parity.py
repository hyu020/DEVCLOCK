"""Compare R and Python conformal intervals on the same deterministic inputs."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import numpy as np
from devclock import conformal_order_statistic, calibrate_cabrp_prediction_intervals


class TestConformalParity(unittest.TestCase):
    @unittest.skipUnless(shutil.which("Rscript") or os.environ.get("DEVCLOCK_RSCRIPT"), "Rscript is not available")
    def test_r_python_intervals_and_small_calibration_sets(self):
        rscript = os.environ.get("DEVCLOCK_RSCRIPT") or shutil.which("Rscript")
        root = Path(__file__).resolve().parents[1]
        source = str(root / "R" / "cabrp_scoring.R").replace("\\", "/")
        for n in (0, 3, 20, 100):
            for alpha in (.05, .01, .2):
                scores = np.arange(1, n + 1, dtype=float)
                expected = calibrate_cabrp_prediction_intervals(
                    pred=np.array([0., 1.]), var=np.array([1., 0.]), mahal_ratio=np.array([1., 2.]),
                    n_ref=200, n_obs=np.array([50., 20.]), calib_scores=scores, alpha=alpha)
                code = (f"source({json.dumps(source)}); "
                        f"z<-calibrate_cabrp_prediction_intervals(c(0,1),c(1,0),c(1,2),200,c(50,20),seq_len({n}),{alpha}); "
                        "cat(paste(format(c(z$q[1],z$ci95_cal_low,z$ci95_cal_high),digits=17),collapse=','))")
                out = subprocess.run([rscript, "--vanilla", "-e", code], text=True, capture_output=True, check=True)
                actual = np.array([float(v) for v in out.stdout.strip().split(",")])
                target = np.r_[conformal_order_statistic(scores, alpha), expected["low"], expected["high"]]
                np.testing.assert_allclose(actual, target, atol=1e-12, rtol=1e-12)

    def test_alpha_validation_and_zero_conditional_variance(self):
        for alpha in (0., 1., -1., np.nan):
            with self.assertRaises(ValueError):
                calibrate_cabrp_prediction_intervals(0., 1., 1., 200, 50, alpha=alpha)
        result = calibrate_cabrp_prediction_intervals(np.array([0., 1.]), np.array([1., 0.]), 1., 200, 50,
                                                    calib_scores=np.array([]))
        self.assertTrue(np.isinf(result["half_width"][0]))
        self.assertEqual(result["half_width"][1], 0.)


if __name__ == "__main__":
    unittest.main()
