# DEVCLOCK: Developmental & Cross-Platform Epigenetic Clock Calibration Framework

**Version:** 2.0.2

**Author:** Huichuan Yu (`yuhch5@mail.sysu.edu.cn`), The Sixth Affiliated Hospital, Sun Yat-sen University

**License:** MIT

## Overview

`DEVCLOCK` is a dual-language (Python and R) methodological package for cross-platform epigenetic clock scoring, missing-probe uncertainty calibration, domain-shift correction, and longitudinal family mixed-effects kinetics.

When DNA methylation clocks are applied across microarray platforms (such as Illumina HM27, HM450, EPIC v1, EPIC v2, and MSA) or across developmental stages (placenta, neonatal cord blood, and pediatric blood/saliva), standard scoring workflows encounter three structural distortions:

1. **Missing-probe mean-shift instability in Direct Weight Rescaling (DWR):** Rescaling observed weights without centering on reference probe expectations injects sample-specific offsets proportional to $\sum_{j \in M_i} w_j^2 \mu_j^2$, inflating score RMSE and distorting downstream exposure slopes.
2. **Proportional domain-shift and non-linear link compression:** Subtracting chronological or gestational age ($C_i - G_i$) when the calibration slope $\alpha_1 \neq 1$ leaks exposure鈥揳ge collinearity $(\alpha_1 - 1)\gamma$ into naive age-acceleration regressions.
3. **Uncalibrated single-sample imputation uncertainty:** Conditional Gaussian variances $w_M^\top \Sigma_{M|O} w_M$ ignore finite-reference estimation noise and sample-specific cross-cohort shift.

`DEVCLOCK` provides four modules for these analyses:

* **Covariance-Anchored Bayesian Ridge Projection (`cabrp_score`, `low_rank_reference`, `score_lowrank`):** Separates reference probe expectations $\mu_{\text{ref}}$ from biological deviations, projects missing probe deviations from observed probes via shrinkage covariance $\Sigma_{\text{ref}}$, and outputs sample-specific conditional variances $s_i^2$.
* **Mahalanobis & Split-Conformal Interval Calibration (`calibrate_cabrp_prediction_intervals`, `exposure_slope_identity`, `decompose_probe_loss_slope`):** Scales conditional variances by observed-probe Mahalanobis energy and finite-reference factors, and decomposes probe-loss slope shifts into mean-shift, covariance projection, and sample-exclusion components.
* **Domain-Shift Calibration & Robust Multi-Cohort Inference (`domain_shift_calibration_analysis`, `precision_weighted_wild_t_bootstrap`, `reml_meta`, `tost`, `bayesian_random_effects`, `cross_stage_resetting_quotient`):** Provides inverse-link linearization (`horvath_link`, `horvath_inv`), HC3/CR1 robust regression, Webb 6-point wild cluster bootstrap-t, REML + mHKSJ meta-analysis, TOST equivalence testing, hierarchical Bayesian ROPE/$\text{BF}_{01}$ quadrature, and Fieller confidence sets.
* **Longitudinal Relaxation Kinetics (`sufficient`, `fit_ri`, `profile_exponential`, `locus_kinetics_and_genetic_bound`):** Concentrates Gaussian family random-intercept likelihoods to profile direct exponential decay rates $\lambda$, local tangent half-lives $t_{1/2}$, and cis-mQTL confounding bounds.

---

## Companion Ecosystem

`DEVCLOCK` integrates directly with the `MethylOmni` R package ecosystem and `EVG`:

* **[MethylOmni](https://github.com/hyu020/MethylOmni):** Unified R biomarker engine (`compute_clock_v2()`, `compute_clocks_v2()`) with 70+ epigenetic clocks.
* **[MethylOmniData](https://github.com/hyu020/MethylOmniData):** Companion reference weight and training covariance tables.
* **[EVG](https://github.com/hyu020/EVG):** Exposure-Visibility Geometry (`evg`) for cross-fitted U-statistic quadratic energy, clock subspace visibility, and Schur missing-probe coherence bounds.

---

## Installation

### Python Installation

```bash
git clone https://github.com/hyu020/DEVCLOCK.git
cd DEVCLOCK
pip install -e .
```

### Conda Environment

```bash
conda env create -f environment.yml
conda activate devclock-env
```

### Docker Container

```bash
docker build -t devclock:2.0.2 .
docker run --rm devclock:2.0.2
```

### R Module Usage

The R implementations in `R/` (`cabrp_scoring.R`, `calibration_inference.R`, `kinetics.R`) depend only on base R (`stats`, `MASS`, `nlme`) and can be sourced directly or invoked via `MethylOmni::compute_clock_v2()`:

```r
source("R/cabrp_scoring.R")
source("R/calibration_inference.R")
source("R/kinetics.R")
```

---

## Quickstart

Run the end-to-end synthetic benchmark:

```bash
python examples/quickstart_synthetic.py
```

Or in Python:

```python
import numpy as np
from devclock import (
    cabrp_score,
    calibrate_cabrp_prediction_intervals,
    domain_shift_calibration_analysis,
    precision_weighted_wild_t_bootstrap,
)
from devclock.scoring import fit_reference

rng = np.random.default_rng(42)
X_ref = rng.uniform(0.2, 0.8, size=(50, 200))
ref_mean, ref_cov, _ = fit_reference(X_ref, shrinkage=0.15)

X_target = rng.uniform(0.2, 0.8, size=(50, 120))
X_target[rng.uniform(size=X_target.shape) < 0.15] = np.nan
weights = rng.normal(0.0, 0.3, size=50)

res = cabrp_score(X_target, weights, intercept=5.0, ref_mean=ref_mean, ref_cov=ref_cov)
pi = calibrate_cabrp_prediction_intervals(
    pred=res.cabrp_score,
    var=res.cabrp_var,
    mahal_ratio=np.ones(120),
    n_ref=200,
    n_obs=np.isfinite(X_target).sum(axis=0),
)
```

---

## Documentation & Tutorials

* **R Markdown Guide:** [`vignettes/DEVCLOCK.Rmd`](vignettes/DEVCLOCK.Rmd)
* **User Guide:** [`docs/DEVCLOCK_User_Guide.md`](docs/DEVCLOCK_User_Guide.md)
* **Jupyter Tutorial:** [`notebooks/DEVCLOCK_Workflow_Tutorial.ipynb`](notebooks/DEVCLOCK_Workflow_Tutorial.ipynb)

---

## Running Unit Tests

```bash
python -m unittest discover -s tests -v
```

---

## Citation

If you use `DEVCLOCK` in your research, please cite:

> Yu, H. (2026). *DEVCLOCK: Developmental and Cross-Platform Epigenetic Clock Calibration Framework* (Version 2.0.2). GitHub: https://github.com/hyu020/DEVCLOCK.

## Prediction interval interpretation

Without calibration scores, intervals use the stated parametric scale adjustment
and t critical value; they are not split-conformal intervals. For split conformal
calibration, supply held-out nonconformity scores
`abs(full_score - reconstructed_score) / scaled_sd`, computed with the same
fixed reference and scaling rule as the target. Calibration and target samples
must be exchangeable. The quantile is the order statistic at
`ceil((n_cal + 1) * (1 - alpha))`, without interpolation. If its rank exceeds
the calibration sample size, the interval is unbounded wherever conditional
variance is positive. Zero conditional variance gives zero width in the fixed
reference model; this does not account for reference estimation or domain shift.
R and Python use the same rule in version 2.0.2. A single simulation's observed
coverage is illustrative, not proof of coverage in a new cohort.

## Prediction interval interpretation

Without calibration scores, intervals use the stated parametric scale adjustment
and t critical value; they are not split-conformal intervals. For split conformal
calibration, supply held-out nonconformity scores
`abs(full_score - reconstructed_score) / scaled_sd`, computed with the same
fixed reference and scaling rule as the target. Calibration and target samples
must be exchangeable. The quantile is the order statistic at
`ceil((n_cal + 1) * (1 - alpha))`, without interpolation. If its rank exceeds
the calibration sample size, the interval is unbounded wherever conditional
variance is positive. Zero conditional variance gives zero width in the fixed
reference model; this does not account for reference estimation or domain shift.
R and Python use the same rule in version 2.0.2. A single simulation's observed
coverage is illustrative, not proof of coverage in a new cohort.
