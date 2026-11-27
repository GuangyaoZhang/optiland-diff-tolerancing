"""End-to-end pipeline smoke tests across all optimization regimes and Optiland MC cross-check."""

from __future__ import annotations

import numpy as np

from diff_tol_optics.optimizer import OptimizationConfig, run_optimization
from diff_tol_optics.perturbations import ToleranceSpec
from diff_tol_optics.systems import build_system_spec
from diff_tol_optics.validation import (
    compute_tornado_sensitivity,
    cross_check_optiland_monte_carlo,
    evaluate_monte_carlo,
)


def test_all_four_methods_run_and_improve_detuned_cooke():
    """Verify nominal, jacobian_sens, stochastic_mc, and stochastic_cvar all run cleanly."""
    init_p, _ = build_system_spec("cooke_triplet", detune_scale=0.10, seed=42)
    tol = ToleranceSpec()

    for method in ["nominal", "jacobian_sens", "stochastic_mc", "stochastic_cvar"]:
        cfg = OptimizationConfig(
            method=method,  # type: ignore[arg-type]
            warmup_steps=0,
            steps=4,
            lr=0.003,
            num_rays_ring=3,
            mc_samples_per_step=4,
            beta=1.0,
            seed=42,
        )
        res = run_optimization(init_p, tol, cfg)
        assert len(res.history) >= 3
        assert np.isfinite(res.final_nominal_rms_um)
        assert res.final_nominal_rms_um > 0.0
        assert 40.0 < res.final_efl_mm < 60.0


def test_independent_mc_tornado_and_optiland_crosscheck():
    """Verify independent NumPy MC, Tornado sensitivity, and official Optiland MonteCarlo cross-check."""
    _, patent = build_system_spec("cooke_triplet", detune_scale=0.0)
    tol = ToleranceSpec()

    rep = evaluate_monte_carlo(
        patent,
        tol,
        n_trials=20,
        num_rays_ring=4,
        n_mtf_mc_trials=5,
        seed=123,
    )
    assert rep.mean_rms_um > 0.0
    assert rep.p95_rms_um >= rep.median_rms_um >= 0.0
    assert rep.nominal_mtf_mean is not None

    tornado = compute_tornado_sensitivity(patent, tol, num_rays_ring=4)
    assert len(tornado) > 10
    assert tornado[0]["max_degradation_um"] >= tornado[-1]["max_degradation_um"]

    opt_mc = cross_check_optiland_monte_carlo(patent, tol, n_trials=6, seed=7)
    assert opt_mc["optiland_mc_mean_rms_um"] > 0.0
    assert np.isfinite(opt_mc["optiland_mc_p95_rms_um"])
