"""Tolerance-Aware Differentiable Optical Design built on Optiland."""

from diff_tol_optics.compensator import (
    apply_focus_shift,
    compute_optimal_focus_shift,
    polychromatic_rms_spot,
)
from diff_tol_optics.optimizer import OptimizationConfig, OptimizationResult, run_optimization
from diff_tol_optics.perturbations import PerturbationDraw, ToleranceSpec
from diff_tol_optics.systems import LensPrescription, build_system_spec

__all__ = [
    "LensPrescription",
    "OptimizationConfig",
    "OptimizationResult",
    "PerturbationDraw",
    "ToleranceSpec",
    "apply_focus_shift",
    "build_system_spec",
    "compute_optimal_focus_shift",
    "polychromatic_rms_spot",
    "run_optimization",
]
