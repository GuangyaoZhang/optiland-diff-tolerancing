"""Tolerance-Aware Differentiable Optical Design built on Optiland."""

from diff_tol_optics.compensator import (
    apply_focus_shift,
    compute_optimal_focus_shift,
    polychromatic_rms_spot,
)
from diff_tol_optics.optimizer import OptimizationConfig, OptimizationResult, run_optimization
from diff_tol_optics.perturbations import PerturbationDraw, ToleranceSpec
from diff_tol_optics.reporting import (
    curvature_error_to_newton_fringes,
    export_tolerance_budget_csv,
    format_iso10110_prescription_table,
    rank_sensitivity_contributors,
)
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
    "curvature_error_to_newton_fringes",
    "export_tolerance_budget_csv",
    "format_iso10110_prescription_table",
    "polychromatic_rms_spot",
    "rank_sensitivity_contributors",
    "run_optimization",
]
