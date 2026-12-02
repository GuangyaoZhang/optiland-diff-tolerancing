"""Unit tests for ISO-10110 tolerance budget reporting and RSS sensitivity ranking."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from diff_tol_optics.perturbations import ToleranceSpec
from diff_tol_optics.reporting import (
    curvature_error_to_newton_fringes,
    export_tolerance_budget_csv,
    format_iso10110_prescription_table,
    rank_sensitivity_contributors,
)
from diff_tol_optics.systems import build_system_spec


def test_newton_fringe_conversion_physics():
    """Verify exact Newton fringe formula N = |dc| * R_a^2 / lambda_mm."""
    # For delta_c = 1e-4 /mm, R_a = 10 mm, lambda = 632.8 nm -> sag = 0.5*1e-4*100 = 0.005 mm
    # 0.005 mm / (0.0006328 / 2) = 15.80278 fringes
    fringes = curvature_error_to_newton_fringes(1e-4, semi_diameter_mm=10.0, test_wavelength_nm=632.8)
    expected = (1e-4 * 100.0) / 0.0006328
    assert math.isclose(fringes, expected, rel_tol=1e-12)


def test_iso10110_prescription_table_structure():
    presc, _ = build_system_spec("cooke_triplet")
    tol = ToleranceSpec(curvature_rel_std=0.005, thickness_std_mm=0.06, decenter_std_mm=0.05, tilt_std_rad=0.0025)
    rows, md = format_iso10110_prescription_table(presc, tol, sigma_multiplier=3.0)

    assert len(rows) == len(presc.perturb_surface_indices)
    assert sum(1 for r in rows if r["is_compensator"]) == 1
    assert all(r["power_tol_fringes"] > 0.0 for r in rows)
    assert all(r["tilt_tol_arcmin"] > 0.0 for r in rows)
    assert "| Surface |" in md and "Comp. (BFD)" in md


def test_rss_sensitivity_ranking_normalization():
    fake_records = [
        {"label": "S3 tilt_x", "surface": 3, "param": "tilt_x", "max_degradation_um": 4.0},
        {"label": "S4 decenter_y", "surface": 4, "param": "decenter_y", "max_degradation_um": 3.0},
        {"label": "S1 curvature", "surface": 1, "param": "curvature", "max_degradation_um": 0.0},
    ]
    out = rank_sensitivity_contributors(fake_records, top_k=2)
    assert math.isclose(out["rss_total_degradation_um"], 5.0, rel_tol=1e-12)
    assert len(out["top_k"]) == 2
    assert out["top_k"][0]["label"] == "S3 tilt_x"
    assert math.isclose(out["top_k"][0]["rss_variance_share_pct"], 64.0, rel_tol=1e-12)
    assert math.isclose(out["top_k"][1]["rss_variance_share_pct"], 36.0, rel_tol=1e-12)
    assert np.isclose(sum(r["rss_variance_share_pct"] for r in out["all_ranked"]), 100.0)


def test_export_tolerance_budget_csv(tmp_path: Path):
    presc, _ = build_system_spec("cooke_triplet")
    tol = ToleranceSpec(curvature_rel_std=0.005, thickness_std_mm=0.06, decenter_std_mm=0.05, tilt_std_rad=0.0025)
    out_csv = export_tolerance_budget_csv(presc, tol, tmp_path / "budget.csv", sigma_multiplier=3.0)
    assert out_csv.exists()
    df = pd.read_csv(out_csv)
    assert len(df) == len(presc.perturb_surface_indices)
    assert {"surface", "radius_mm", "power_tol_fringes", "tilt_tol_arcmin", "is_compensator"}.issubset(df.columns)
    assert int(df["is_compensator"].sum()) == 1
