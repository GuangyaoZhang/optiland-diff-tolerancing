"""Optical-shop ISO-10110 tolerance budget formatting and RSS sensitivity Pareto analysis."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from diff_tol_optics.perturbations import ToleranceSpec
from diff_tol_optics.systems import LensPrescription


def curvature_error_to_newton_fringes(
    delta_c_inv_mm: float,
    semi_diameter_mm: float,
    test_wavelength_nm: float = 632.8,
) -> float:
    """Convert surface curvature tolerance |delta_c| (1/mm) to ISO-10110 Newton test-plate fringes.

    For a spherical surface of clear semi-diameter R_a, sag change delta_z = 0.5 * delta_c * R_a^2.
    One Newton fringe corresponds to lambda / 2 sag difference:
        N_fringes = (0.5 * |delta_c| * R_a^2) / (lambda / 2) = |delta_c| * R_a^2 / lambda_mm.
    """
    wl_mm = test_wavelength_nm * 1e-6
    return float(abs(delta_c_inv_mm) * (semi_diameter_mm**2) / wl_mm)


def format_iso10110_prescription_table(
    presc: LensPrescription,
    tol_spec: ToleranceSpec,
    sigma_multiplier: float = 3.0,
    test_wavelength_nm: float = 632.8,
) -> tuple[list[dict[str, Any]], str]:
    """Build an optical-shop ISO-10110 tolerance budget table (rows + GitHub Markdown).

    Reports +/- (sigma_multiplier * sigma) manufacturing limits per surface:
      - Nominal radius R (mm) and test-plate power tolerance in Newton fringes (@632.8 nm)
      - Nominal axial thickness t (mm) and +/- delta_t (mm)
      - Surface decenter +/- delta_xy (um) and tilt +/- delta_tilt (arcmin & mrad)
    """
    curv_map = {
        idx: float(presc.curvatures[k]) for k, idx in enumerate(presc.active_curvature_indices)
    }
    thick_map = {
        idx: float(presc.thicknesses[k]) for k, idx in enumerate(presc.active_thickness_indices)
    }
    c_stds = tol_spec.curvature_std_vector(presc)
    t_stds = tol_spec.thickness_std_vector(presc)
    d_stds = tol_spec.decenter_std_vector(presc)
    r_stds = tol_spec.tilt_std_vector(presc)

    rows: list[dict[str, Any]] = []
    for pos, s_idx in enumerate(presc.perturb_surface_indices):
        c_val = curv_map.get(s_idx, 0.0)
        radius_mm = float("inf") if abs(c_val) < 1e-12 else 1.0 / c_val
        t_val = thick_map.get(s_idx, 0.0)
        sd_mm = float(presc.semi_diameters_mm.get(s_idx, 8.0))

        dc_lim = sigma_multiplier * float(c_stds[pos])
        fringes = curvature_error_to_newton_fringes(dc_lim, sd_mm, test_wavelength_nm)
        dt_lim_mm = sigma_multiplier * float(t_stds[pos])
        dxy_lim_um = sigma_multiplier * float(d_stds[pos]) * 1000.0
        tilt_lim_mrad = sigma_multiplier * float(r_stds[pos]) * 1000.0
        tilt_lim_arcmin = math.degrees(sigma_multiplier * float(r_stds[pos])) * 60.0

        rows.append(
            {
                "surface": int(s_idx),
                "radius_mm": radius_mm,
                "thickness_mm": t_val,
                "semi_diameter_mm": sd_mm,
                "power_tol_fringes": fringes,
                "thickness_tol_mm": dt_lim_mm,
                "decenter_tol_um": dxy_lim_um,
                "tilt_tol_mrad": tilt_lim_mrad,
                "tilt_tol_arcmin": tilt_lim_arcmin,
                "is_compensator": (s_idx == presc.bfd_surface_index),
            }
        )

    lines = [
        f"| Surface | Radius (mm) | Thickness (mm) | Semi-Dia (mm) | Power Tol (±{sigma_multiplier:g}σ Fringes) | Thick Tol (±mm) | Decenter (±µm) | Tilt (±arcmin) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        rad_s = "∞" if math.isinf(r["radius_mm"]) else f"{r['radius_mm']:.3f}"
        thk_tol = "Comp. (BFD)" if r["is_compensator"] else f"±{r['thickness_tol_mm']:.3f}"
        lines.append(
            f"| S{r['surface']} | {rad_s} | {r['thickness_mm']:.3f} | {r['semi_diameter_mm']:.2f} "
            f"| ±{r['power_tol_fringes']:.1f} | {thk_tol} | ±{r['decenter_tol_um']:.0f} | ±{r['tilt_tol_arcmin']:.1f}' |"
        )

    return rows, "\n".join(lines)


def rank_sensitivity_contributors(
    tornado_records: Sequence[dict[str, Any]],
    top_k: int = 10,
) -> dict[str, Any]:
    """Compute normalized RSS variance-contribution shares (%) from Tornado sensitivity records."""
    pos_degs = np.array(
        [max(float(r.get("max_degradation_um", 0.0)), 0.0) for r in tornado_records],
        dtype=np.float64,
    )
    sq = pos_degs**2
    total_sq = float(np.sum(sq))
    rss_total_um = math.sqrt(total_sq)

    ranked = []
    cum_pct = 0.0
    order = np.argsort(-sq)
    for rank_i, idx in enumerate(order):
        rec = tornado_records[int(idx)]
        share_pct = (float(sq[idx]) / total_sq * 100.0) if total_sq > 1e-18 else 0.0
        cum_pct += share_pct
        ranked.append(
            {
                "rank": rank_i + 1,
                "label": str(rec["label"]),
                "surface": int(rec["surface"]),
                "param": str(rec["param"]),
                "max_degradation_um": float(pos_degs[idx]),
                "rss_variance_share_pct": share_pct,
                "cumulative_share_pct": cum_pct,
            }
        )

    return {
        "rss_total_degradation_um": rss_total_um,
        "total_parameters": len(ranked),
        "top_k": ranked[:top_k],
        "all_ranked": ranked,
    }


def export_tolerance_budget_csv(
    presc: LensPrescription,
    tol_spec: ToleranceSpec,
    out_path: Path,
    sigma_multiplier: float = 3.0,
    test_wavelength_nm: float = 632.8,
) -> Path:
    """Export ISO-10110 surface tolerance budget rows to a structured CSV file."""
    rows, _ = format_iso10110_prescription_table(
        presc,
        tol_spec,
        sigma_multiplier=sigma_multiplier,
        test_wavelength_nm=test_wavelength_nm,
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    return out_path
