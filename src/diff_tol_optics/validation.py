"""Independent NumPy Monte Carlo, Optiland official Tolerancing cross-check, Tornado sensitivity, and FFT MTF."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import optiland.backend as be
from optiland.mtf import FFTMTF
from optiland.tolerancing import DistributionSampler, Tolerancing
from optiland.tolerancing.monte_carlo import MonteCarlo

from diff_tol_optics.compensator import polychromatic_rms_spot
from diff_tol_optics.perturbations import ToleranceSpec, sample_perturbations_numpy
from diff_tol_optics.systems import (
    LensPrescription,
    apply_parameters_numpy,
    build_optic_from_prescription,
    suppress_paraxial_warnings,
)


@dataclass
class MonteCarloReport:
    """Summary of independent as-built Monte Carlo validation."""

    nominal_rms_um: float
    nominal_per_field_rms_um: list[float]
    nominal_efl_mm: float
    mc_rms_um: np.ndarray
    mc_bfd_shifts_mm: np.ndarray
    mean_rms_um: float
    std_rms_um: float
    median_rms_um: float
    p90_rms_um: float
    p95_rms_um: float
    p98_rms_um: float
    cvar90_rms_um: float
    yield_rates: dict[str, float] = field(default_factory=dict)
    mtf_freqs: np.ndarray | None = None
    nominal_mtf_mean: np.ndarray | None = None
    perturbed_mtf_p10: np.ndarray | None = None
    mtf_summary: dict[str, float] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "nominal_rms_um": float(self.nominal_rms_um),
            "nominal_per_field_rms_um": [float(v) for v in self.nominal_per_field_rms_um],
            "nominal_efl_mm": float(self.nominal_efl_mm),
            "mean_rms_um": float(self.mean_rms_um),
            "std_rms_um": float(self.std_rms_um),
            "median_rms_um": float(self.median_rms_um),
            "p90_rms_um": float(self.p90_rms_um),
            "p95_rms_um": float(self.p95_rms_um),
            "p98_rms_um": float(self.p98_rms_um),
            "cvar90_rms_um": float(self.cvar90_rms_um),
            "bfd_shift_std_mm": float(np.std(self.mc_bfd_shifts_mm)),
            "yield_rates": {k: float(v) for k, v in self.yield_rates.items()},
            "mtf_summary": {k: float(v) for k, v in self.mtf_summary.items()},
        }


def _compute_mean_field_mtf_curve(
    optic,
    wavelength: float,
    freq_grid: np.ndarray,
    num_rays: int = 64,
) -> np.ndarray | None:
    """Compute field-averaged tangential+sagittal FFT MTF interpolated onto freq_grid."""
    try:
        mtf = FFTMTF(optic, fields="all", wavelength=wavelength, num_rays=num_rays)
        curves = []
        for f_idx, pair in enumerate(mtf.mtf):
            freq_f = np.asarray(mtf.freq[f_idx], dtype=np.float64)
            tan_f = np.asarray(pair[0], dtype=np.float64)
            sag_f = np.asarray(pair[1], dtype=np.float64)
            avg_f = 0.5 * (tan_f + sag_f)
            if len(freq_f) < 4 or not np.all(np.isfinite(avg_f)):
                continue
            interp_f = np.interp(freq_grid, freq_f, avg_f, left=1.0, right=0.0)
            curves.append(np.clip(interp_f, 0.0, 1.0))
        if not curves:
            return None
        return np.mean(curves, axis=0)
    except Exception:
        return None


def evaluate_monte_carlo(
    presc: LensPrescription,
    tol_spec: ToleranceSpec,
    n_trials: int = 500,
    num_rays_ring: int = 6,
    max_bfd_shift_mm: float = 1.5,
    yield_thresholds_um: Sequence[float] = (18.0, 22.0, 26.0, 30.0),
    mtf_freqs_lpmm: Sequence[float] = (30.0, 50.0),
    n_mtf_mc_trials: int = 40,
    seed: int = 2026,
) -> MonteCarloReport:
    """Run independent NumPy-backend Monte Carlo evaluation with exact BFD compensation."""
    suppress_paraxial_warnings()
    be.set_backend("numpy")

    optic = build_optic_from_prescription(presc, backend="numpy")
    nom_efl = float(optic.paraxial.f2())
    nom_rms_mm, _, nom_per_field_mm = polychromatic_rms_spot(
        optic=optic,
        field_ys=presc.field_ys,
        wavelengths=presc.wavelengths,
        num_rays_ring=num_rays_ring,
        apply_dfc=False,
        use_torch=False,
    )

    # Nominal FFT MTF curve
    max_f = max(80.0, max(mtf_freqs_lpmm) * 1.5)
    freq_grid = np.linspace(0.0, max_f, 81)
    nom_mtf_curve = _compute_mean_field_mtf_curve(
        optic, wavelength=presc.primary_wavelength, freq_grid=freq_grid, num_rays=64
    )

    draws = sample_perturbations_numpy(presc, tol_spec, n_samples=n_trials, seed=seed)
    mc_rms_um = np.empty(n_trials, dtype=np.float64)
    mc_dz_mm = np.empty(n_trials, dtype=np.float64)
    pert_mtf_curves: list[np.ndarray] = []

    bfd_k = presc.active_thickness_indices.index(presc.bfd_surface_index)

    for k, draw in enumerate(draws):
        apply_parameters_numpy(
            optic,
            presc,
            dc=draw.dc,
            dt=draw.dt,
            dx=draw.dx,
            dy=draw.dy,
            rx=draw.rx,
            ry=draw.ry,
        )
        rms_mm, dz_mm, _ = polychromatic_rms_spot(
            optic=optic,
            field_ys=presc.field_ys,
            wavelengths=presc.wavelengths,
            num_rays_ring=num_rays_ring,
            apply_dfc=True,
            max_bfd_shift_mm=max_bfd_shift_mm,
            use_torch=False,
        )
        mc_rms_um[k] = float(rms_mm) * 1000.0
        mc_dz_mm[k] = float(dz_mm)

        # Evaluate real compensated FFT MTF on first n_mtf_mc_trials assemblies
        if k < n_mtf_mc_trials:
            thick_comp = presc.thicknesses.copy()
            thick_comp[bfd_k] += float(dz_mm)
            apply_parameters_numpy(
                optic,
                presc,
                thicknesses=thick_comp,
                dc=draw.dc,
                dt=draw.dt,
                dx=draw.dx,
                dy=draw.dy,
                rx=draw.rx,
                ry=draw.ry,
            )
            c = _compute_mean_field_mtf_curve(
                optic,
                wavelength=presc.primary_wavelength,
                freq_grid=freq_grid,
                num_rays=48,
            )
            if c is not None:
                pert_mtf_curves.append(c)

    # Restore nominal
    apply_parameters_numpy(optic, presc)

    sorted_rms = np.sort(mc_rms_um)
    top10_count = max(1, int(np.ceil(0.10 * n_trials)))
    cvar90 = float(np.mean(sorted_rms[-top10_count:]))

    yield_rates = {
        f"yield_le_{thr:g}um": float(np.mean(mc_rms_um <= thr) * 100.0)
        for thr in yield_thresholds_um
    }

    pert_mtf_p10 = (
        np.percentile(np.stack(pert_mtf_curves, axis=0), 10.0, axis=0)
        if pert_mtf_curves
        else None
    )
    mtf_summary: dict[str, float] = {}
    if nom_mtf_curve is not None:
        for f_target in mtf_freqs_lpmm:
            mtf_summary[f"nom_mtf_{int(f_target)}lpmm"] = float(
                np.interp(f_target, freq_grid, nom_mtf_curve)
            )
            if pert_mtf_p10 is not None:
                mtf_summary[f"p10_mtf_{int(f_target)}lpmm"] = float(
                    np.interp(f_target, freq_grid, pert_mtf_p10)
                )

    return MonteCarloReport(
        nominal_rms_um=float(nom_rms_mm) * 1000.0,
        nominal_per_field_rms_um=[float(v) * 1000.0 for v in nom_per_field_mm],
        nominal_efl_mm=nom_efl,
        mc_rms_um=mc_rms_um,
        mc_bfd_shifts_mm=mc_dz_mm,
        mean_rms_um=float(np.mean(mc_rms_um)),
        std_rms_um=float(np.std(mc_rms_um)),
        median_rms_um=float(np.median(mc_rms_um)),
        p90_rms_um=float(np.percentile(mc_rms_um, 90.0)),
        p95_rms_um=float(np.percentile(mc_rms_um, 95.0)),
        p98_rms_um=float(np.percentile(mc_rms_um, 98.0)),
        cvar90_rms_um=cvar90,
        yield_rates=yield_rates,
        mtf_freqs=freq_grid,
        nominal_mtf_mean=nom_mtf_curve,
        perturbed_mtf_p10=pert_mtf_p10,
        mtf_summary=mtf_summary,
    )


def compute_tornado_sensitivity(
    presc: LensPrescription,
    tol_spec: ToleranceSpec,
    num_rays_ring: int = 6,
    max_bfd_shift_mm: float = 1.5,
) -> list[dict[str, Any]]:
    """One-at-a-time +/-1-sigma compensated sensitivity analysis across all perturbation parameters."""
    suppress_paraxial_warnings()
    be.set_backend("numpy")

    optic = build_optic_from_prescription(presc, backend="numpy")
    nom_rms_mm, _, _ = polychromatic_rms_spot(
        optic=optic,
        field_ys=presc.field_ys,
        wavelengths=presc.wavelengths,
        num_rays_ring=num_rays_ring,
        apply_dfc=False,
        use_torch=False,
    )
    nom_um = float(nom_rms_mm) * 1000.0

    n_p = len(presc.perturb_surface_indices)
    curv_stds = tol_spec.curvature_std_vector(presc)
    thick_stds = tol_spec.thickness_std_vector(presc)
    dec_stds = tol_spec.decenter_std_vector(presc)
    tilt_stds = tol_spec.tilt_std_vector(presc)

    records: list[dict[str, Any]] = []
    param_groups = [
        ("curvature", "dc", curv_stds, "1/mm"),
        ("thickness", "dt", thick_stds, "mm"),
        ("decenter_y", "dy", dec_stds, "mm"),
        ("tilt_x", "rx", tilt_stds, "rad"),
    ]

    for pname, kw, std_arr, unit in param_groups:
        for pos, surf_idx in enumerate(presc.perturb_surface_indices):
            sigma = float(std_arr[pos])
            if sigma <= 0.0:
                continue
            vals = []
            for sign in (-1.0, +1.0):
                vec = np.zeros(n_p, dtype=np.float64)
                vec[pos] = sign * sigma
                apply_parameters_numpy(optic, presc, **{kw: vec})
                rms_mm, _, _ = polychromatic_rms_spot(
                    optic=optic,
                    field_ys=presc.field_ys,
                    wavelengths=presc.wavelengths,
                    num_rays_ring=num_rays_ring,
                    apply_dfc=True,
                    max_bfd_shift_mm=max_bfd_shift_mm,
                    use_torch=False,
                )
                vals.append(float(rms_mm) * 1000.0)
            apply_parameters_numpy(optic, presc)
            delta_minus = vals[0] - nom_um
            delta_plus = vals[1] - nom_um
            max_degradation = max(vals[0], vals[1]) - nom_um
            records.append(
                {
                    "label": f"S{surf_idx} {pname}",
                    "surface": int(surf_idx),
                    "param": pname,
                    "sigma": sigma,
                    "unit": unit,
                    "rms_minus_um": vals[0],
                    "rms_plus_um": vals[1],
                    "delta_minus_um": delta_minus,
                    "delta_plus_um": delta_plus,
                    "max_degradation_um": max_degradation,
                }
            )

    records.sort(key=lambda r: r["max_degradation_um"], reverse=True)
    return records


def cross_check_optiland_monte_carlo(
    presc: LensPrescription,
    tol_spec: ToleranceSpec,
    n_trials: int = 30,
    seed: int = 77,
) -> dict[str, Any]:
    """Cross-check using Optiland's official Tolerancing + MonteCarlo + CompensatorOptimizer."""
    suppress_paraxial_warnings()
    be.set_backend("numpy")

    optic = build_optic_from_prescription(presc, backend="numpy")
    tol = Tolerancing(optic, method="least_squares", tol=1e-4)

    for hy in presc.field_ys:
        tol.add_operand(
            operand_type="rms_spot_size",
            input_data={
                "optic": optic,
                "surface_number": -1,
                "Hx": 0.0,
                "Hy": float(hy),
                "num_rays": 5,
                "wavelength": presc.primary_wavelength,
            },
            target=0.0,
            weight=1.0,
        )

    curv_stds = tol_spec.curvature_std_vector(presc)
    thick_stds = tol_spec.thickness_std_vector(presc)
    curv_map = {
        idx: float(presc.curvatures[k])
        for k, idx in enumerate(presc.active_curvature_indices)
    }
    thick_map = {
        idx: float(presc.thicknesses[k])
        for k, idx in enumerate(presc.active_thickness_indices)
    }

    s_counter = seed
    for pos, surf_idx in enumerate(presc.perturb_surface_indices):
        c0 = curv_map[surf_idx]
        if abs(c0) > 1e-6:
            r0 = 1.0 / c0
            # Convert curvature std to equivalent first-order radius std: sigma_R = R^2 * sigma_c
            sigma_r = min((r0**2) * float(curv_stds[pos]), 0.1 * abs(r0))
            tol.add_perturbation(
                "radius",
                DistributionSampler("normal", loc=r0, scale=sigma_r, seed=s_counter),
                surface_number=surf_idx,
            )
            s_counter += 1
        if thick_stds[pos] > 0.0:
            tol.add_perturbation(
                "thickness",
                DistributionSampler(
                    "normal", loc=thick_map[surf_idx], scale=float(thick_stds[pos]), seed=s_counter
                ),
                surface_number=surf_idx,
            )
            s_counter += 1
        tol.add_perturbation(
            "decenter",
            DistributionSampler("normal", loc=0.0, scale=tol_spec.decenter_std_mm, seed=s_counter),
            surface_number=surf_idx,
            axis="y",
        )
        s_counter += 1
        tol.add_perturbation(
            "tilt",
            DistributionSampler("normal", loc=0.0, scale=tol_spec.tilt_std_rad, seed=s_counter),
            surface_number=surf_idx,
            axis="x",
        )
        s_counter += 1

    tol.add_compensator("thickness", surface_number=presc.bfd_surface_index)

    mc = MonteCarlo(tol)
    mc.run(num_iterations=n_trials)
    df = mc.get_results()

    op_cols = [c for c in df.columns if c.startswith(("0:", "1:", "2:"))]
    # Root-mean-square across field operands (in um)
    rms_per_trial_um = np.sqrt(np.mean(df[op_cols].to_numpy(dtype=np.float64) ** 2, axis=1)) * 1000.0
    return {
        "n_trials": int(n_trials),
        "optiland_mc_mean_rms_um": float(np.mean(rms_per_trial_um)),
        "optiland_mc_p90_rms_um": float(np.percentile(rms_per_trial_um, 90.0)),
        "optiland_mc_p95_rms_um": float(np.percentile(rms_per_trial_um, 95.0)),
    }
