"""Physics correctness and Differentiable Focus Compensator (DFC) verification tests."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
import torch

from diff_tol_optics.compensator import (
    apply_focus_shift,
    compute_optimal_focus_shift,
    polychromatic_rms_spot,
    trace_polychromatic_bundles,
)
from diff_tol_optics.losses import spherical_sag_torch
from diff_tol_optics.perturbations import ToleranceSpec, sample_perturbations_numpy
from diff_tol_optics.systems import (
    apply_parameters_numpy,
    build_optic_from_prescription,
    build_system_spec,
    suppress_paraxial_warnings,
)


def test_paraxial_efl_matches_patent():
    """Verify patent Cooke Triplet (~50 mm) and Double Gauss (~100 mm) paraxial focal lengths."""
    suppress_paraxial_warnings()
    for name, expected_efl in [("cooke_triplet", 50.0), ("double_gauss", 100.0)]:
        _, patent = build_system_spec(name, detune_scale=0.0)
        optic = build_optic_from_prescription(patent, backend="numpy")
        efl = float(optic.paraxial.f2())
        assert abs(efl - expected_efl) / expected_efl < 0.015, f"{name}: EFL={efl}"


def test_spherical_sag_exact_formula():
    """Verify exact spherical sag z(r) = R - sqrt(R^2 - r^2) identity."""
    R = 25.0
    r = 8.0
    c = torch.tensor(1.0 / R, dtype=torch.float64)
    sag = float(spherical_sag_torch(c, r).item())
    expected = R - np.sqrt(R**2 - r**2)
    assert np.isclose(sag, expected, rtol=1e-10, atol=1e-12)


def test_dfc_matches_numerical_minimizer():
    """Verify Closed-Form Differentiable Focus Compensator matches SciPy scalar minimization to <1e-6 mm."""
    suppress_paraxial_warnings()
    _, patent = build_system_spec("cooke_triplet", detune_scale=0.0)
    tol = ToleranceSpec()
    draw = sample_perturbations_numpy(patent, tol, n_samples=1, seed=99)[0]

    optic = build_optic_from_prescription(patent, backend="numpy")
    apply_parameters_numpy(
        optic,
        patent,
        dc=draw.dc,
        dt=draw.dt,
        dx=draw.dx,
        dy=draw.dy,
        rx=draw.rx,
        ry=draw.ry,
    )

    # Trace grouped bundles
    raw = trace_polychromatic_bundles(
        optic, patent.field_ys, patent.wavelengths, num_rays_ring=5, use_torch=False
    )
    n_wl = len(patent.wavelengths)
    from diff_tol_optics.compensator import RayBundleData

    grouped = []
    for f in range(len(patent.field_ys)):
        sub = raw[f * n_wl : (f + 1) * n_wl]
        grouped.append(
            RayBundleData(
                x=np.concatenate([b.x for b in sub]),
                y=np.concatenate([b.y for b in sub]),
                L=np.concatenate([b.L for b in sub]),
                M=np.concatenate([b.M for b in sub]),
                N=np.concatenate([b.N for b in sub]),
                valid_mask=np.concatenate([b.valid_mask for b in sub]),
                weight=sub[0].weight,
            )
        )

    dz_closed = float(compute_optimal_focus_shift(grouped, max_shift_mm=None))

    def rms_at_dz(dz_val: float) -> float:
        shifted = apply_focus_shift(grouped, dz_val)
        ms = 0.0
        for xs, ys, mask, _ in shifted:
            xv, yv = xs[mask], ys[mask]
            ms += float(np.mean((xv - xv.mean()) ** 2 + (yv - yv.mean()) ** 2))
        return float(np.sqrt(ms / len(shifted)))

    res = minimize_scalar(rms_at_dz, bounds=(-3.0, 3.0), method="bounded", options={"xatol": 1e-10})
    assert abs(dz_closed - float(res.x)) < 1e-6, f"closed={dz_closed}, scipy={res.x}"
    assert rms_at_dz(dz_closed) <= rms_at_dz(0.0) + 1e-12


def test_dfc_strictly_improves_defocused_spot():
    """Introducing pure BFD defocus should be recovered accurately by DFC."""
    suppress_paraxial_warnings()
    _, patent = build_system_spec("cooke_triplet", detune_scale=0.0)
    defocused = patent.copy()
    bfd_k = defocused.active_thickness_indices.index(defocused.bfd_surface_index)
    defocused.thicknesses[bfd_k] += 0.45

    optic = build_optic_from_prescription(defocused, backend="numpy")
    rms_no_dfc, _, _ = polychromatic_rms_spot(
        optic, defocused.field_ys, defocused.wavelengths, num_rays_ring=5, apply_dfc=False, use_torch=False
    )
    rms_dfc, dz, _ = polychromatic_rms_spot(
        optic, defocused.field_ys, defocused.wavelengths, num_rays_ring=5, apply_dfc=True, max_bfd_shift_mm=2.0, use_torch=False
    )
    assert rms_dfc < 0.5 * rms_no_dfc
    assert abs(float(dz) - (-0.45)) < 0.08
