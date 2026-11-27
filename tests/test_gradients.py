"""Numerical finite-difference verification of 1st-order and 2nd-order PyTorch autograd gradients."""

from __future__ import annotations

import numpy as np
import torch

from diff_tol_optics.compensator import polychromatic_rms_spot
from diff_tol_optics.losses import compute_jacobian_sensitivity_penalty
from diff_tol_optics.perturbations import PerturbationDraw, ToleranceSpec, sample_perturbations_torch
from diff_tol_optics.systems import (
    apply_parameters_torch,
    build_optic_from_prescription,
    build_system_spec,
    suppress_paraxial_warnings,
)


def test_first_order_gradients_through_dfc_and_perturbations():
    """Compare PyTorch autograd against central finite differences for curvature, thickness, decenter, tilt."""
    suppress_paraxial_warnings()
    _, patent = build_system_spec("cooke_triplet", detune_scale=0.0)
    tol = ToleranceSpec()
    gen = torch.Generator().manual_seed(7)
    draw = sample_perturbations_torch(patent, tol, n_samples=1, generator=gen, antithetic=False)[0]

    optic = build_optic_from_prescription(patent, backend="torch")

    c = torch.tensor(patent.curvatures, dtype=torch.float64, requires_grad=True)
    t = torch.tensor(patent.thicknesses, dtype=torch.float64, requires_grad=True)
    dx = draw.dx.clone().detach().requires_grad_(True)
    rx = draw.rx.clone().detach().requires_grad_(True)

    def eval_rms(c_in, t_in, dx_in, rx_in) -> torch.Tensor:
        pert = PerturbationDraw(dc=draw.dc, dt=draw.dt, dx=dx_in, dy=draw.dy, rx=rx_in, ry=draw.ry)
        apply_parameters_torch(optic, patent, c_in, t_in, pert=pert)
        rms, _, _ = polychromatic_rms_spot(
            optic,
            patent.field_ys,
            patent.wavelengths,
            num_rays_ring=3,
            apply_dfc=True,
            max_bfd_shift_mm=1.5,
            use_torch=True,
        )
        return rms

    rms0 = eval_rms(c, t, dx, rx)
    g_c, g_t, g_dx, g_rx = torch.autograd.grad(rms0, [c, t, dx, rx])

    # Central finite difference checks on representative indices
    eps_c = 1e-6
    with torch.no_grad():
        c_p, c_m = c.clone(), c.clone()
        c_p[0] += eps_c
        c_m[0] -= eps_c
        fd_c0 = float((eval_rms(c_p, t, dx, rx) - eval_rms(c_m, t, dx, rx)) / (2 * eps_c))
    assert np.isclose(float(g_c[0]), fd_c0, rtol=2e-3, atol=1e-7), f"autograd={g_c[0]}, fd={fd_c0}"

    eps_t = 1e-5
    with torch.no_grad():
        t_p, t_m = t.clone(), t.clone()
        t_p[1] += eps_t
        t_m[1] -= eps_t
        fd_t1 = float((eval_rms(c, t_p, dx, rx) - eval_rms(c, t_m, dx, rx)) / (2 * eps_t))
    assert np.isclose(float(g_t[1]), fd_t1, rtol=2e-3, atol=1e-7), f"autograd={g_t[1]}, fd={fd_t1}"

    eps_d = 1e-5
    with torch.no_grad():
        dx_p, dx_m = dx.clone(), dx.clone()
        dx_p[0] += eps_d
        dx_m[0] -= eps_d
        fd_dx0 = float((eval_rms(c, t, dx_p, rx) - eval_rms(c, t, dx_m, rx)) / (2 * eps_d))
    assert np.isclose(float(g_dx[0]), fd_dx0, rtol=2e-3, atol=1e-7), f"autograd={g_dx[0]}, fd={fd_dx0}"

    eps_r = 1e-6
    with torch.no_grad():
        rx_p, rx_m = rx.clone(), rx.clone()
        rx_p[0] += eps_r
        rx_m[0] -= eps_r
        fd_rx0 = float((eval_rms(c, t, dx, rx_p) - eval_rms(c, t, dx, rx_m)) / (2 * eps_r))
    assert np.isclose(float(g_rx[0]), fd_rx0, rtol=2e-3, atol=1e-7), f"autograd={g_rx[0]}, fd={fd_rx0}"


def test_second_order_jacobian_sensitivity_gradient():
    """Verify second-order autograd d(RSS sensitivity)/dc matches central finite differences."""
    suppress_paraxial_warnings()
    _, patent = build_system_spec("cooke_triplet", detune_scale=0.0)
    tol = ToleranceSpec()
    optic = build_optic_from_prescription(patent, backend="torch")

    c = torch.tensor(patent.curvatures, dtype=torch.float64, requires_grad=True)
    t = torch.tensor(patent.thicknesses, dtype=torch.float64, requires_grad=True)

    _, sens = compute_jacobian_sensitivity_penalty(
        optic, patent, c, t, tol, num_rays_ring=3, apply_dfc=True, max_bfd_shift_mm=1.5
    )
    (g_sens_c,) = torch.autograd.grad(sens, c)

    eps = 1e-6
    c_p = c.detach().clone()
    c_m = c.detach().clone()
    c_p[0] += eps
    c_m[0] -= eps
    _, s_p = compute_jacobian_sensitivity_penalty(
        optic, patent, c_p, t.detach(), tol, num_rays_ring=3, apply_dfc=True, max_bfd_shift_mm=1.5
    )
    _, s_m = compute_jacobian_sensitivity_penalty(
        optic, patent, c_m, t.detach(), tol, num_rays_ring=3, apply_dfc=True, max_bfd_shift_mm=1.5
    )
    fd_grad = float((s_p.detach() - s_m.detach()) / (2 * eps))
    assert np.isclose(float(g_sens_c[0]), fd_grad, rtol=1e-2, atol=1e-6), (
        f"2nd-order autograd={float(g_sens_c[0])}, fd={fd_grad}"
    )
