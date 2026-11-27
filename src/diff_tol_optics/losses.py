"""Differentiable optical merit functions, physical constraints, CVaR, and sensitivity losses."""

from __future__ import annotations

import math
import torch

from diff_tol_optics.compensator import polychromatic_rms_spot
from diff_tol_optics.perturbations import PerturbationDraw, ToleranceSpec
from diff_tol_optics.systems import LensPrescription, apply_parameters_torch


def compute_efl_torch(optic) -> torch.Tensor:
    """Compute differentiable paraxial effective focal length (mm) from Optiland."""
    f2 = optic.paraxial.f2()
    if isinstance(f2, torch.Tensor):
        return f2.reshape(())
    return torch.tensor(float(f2), dtype=torch.float64)


def spherical_sag_torch(curvature: torch.Tensor, r_mm: float) -> torch.Tensor:
    """Exact spherical sag z(r) = c r^2 / (1 + sqrt(1 - c^2 r^2)) with safe radical."""
    cr2 = (curvature * r_mm) ** 2
    radical = torch.sqrt(torch.clamp(1.0 - cr2, min=1e-4))
    return (curvature * (r_mm**2)) / (1.0 + radical)


def physical_constraint_loss(
    presc: LensPrescription,
    curvatures: torch.Tensor,
    thicknesses: torch.Tensor,
    efl: torch.Tensor,
    min_glass_t: float = 1.0,
    min_air_t: float = 0.5,
    min_edge_t: float = 0.4,
    max_curv: float = 0.095,
    efl_weight: float = 0.08,
    constraint_weight: float = 50.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Smooth physical feasibility & first-order focal length constraint penalty."""
    zero = curvatures.new_tensor(0.0)
    thick_pos = {idx: k for k, idx in enumerate(presc.active_thickness_indices)}
    curv_pos = {idx: k for k, idx in enumerate(presc.active_curvature_indices)}

    # 1. Focal length lock (relative error squared -> dimensionless)
    rel_efl_err = (efl - presc.target_efl_mm) / presc.target_efl_mm
    efl_pen = efl_weight * (rel_efl_err**2)

    # 2. Center thickness bounds (glass and air)
    ct_pen = zero
    for idx in presc.glass_surface_indices:
        t = thicknesses[thick_pos[idx]]
        ct_pen = ct_pen + torch.relu(min_glass_t - t) ** 2
        ct_pen = ct_pen + torch.relu(t - 20.0) ** 2
    for idx in presc.air_surface_indices:
        t = thicknesses[thick_pos[idx]]
        min_t = 5.0 if idx == presc.bfd_surface_index else min_air_t
        ct_pen = ct_pen + torch.relu(min_t - t) ** 2

    # 3. Curvature bound (prevents extreme steep/unmanufacturable hemispheres)
    curv_pen = torch.sum(torch.relu(torch.abs(curvatures) - max_curv) ** 2) * 100.0

    # 4. Edge thickness clearance for adjacent surface pairs
    et_pen = zero
    for idx in presc.glass_surface_indices:
        next_idx = idx + 1
        if idx in presc.semi_diameters_mm and next_idx in presc.semi_diameters_mm:
            r_semi = min(presc.semi_diameters_mm[idx], presc.semi_diameters_mm[next_idx])
            c1 = curvatures[curv_pos[idx]] if idx in curv_pos else zero
            c2 = curvatures[curv_pos[next_idx]] if next_idx in curv_pos else zero
            # Guard hemisphere condition |c * r_semi| < 0.85
            et_pen = et_pen + torch.relu(torch.abs(c1) * r_semi - 0.85) ** 2
            et_pen = et_pen + torch.relu(torch.abs(c2) * r_semi - 0.85) ** 2
            sag1 = spherical_sag_torch(c1, r_semi)
            sag2 = spherical_sag_torch(c2, r_semi)
            edge_t = thicknesses[thick_pos[idx]] + sag2 - sag1
            et_pen = et_pen + torch.relu(min_edge_t - edge_t) ** 2

    total = efl_pen + constraint_weight * (ct_pen + curv_pen + et_pen)
    info = {
        "efl_mm": float(efl.detach().item()),
        "efl_pen": float(efl_pen.detach().item()),
        "phys_pen": float((constraint_weight * (ct_pen + curv_pen + et_pen)).detach().item()),
    }
    return total, info


def compute_cvar(sample_losses: torch.Tensor, alpha: float = 0.75) -> torch.Tensor:
    """Exact differentiable Conditional Value-at-Risk (mean of top (1-alpha) worst samples)."""
    n = sample_losses.numel()
    k = max(1, int(math.ceil((1.0 - alpha) * n)))
    top_vals, _ = torch.topk(sample_losses, k=k, largest=True)
    return top_vals.mean()


def compute_jacobian_sensitivity_penalty(
    optic,
    presc: LensPrescription,
    curvatures: torch.Tensor,
    thicknesses: torch.Tensor,
    tol_spec: ToleranceSpec,
    num_rays_ring: int = 4,
    apply_dfc: bool = True,
    max_bfd_shift_mm: float = 1.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute nominal RMS spot and exact differentiable first-order RSS sensitivity.

    Uses second-order PyTorch autograd (`create_graph=True`) to differentiate
        S(theta) = sqrt( sum_j (sigma_j * d RMS_comp / d delta_j)^2 + eps )
    with respect to design parameters theta = (curvatures, thicknesses).
    """
    n_p = len(presc.perturb_surface_indices)
    delta = torch.zeros(6 * n_p, dtype=torch.float64, requires_grad=True)
    pert = PerturbationDraw.from_flat_torch(delta, n_p)

    # Probe ensures non-null tilt derivatives at nominal zero tilt
    apply_parameters_torch(
        optic,
        presc,
        curvatures,
        thicknesses,
        pert=pert,
        force_nonzero_rot_probe=True,
    )
    rms_nom, _, _ = polychromatic_rms_spot(
        optic=optic,
        field_ys=presc.field_ys,
        wavelengths=presc.wavelengths,
        num_rays_ring=num_rays_ring,
        apply_dfc=apply_dfc,
        max_bfd_shift_mm=max_bfd_shift_mm,
        use_torch=True,
    )

    (grad_delta,) = torch.autograd.grad(
        rms_nom,
        delta,
        create_graph=True,
        retain_graph=True,
    )
    sigma = torch.tensor(tol_spec.full_std_vector(presc), dtype=torch.float64)
    weighted_sens = torch.sqrt(torch.sum((sigma * grad_delta) ** 2) + 1e-16)
    return rms_nom, weighted_sens
