"""Unified differentiable tolerance-aware optical optimizer."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Literal

import numpy as np
import torch
import optiland.backend as be

from diff_tol_optics.compensator import polychromatic_rms_spot
from diff_tol_optics.losses import (
    compute_cvar,
    compute_efl_torch,
    compute_jacobian_sensitivity_penalty,
    physical_constraint_loss,
)
from diff_tol_optics.perturbations import ToleranceSpec, sample_perturbations_torch
from diff_tol_optics.systems import (
    LensPrescription,
    apply_parameters_torch,
    build_optic_from_prescription,
    suppress_paraxial_warnings,
)

OptimizationMethod = Literal[
    "nominal",
    "jacobian_sens",
    "stochastic_mc",
    "stochastic_cvar",
]


@dataclass
class OptimizationConfig:
    """Configuration for a single differentiable lens optimization run."""

    method: OptimizationMethod = "stochastic_cvar"
    steps: int = 120
    warmup_steps: int = 60
    lr: float = 0.010
    num_rays_ring: int = 4
    mc_samples_per_step: int = 12
    cvar_alpha: float = 0.75
    beta: float = 1.0  # weight on tolerance/sensitivity term
    use_dfc: bool = True
    max_bfd_shift_mm: float = 1.5
    min_glass_thickness_mm: float = 1.0
    min_air_thickness_mm: float = 0.5
    max_curvature_inv_mm: float = 0.095
    efl_weight: float = 2.0
    constraint_weight: float = 50.0
    seed: int = 42
    log_every: int = 20


@dataclass
class OptimizationResult:
    """Result container for one optimization run."""

    method: str
    beta: float
    use_dfc: bool
    prescription: LensPrescription
    history: list[dict[str, float]] = field(default_factory=list)
    elapsed_sec: float = 0.0
    final_nominal_rms_um: float = 0.0
    final_efl_mm: float = 0.0


def run_optimization(
    initial_presc: LensPrescription,
    tol_spec: ToleranceSpec,
    config: OptimizationConfig,
) -> OptimizationResult:
    """Optimize a lens prescription using the specified differentiable objective."""
    suppress_paraxial_warnings()
    t0 = time.perf_counter()

    torch.manual_seed(config.seed)
    gen = torch.Generator()
    gen.manual_seed(config.seed)

    optic = build_optic_from_prescription(initial_presc, backend="torch")

    # Normalize curvature and thickness optimization scales so Adam steps are well-conditioned:
    # Curvature ~ O(0.02 1/mm), thickness ~ O(5 mm) -> optimize in dimensionless scaled coords.
    curv_scale = torch.tensor(
        np.maximum(np.abs(initial_presc.curvatures), 0.01), dtype=torch.float64
    )
    thick_scale = torch.tensor(
        np.maximum(np.abs(initial_presc.thicknesses), 1.0), dtype=torch.float64
    )

    u_curv = torch.nn.Parameter(
        torch.tensor(initial_presc.curvatures, dtype=torch.float64) / curv_scale
    )
    u_thick = torch.nn.Parameter(
        torch.tensor(initial_presc.thicknesses, dtype=torch.float64) / thick_scale
    )

    total_steps = config.warmup_steps + config.steps
    optimizer = torch.optim.Adam([u_curv, u_thick], lr=config.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(total_steps, 1), eta_min=config.lr * 0.05
    )

    history: list[dict[str, float]] = []
    best_obj = float("inf")
    best_curv = initial_presc.curvatures.copy()
    best_thick = initial_presc.thicknesses.copy()

    for step in range(total_steps):
        optimizer.zero_grad()
        curvatures = u_curv * curv_scale
        thicknesses = u_thick * thick_scale

        # 1. Nominal evaluation + paraxial EFL (with zero perturbation)
        apply_parameters_torch(optic, initial_presc, curvatures, thicknesses, pert=None)
        efl = compute_efl_torch(optic)
        phys_pen, phys_info = physical_constraint_loss(
            presc=initial_presc,
            curvatures=curvatures,
            thicknesses=thicknesses,
            efl=efl,
            min_glass_t=config.min_glass_thickness_mm,
            min_air_t=config.min_air_thickness_mm,
            max_curv=config.max_curvature_inv_mm,
            efl_weight=config.efl_weight,
            constraint_weight=config.constraint_weight,
        )

        # 2. Method-specific optical merit (shared nominal warmup aligns focal length & paraxial basin)
        in_warmup = step < config.warmup_steps
        tol_term = curvatures.new_tensor(0.0)
        if config.method == "nominal" or in_warmup:
            rms_nom, _, _ = polychromatic_rms_spot(
                optic=optic,
                field_ys=initial_presc.field_ys,
                wavelengths=initial_presc.wavelengths,
                num_rays_ring=config.num_rays_ring,
                apply_dfc=False,
                use_torch=True,
            )
            objective = rms_nom + phys_pen

        elif config.method == "jacobian_sens":
            rms_nom, weighted_sens = compute_jacobian_sensitivity_penalty(
                optic=optic,
                presc=initial_presc,
                curvatures=curvatures,
                thicknesses=thicknesses,
                tol_spec=tol_spec,
                num_rays_ring=config.num_rays_ring,
                apply_dfc=config.use_dfc,
                max_bfd_shift_mm=config.max_bfd_shift_mm,
            )
            tol_term = weighted_sens
            objective = rms_nom + config.beta * tol_term + phys_pen

        elif config.method in ("stochastic_mc", "stochastic_cvar"):
            rms_nom, _, _ = polychromatic_rms_spot(
                optic=optic,
                field_ys=initial_presc.field_ys,
                wavelengths=initial_presc.wavelengths,
                num_rays_ring=config.num_rays_ring,
                apply_dfc=False,
                use_torch=True,
            )
            if config.beta > 0.0:
                draws = sample_perturbations_torch(
                    presc=initial_presc,
                    tol_spec=tol_spec,
                    n_samples=config.mc_samples_per_step,
                    generator=gen,
                    antithetic=(config.method == "stochastic_mc"),
                )
                pert_rms_list = []
                for draw in draws:
                    apply_parameters_torch(
                        optic, initial_presc, curvatures, thicknesses, pert=draw
                    )
                    r_p, _, _ = polychromatic_rms_spot(
                        optic=optic,
                        field_ys=initial_presc.field_ys,
                        wavelengths=initial_presc.wavelengths,
                        num_rays_ring=config.num_rays_ring,
                        apply_dfc=config.use_dfc,
                        max_bfd_shift_mm=config.max_bfd_shift_mm,
                        use_torch=True,
                    )
                    pert_rms_list.append(r_p)
                pert_rms = torch.stack(pert_rms_list)
                if config.method == "stochastic_mc":
                    tol_term = pert_rms.mean()
                else:
                    tol_term = compute_cvar(pert_rms, alpha=config.cvar_alpha)
                # Scale-invariant convex weighting keeps EFL/physical penalties balanced across beta
                w_nom = 1.0 / (1.0 + config.beta)
                w_tol = config.beta / (1.0 + config.beta)
                objective = w_nom * rms_nom + w_tol * tol_term + phys_pen
            else:
                objective = rms_nom + phys_pen
        else:
            raise ValueError(f"Unknown method: {config.method!r}")

        if torch.isfinite(objective):
            objective.backward()
            torch.nn.utils.clip_grad_norm_([u_curv, u_thick], max_norm=2.0)

            obj_val = float(objective.detach().item())
            # Track best checkpoint only during the main phase (post-warmup)
            if (not in_warmup or config.method == "nominal") and obj_val < best_obj and phys_info["phys_pen"] < 1e-2:
                best_obj = obj_val
                best_curv = curvatures.detach().cpu().numpy().copy()
                best_thick = thicknesses.detach().cpu().numpy().copy()

            optimizer.step()
            scheduler.step()

            # Hard physical safety clamp after step
            with torch.no_grad():
                for idx in initial_presc.glass_surface_indices:
                    k = initial_presc.active_thickness_indices.index(idx)
                    u_thick[k].clamp_(min=0.5 * config.min_glass_thickness_mm / float(thick_scale[k]))
                for idx in initial_presc.air_surface_indices:
                    k = initial_presc.active_thickness_indices.index(idx)
                    min_val = 2.0 if idx == initial_presc.bfd_surface_index else 0.2
                    u_thick[k].clamp_(min=min_val / float(thick_scale[k]))
                u_curv.clamp_(
                    min=-1.5 * config.max_curvature_inv_mm / curv_scale,
                    max=1.5 * config.max_curvature_inv_mm / curv_scale,
                )

            history.append(
                {
                    "step": float(step),
                    "objective": obj_val,
                    "nominal_rms_um": float(rms_nom.detach().item()) * 1000.0,
                    "tol_term_um": float(tol_term.detach().item()) * 1000.0,
                    "efl_mm": phys_info["efl_mm"],
                    "phys_pen": phys_info["phys_pen"],
                }
            )
        else:
            # Recover to best known parameters if a step destabilizes ray tracing
            with torch.no_grad():
                u_curv.copy_(torch.tensor(best_curv, dtype=torch.float64) / curv_scale)
                u_thick.copy_(torch.tensor(best_thick, dtype=torch.float64) / thick_scale)

    # Final prescription + exact BFD refocus on nominal system so nominal image plane is centered
    final_presc = initial_presc.copy()
    final_presc.curvatures = best_curv
    final_presc.thicknesses = best_thick

    # Fine-tune BFD on nominal system in NumPy for exact paraxial/geometric best focus
    be.set_backend("numpy")
    optic_np = build_optic_from_prescription(final_presc, backend="numpy")
    _, dz_nom, _ = polychromatic_rms_spot(
        optic=optic_np,
        field_ys=final_presc.field_ys,
        wavelengths=final_presc.wavelengths,
        num_rays_ring=6,
        apply_dfc=True,
        max_bfd_shift_mm=config.max_bfd_shift_mm,
        use_torch=False,
    )
    bfd_k = final_presc.active_thickness_indices.index(final_presc.bfd_surface_index)
    final_presc.thicknesses[bfd_k] += float(dz_nom)

    optic_np = build_optic_from_prescription(final_presc, backend="numpy")
    final_rms_mm, _, _ = polychromatic_rms_spot(
        optic=optic_np,
        field_ys=final_presc.field_ys,
        wavelengths=final_presc.wavelengths,
        num_rays_ring=6,
        apply_dfc=False,
        use_torch=False,
    )
    final_efl = float(optic_np.paraxial.f2())

    return OptimizationResult(
        method=config.method,
        beta=config.beta,
        use_dfc=config.use_dfc,
        prescription=final_presc,
        history=history,
        elapsed_sec=time.perf_counter() - t0,
        final_nominal_rms_um=float(final_rms_mm) * 1000.0,
        final_efl_mm=final_efl,
    )
