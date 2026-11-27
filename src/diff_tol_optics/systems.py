"""Optical system builders, parameterizations, and PyTorch/NumPy synchronization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import warnings

import numpy as np
import torch
import optiland.backend as be
from optiland.samples.objectives import CookeTriplet, DoubleGauss


@dataclass
class LensPrescription:
    """Canonical parameterization of a sequential multi-element refractive lens."""

    system_name: str
    curvatures: np.ndarray  # shape (n_active_curv,), 1/mm
    thicknesses: np.ndarray  # shape (n_active_thick,), mm (surface 1..N-2, last is BFD)
    active_curvature_indices: list[int]
    active_thickness_indices: list[int]
    glass_surface_indices: list[int]
    air_surface_indices: list[int]
    perturb_surface_indices: list[int]
    bfd_surface_index: int
    field_ys: list[float]  # normalized Hy in [0, 1]
    wavelengths: list[float]  # um
    primary_wavelength: float  # um
    target_efl_mm: float
    semi_diameters_mm: dict[int, float] = field(default_factory=dict)
    reference_curvatures: np.ndarray | None = None

    def copy(self) -> LensPrescription:
        return LensPrescription(
            system_name=self.system_name,
            curvatures=self.curvatures.copy(),
            thicknesses=self.thicknesses.copy(),
            active_curvature_indices=list(self.active_curvature_indices),
            active_thickness_indices=list(self.active_thickness_indices),
            glass_surface_indices=list(self.glass_surface_indices),
            air_surface_indices=list(self.air_surface_indices),
            perturb_surface_indices=list(self.perturb_surface_indices),
            bfd_surface_index=self.bfd_surface_index,
            field_ys=list(self.field_ys),
            wavelengths=list(self.wavelengths),
            primary_wavelength=self.primary_wavelength,
            target_efl_mm=self.target_efl_mm,
            semi_diameters_mm=dict(self.semi_diameters_mm),
            reference_curvatures=(
                None
                if self.reference_curvatures is None
                else self.reference_curvatures.copy()
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "system_name": self.system_name,
            "curvatures": self.curvatures.tolist(),
            "radii": [
                float("inf") if abs(c) < 1e-12 else float(1.0 / c)
                for c in self.curvatures
            ],
            "thicknesses": self.thicknesses.tolist(),
            "active_curvature_indices": self.active_curvature_indices,
            "active_thickness_indices": self.active_thickness_indices,
            "bfd_surface_index": self.bfd_surface_index,
            "target_efl_mm": self.target_efl_mm,
        }


def _instantiate_base_optic(system_name: str):
    if system_name == "cooke_triplet":
        return CookeTriplet()
    if system_name == "double_gauss":
        return DoubleGauss()
    raise ValueError(f"Unsupported system_name: {system_name!r}")


def build_system_spec(
    system_name: str,
    detune_scale: float = 0.0,
    seed: int = 42,
) -> tuple[LensPrescription, LensPrescription]:
    """Return (initial_prescription, reference_patent_prescription).

    If ``detune_scale > 0``, the initial prescription is deterministically
    detuned from the patent starting point so that every optimizer must
    genuinely rediscover an aberration-corrected solution.
    """
    prev_backend = be.get_backend()
    be.set_backend("numpy")
    try:
        optic = _instantiate_base_optic(system_name)
        n_surf = len(optic.surfaces)

        if system_name == "cooke_triplet":
            active_curv = [1, 2, 3, 4, 5, 6]
            active_thick = [1, 2, 3, 4, 5, 6]
            glass_idx = [1, 3, 5]
            air_idx = [2, 4, 6]
            perturb_idx = [1, 2, 3, 4, 5, 6]
            bfd_idx = 6
            target_efl = 50.0
            semi_d = {1: 9.5, 2: 9.5, 3: 6.5, 4: 6.5, 5: 8.5, 6: 8.5}
        elif system_name == "double_gauss":
            # Surfaces 4, 6 (stop), 8 are flat (R = inf) in DoubleGauss
            active_curv = [1, 2, 3, 5, 7, 9, 10, 11]
            active_thick = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
            glass_idx = [1, 3, 4, 7, 8, 10]
            air_idx = [2, 5, 6, 9, 11]
            perturb_idx = [1, 2, 3, 5, 7, 9, 10, 11]
            bfd_idx = 11
            target_efl = 100.0
            semi_d = {
                1: 24.0,
                2: 24.0,
                3: 20.0,
                4: 18.0,
                5: 15.0,
                6: 12.0,
                7: 15.0,
                8: 18.0,
                9: 20.0,
                10: 23.0,
                11: 23.0,
            }
        else:
            raise ValueError(f"Unsupported system_name: {system_name!r}")

        curvatures = np.array(
            [
                0.0
                if np.isinf(float(optic.surfaces[i].geometry.radius))
                else 1.0 / float(optic.surfaces[i].geometry.radius)
                for i in active_curv
            ],
            dtype=np.float64,
        )
        thicknesses = np.array(
            [float(optic.surfaces.get_thickness(i)[0]) for i in active_thick],
            dtype=np.float64,
        )
        field_ys = [float(hy) for _, hy in optic.fields.get_field_coords()]
        wavelengths = [float(w) for w in optic.wavelengths.get_wavelengths()]
        primary_wl = float(optic.primary_wavelength)
        assert n_surf == bfd_idx + 2

        patent = LensPrescription(
            system_name=system_name,
            curvatures=curvatures.copy(),
            thicknesses=thicknesses.copy(),
            active_curvature_indices=active_curv,
            active_thickness_indices=active_thick,
            glass_surface_indices=glass_idx,
            air_surface_indices=air_idx,
            perturb_surface_indices=perturb_idx,
            bfd_surface_index=bfd_idx,
            field_ys=field_ys,
            wavelengths=wavelengths,
            primary_wavelength=primary_wl,
            target_efl_mm=target_efl,
            semi_diameters_mm=semi_d,
            reference_curvatures=curvatures.copy(),
        )

        initial = patent.copy()
        if detune_scale > 0.0:
            rng = np.random.default_rng(seed)
            curv_jitter = rng.uniform(-detune_scale, detune_scale, size=curvatures.shape)
            thick_jitter = rng.uniform(
                -0.5 * detune_scale, 0.5 * detune_scale, size=thicknesses.shape
            )
            initial.curvatures = patent.curvatures * (1.0 + curv_jitter)
            # Only detune airspaces/thicknesses gently while keeping positive values
            initial.thicknesses = np.maximum(
                patent.thicknesses * (1.0 + thick_jitter), 0.5
            )

        return initial, patent
    finally:
        be.set_backend(prev_backend)


def build_optic_from_prescription(
    presc: LensPrescription,
    backend: str = "numpy",
):
    """Instantiate an Optiland Optic with the requested backend and prescription."""
    be.set_backend(backend)
    if backend == "torch":
        be.set_precision("float64")
        be.grad_mode.enable()

    optic = _instantiate_base_optic(presc.system_name)
    apply_parameters_numpy(optic, presc) if backend == "numpy" else apply_parameters_torch(
        optic,
        presc,
        torch.tensor(presc.curvatures, dtype=torch.float64),
        torch.tensor(presc.thicknesses, dtype=torch.float64),
        pert=None,
    )
    return optic


def apply_parameters_numpy(
    optic,
    presc: LensPrescription,
    curvatures: np.ndarray | None = None,
    thicknesses: np.ndarray | None = None,
    dc: np.ndarray | None = None,
    dt: np.ndarray | None = None,
    dx: np.ndarray | None = None,
    dy: np.ndarray | None = None,
    rx: np.ndarray | None = None,
    ry: np.ndarray | None = None,
) -> None:
    """Apply nominal + optional perturbation parameters to a NumPy-backend Optic."""
    curv = presc.curvatures if curvatures is None else curvatures
    thick = presc.thicknesses if thicknesses is None else thicknesses

    curv_map = {idx: float(curv[k]) for k, idx in enumerate(presc.active_curvature_indices)}
    pert_pos = {idx: k for k, idx in enumerate(presc.perturb_surface_indices)}

    # 1. Surface curvatures -> radii
    for idx, c_val in curv_map.items():
        if dc is not None and idx in pert_pos:
            c_val = c_val + float(dc[pert_pos[idx]])
        if abs(c_val) < 1e-8:
            c_val = 1e-8 if c_val >= 0 else -1e-8
        optic.surfaces[idx].geometry.radius = np.float64(1.0 / c_val)

    # 2. Cumulative z positions from thicknesses
    thick_map = {idx: float(thick[k]) for k, idx in enumerate(presc.active_thickness_indices)}
    z_cum = 0.0
    n_surf = len(optic.surfaces)
    optic.surfaces[1].geometry.cs.z = np.float64(0.0)
    for idx in range(1, n_surf - 1):
        t_val = thick_map[idx]
        if dt is not None and idx in pert_pos and idx != presc.bfd_surface_index:
            t_val = t_val + float(dt[pert_pos[idx]])
        z_cum += t_val
        optic.surfaces[idx + 1].geometry.cs.z = np.float64(z_cum)

    # 3. Decenters and tilts on all optical surfaces
    for idx in range(1, n_surf):
        cs = optic.surfaces[idx].geometry.cs
        if idx in pert_pos:
            p = pert_pos[idx]
            cs.x = np.float64(0.0 if dx is None else dx[p])
            cs.y = np.float64(0.0 if dy is None else dy[p])
            cs.rx = np.float64(0.0 if rx is None else rx[p])
            cs.ry = np.float64(0.0 if ry is None else ry[p])
        else:
            cs.x = np.float64(0.0)
            cs.y = np.float64(0.0)
            cs.rx = np.float64(0.0)
            cs.ry = np.float64(0.0)


def apply_parameters_torch(
    optic,
    presc: LensPrescription,
    curvatures: torch.Tensor,
    thicknesses: torch.Tensor,
    pert=None,
    force_nonzero_rot_probe: bool = False,
) -> None:
    """Apply differentiable PyTorch parameters + perturbations to an Optic.

    Preserves the PyTorch autograd computation graph through every curvature,
    thickness, lateral decenter, and surface tilt.
    """
    zero = curvatures.new_tensor(0.0)
    eps_c = curvatures.new_tensor(1e-7)
    probe = curvatures.new_tensor(1e-12) if force_nonzero_rot_probe else zero

    pert_pos = {idx: k for k, idx in enumerate(presc.perturb_surface_indices)}
    curv_pos = {idx: k for k, idx in enumerate(presc.active_curvature_indices)}
    thick_pos = {idx: k for k, idx in enumerate(presc.active_thickness_indices)}

    # 1. Surface curvatures -> radii (safe away from zero)
    for idx, k in curv_pos.items():
        c_val = curvatures[k]
        if pert is not None and pert.dc is not None and idx in pert_pos:
            c_val = c_val + pert.dc[pert_pos[idx]]
        # Smooth sign-preserving clamp away from 0
        sign = torch.where(c_val >= 0, curvatures.new_tensor(1.0), curvatures.new_tensor(-1.0))
        c_safe = sign * torch.clamp(torch.abs(c_val), min=float(eps_c))
        optic.surfaces[idx].geometry.radius = 1.0 / c_safe

    # 2. Cumulative z positions from thicknesses
    n_surf = len(optic.surfaces)
    z_cum = zero
    optic.surfaces[1].geometry.cs.z = z_cum
    for idx in range(1, n_surf - 1):
        t_val = thicknesses[thick_pos[idx]]
        if (
            pert is not None
            and pert.dt is not None
            and idx in pert_pos
            and idx != presc.bfd_surface_index
        ):
            t_val = t_val + pert.dt[pert_pos[idx]]
        z_cum = z_cum + t_val
        optic.surfaces[idx + 1].geometry.cs.z = z_cum

    # 3. Decenters and tilts
    for idx in range(1, n_surf):
        cs = optic.surfaces[idx].geometry.cs
        if pert is not None and idx in pert_pos:
            p = pert_pos[idx]
            cs.x = zero if pert.dx is None else pert.dx[p]
            cs.y = zero if pert.dy is None else pert.dy[p]
            # Optiland CoordinateSystem skips rotate_x/y when rx/ry == 0.0;
            # adding a 1e-12 probe when differentiating around zero ensures
            # exact non-null analytical gradients w.r.t. surface tilt.
            rx_val = zero if pert.rx is None else pert.rx[p]
            ry_val = zero if pert.ry is None else pert.ry[p]
            cs.rx = rx_val + probe if force_nonzero_rot_probe else rx_val
            cs.ry = ry_val + probe if force_nonzero_rot_probe else ry_val
        else:
            cs.x = zero
            cs.y = zero
            cs.rx = zero
            cs.ry = zero


def suppress_paraxial_warnings() -> None:
    """Silence repetitive Optiland/SciPy warnings during tilted/decentered tolerancing."""
    warnings.filterwarnings("ignore", message=".*paraxial ray tracing.*")
    warnings.filterwarnings("ignore", message=".*Optic.surface_group is deprecated.*")
    warnings.filterwarnings("ignore", message=".*Callback function specified.*")
