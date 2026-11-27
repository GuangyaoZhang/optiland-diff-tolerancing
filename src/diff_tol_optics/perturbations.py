"""Manufacturing and alignment perturbation specifications and samplers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from diff_tol_optics.systems import LensPrescription


@dataclass(frozen=True)
class ToleranceSpec:
    """Standard deviation of Gaussian manufacturing & alignment perturbations."""

    curvature_rel_std: float = 0.004  # relative to reference curvature scale
    thickness_std_mm: float = 0.05  # mm
    decenter_std_mm: float = 0.04  # mm (x and y)
    tilt_std_rad: float = 0.0020  # rad (rx and ry)
    min_ref_curvature: float = 0.005  # 1/mm floor for nearly flat surfaces

    def curvature_std_vector(self, presc: LensPrescription) -> np.ndarray:
        """Fixed physical curvature perturbation std (1/mm) per perturbed surface."""
        ref_c = (
            presc.reference_curvatures
            if presc.reference_curvatures is not None
            else presc.curvatures
        )
        curv_map = {
            idx: abs(float(ref_c[k]))
            for k, idx in enumerate(presc.active_curvature_indices)
        }
        return np.array(
            [
                self.curvature_rel_std * max(curv_map.get(idx, 0.0), self.min_ref_curvature)
                for idx in presc.perturb_surface_indices
            ],
            dtype=np.float64,
        )

    def thickness_std_vector(self, presc: LensPrescription) -> np.ndarray:
        """Thickness perturbation std (mm); BFD surface is the compensator so std=0."""
        return np.array(
            [
                0.0 if idx == presc.bfd_surface_index else self.thickness_std_mm
                for idx in presc.perturb_surface_indices
            ],
            dtype=np.float64,
        )

    def decenter_std_vector(self, presc: LensPrescription) -> np.ndarray:
        return np.full(len(presc.perturb_surface_indices), self.decenter_std_mm, dtype=np.float64)

    def tilt_std_vector(self, presc: LensPrescription) -> np.ndarray:
        return np.full(len(presc.perturb_surface_indices), self.tilt_std_rad, dtype=np.float64)

    def full_std_vector(self, presc: LensPrescription) -> np.ndarray:
        """Concatenated standard deviation vector [dc, dt, dx, dy, rx, ry]."""
        return np.concatenate(
            [
                self.curvature_std_vector(presc),
                self.thickness_std_vector(presc),
                self.decenter_std_vector(presc),
                self.decenter_std_vector(presc),
                self.tilt_std_vector(presc),
                self.tilt_std_vector(presc),
            ]
        )


@dataclass
class PerturbationDraw:
    """Single realization of surface perturbations [dc, dt, dx, dy, rx, ry]."""

    dc: torch.Tensor | np.ndarray
    dt: torch.Tensor | np.ndarray
    dx: torch.Tensor | np.ndarray
    dy: torch.Tensor | np.ndarray
    rx: torch.Tensor | np.ndarray
    ry: torch.Tensor | np.ndarray

    @classmethod
    def zeros_torch(cls, n_surf: int, requires_grad: bool = False) -> PerturbationDraw:
        return cls(
            dc=torch.zeros(n_surf, dtype=torch.float64, requires_grad=requires_grad),
            dt=torch.zeros(n_surf, dtype=torch.float64, requires_grad=requires_grad),
            dx=torch.zeros(n_surf, dtype=torch.float64, requires_grad=requires_grad),
            dy=torch.zeros(n_surf, dtype=torch.float64, requires_grad=requires_grad),
            rx=torch.zeros(n_surf, dtype=torch.float64, requires_grad=requires_grad),
            ry=torch.zeros(n_surf, dtype=torch.float64, requires_grad=requires_grad),
        )

    @classmethod
    def from_flat_torch(cls, vec: torch.Tensor, n_surf: int) -> PerturbationDraw:
        return cls(
            dc=vec[0:n_surf],
            dt=vec[n_surf : 2 * n_surf],
            dx=vec[2 * n_surf : 3 * n_surf],
            dy=vec[3 * n_surf : 4 * n_surf],
            rx=vec[4 * n_surf : 5 * n_surf],
            ry=vec[5 * n_surf : 6 * n_surf],
        )


def sample_perturbations_torch(
    presc: LensPrescription,
    tol_spec: ToleranceSpec,
    n_samples: int,
    generator: torch.Generator | None = None,
    antithetic: bool = True,
) -> list[PerturbationDraw]:
    """Sample Gaussian perturbations in PyTorch (with optional antithetic variates for low variance)."""
    n_p = len(presc.perturb_surface_indices)
    std_vec = torch.tensor(tol_spec.full_std_vector(presc), dtype=torch.float64)

    if antithetic and n_samples >= 2:
        half = (n_samples + 1) // 2
        z_half = torch.randn((half, 6 * n_p), dtype=torch.float64, generator=generator)
        z = torch.cat([z_half, -z_half], dim=0)[:n_samples]
    else:
        z = torch.randn((n_samples, 6 * n_p), dtype=torch.float64, generator=generator)

    draws = z * std_vec.unsqueeze(0)
    return [PerturbationDraw.from_flat_torch(draws[k], n_p) for k in range(n_samples)]


def sample_perturbations_numpy(
    presc: LensPrescription,
    tol_spec: ToleranceSpec,
    n_samples: int,
    seed: int = 2026,
) -> list[PerturbationDraw]:
    """Deterministic NumPy Monte Carlo sampler for independent validation."""
    rng = np.random.default_rng(seed)
    n_p = len(presc.perturb_surface_indices)
    std_vec = tol_spec.full_std_vector(presc)
    draws = rng.normal(loc=0.0, scale=std_vec, size=(n_samples, 6 * n_p))
    return [
        PerturbationDraw(
            dc=draws[k, 0:n_p],
            dt=draws[k, n_p : 2 * n_p],
            dx=draws[k, 2 * n_p : 3 * n_p],
            dy=draws[k, 3 * n_p : 4 * n_p],
            rx=draws[k, 4 * n_p : 5 * n_p],
            ry=draws[k, 5 * n_p : 6 * n_p],
        )
        for k in range(n_samples)
    ]
