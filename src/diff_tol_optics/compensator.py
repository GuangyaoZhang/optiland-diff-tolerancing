"""Closed-Form Differentiable Focus Compensator (DFC) and polychromatic RMS spot evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch


@dataclass
class RayBundleData:
    """Image-plane ray intersections and direction cosines for one (field, wavelength)."""

    x: AnyTensor
    y: AnyTensor
    L: AnyTensor
    M: AnyTensor
    N: AnyTensor
    valid_mask: AnyTensor
    weight: float = 1.0


AnyTensor = torch.Tensor | np.ndarray


def _is_torch(val: AnyTensor) -> bool:
    return isinstance(val, torch.Tensor)


def compute_optimal_focus_shift(
    bundles: Sequence[RayBundleData],
    max_shift_mm: float | None = 1.5,
    eps: float = 1e-12,
) -> AnyTensor:
    """Solve in closed form for the axial focus shift dz* minimizing weighted RMS spot variance.

    For each ray intersecting the image plane at (x_i, y_i) with direction cosines (L_i, M_i, N_i),
    propagating the image plane by axial shift dz yields:
        x_i(dz) = x_i + (L_i / N_i) * dz,   y_i(dz) = y_i + (M_i / N_i) * dz.

    Minimizing sum_{k} w_k * Var(x(dz), y(dz)) is strictly quadratic in dz with exact minimizer:
        dz* = - sum_k w_k * mean(u_k * p_k + v_k * q_k) / (sum_k w_k * mean(p_k^2 + q_k^2) + eps)
    where u_k = x_k - mean(x_k), p_k = (L_k/N_k) - mean(L_k/N_k), and similarly for y, M/N.
    """
    use_torch = _is_torch(bundles[0].x)
    if use_torch:
        num = bundles[0].x.new_tensor(0.0)
        den = bundles[0].x.new_tensor(0.0)
        for b in bundles:
            mask = b.valid_mask
            n_valid = mask.sum()
            if n_valid < 2:
                continue
            w = b.weight / n_valid
            x = b.x[mask]
            y = b.y[mask]
            px = b.L[mask] / b.N[mask]
            py = b.M[mask] / b.N[mask]
            u = x - x.mean()
            v = y - y.mean()
            dp = px - px.mean()
            dq = py - py.mean()
            num = num + w * (u * dp + v * dq).sum()
            den = den + w * (dp * dp + dq * dq).sum()
        dz = -num / (den + eps)
        if max_shift_mm is not None and max_shift_mm > 0:
            # Smooth differentiable bound preserving exact slope near dz=0
            dz = max_shift_mm * torch.tanh(dz / max_shift_mm)
        return dz

    num_f = 0.0
    den_f = 0.0
    for b in bundles:
        mask = b.valid_mask
        n_valid = int(np.sum(mask))
        if n_valid < 2:
            continue
        w = b.weight / n_valid
        x = b.x[mask]
        y = b.y[mask]
        px = b.L[mask] / b.N[mask]
        py = b.M[mask] / b.N[mask]
        u = x - np.mean(x)
        v = y - np.mean(y)
        dp = px - np.mean(px)
        dq = py - np.mean(py)
        num_f += w * float(np.sum(u * dp + v * dq))
        den_f += w * float(np.sum(dp * dp + dq * dq))
    dz_f = -num_f / (den_f + eps)
    if max_shift_mm is not None and max_shift_mm > 0:
        dz_f = float(np.clip(dz_f, -max_shift_mm, max_shift_mm))
    return dz_f


def apply_focus_shift(
    bundles: Sequence[RayBundleData],
    dz: AnyTensor,
) -> list[tuple[AnyTensor, AnyTensor, AnyTensor, float]]:
    """Return shifted (x_shifted, y_shifted, valid_mask, weight) for each ray bundle."""
    out = []
    for b in bundles:
        x_s = b.x + (b.L / b.N) * dz
        y_s = b.y + (b.M / b.N) * dz
        out.append((x_s, y_s, b.valid_mask, b.weight))
    return out


def trace_polychromatic_bundles(
    optic,
    field_ys: Sequence[float],
    wavelengths: Sequence[float],
    num_rays_ring: int = 4,
    field_weights: Sequence[float] | None = None,
    use_torch: bool = True,
) -> list[RayBundleData]:
    """Trace hexapolar ray bundles across all (field, wavelength) pairs."""
    if field_weights is None:
        field_weights = [1.0] * len(field_ys)

    bundles: list[RayBundleData] = []
    for hy, fw in zip(field_ys, field_weights, strict=True):
        for wl in wavelengths:
            rays = optic.trace(
                Hx=0.0,
                Hy=float(hy),
                wavelength=float(wl),
                num_rays=num_rays_ring,
                distribution="hexapolar",
            )
            if use_torch:
                valid = (
                    torch.isfinite(rays.x)
                    & torch.isfinite(rays.y)
                    & torch.isfinite(rays.L)
                    & torch.isfinite(rays.M)
                    & torch.isfinite(rays.N)
                    & (torch.abs(rays.N) > 1e-4)
                    & (rays.i > 0.0)
                )
            else:
                x = np.asarray(rays.x, dtype=np.float64)
                y = np.asarray(rays.y, dtype=np.float64)
                L = np.asarray(rays.L, dtype=np.float64)
                M = np.asarray(rays.M, dtype=np.float64)
                N = np.asarray(rays.N, dtype=np.float64)
                inten = np.asarray(rays.i, dtype=np.float64)
                valid = (
                    np.isfinite(x)
                    & np.isfinite(y)
                    & np.isfinite(L)
                    & np.isfinite(M)
                    & np.isfinite(N)
                    & (np.abs(N) > 1e-4)
                    & (inten > 0.0)
                )
                bundles.append(
                    RayBundleData(x=x, y=y, L=L, M=M, N=N, valid_mask=valid, weight=fw)
                )
                continue

            bundles.append(
                RayBundleData(
                    x=rays.x,
                    y=rays.y,
                    L=rays.L,
                    M=rays.M,
                    N=rays.N,
                    valid_mask=valid,
                    weight=fw,
                )
            )
    return bundles


def polychromatic_rms_spot(
    optic,
    field_ys: Sequence[float],
    wavelengths: Sequence[float],
    num_rays_ring: int = 4,
    apply_dfc: bool = True,
    max_bfd_shift_mm: float | None = 1.5,
    field_weights: Sequence[float] | None = None,
    use_torch: bool = True,
) -> tuple[AnyTensor, AnyTensor, list[AnyTensor]]:
    """Compute weighted polychromatic RMS spot radius (mm), optional optimal BFD shift, and per-field RMS.

    Note: Centroid is computed per field across all wavelengths (polychromatic centroid),
    so lateral chromatic aberration is properly penalized in the RMS spot metric.
    """
    bundles = trace_polychromatic_bundles(
        optic=optic,
        field_ys=field_ys,
        wavelengths=wavelengths,
        num_rays_ring=num_rays_ring,
        field_weights=field_weights,
        use_torch=use_torch,
    )

    # Group bundles by field so centroid is polychromatic per field
    n_wl = len(wavelengths)
    n_fields = len(field_ys)
    grouped_bundles: list[RayBundleData] = []
    for f_idx in range(n_fields):
        sub = bundles[f_idx * n_wl : (f_idx + 1) * n_wl]
        if use_torch:
            grouped_bundles.append(
                RayBundleData(
                    x=torch.cat([b.x for b in sub]),
                    y=torch.cat([b.y for b in sub]),
                    L=torch.cat([b.L for b in sub]),
                    M=torch.cat([b.M for b in sub]),
                    N=torch.cat([b.N for b in sub]),
                    valid_mask=torch.cat([b.valid_mask for b in sub]),
                    weight=sub[0].weight,
                )
            )
        else:
            grouped_bundles.append(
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

    if apply_dfc:
        dz = compute_optimal_focus_shift(grouped_bundles, max_shift_mm=max_bfd_shift_mm)
    else:
        dz = grouped_bundles[0].x.new_tensor(0.0) if use_torch else 0.0

    shifted = apply_focus_shift(grouped_bundles, dz)

    if use_torch:
        total_ms = grouped_bundles[0].x.new_tensor(0.0)
        total_w = 0.0
        per_field: list[torch.Tensor] = []
        for x_s, y_s, mask, w in shifted:
            n_valid = mask.sum()
            if n_valid < 2:
                # High smooth fallback penalty if ray bundle suffers total internal reflection
                f_ms = grouped_bundles[0].x.new_tensor(1.0)
            else:
                xv = x_s[mask]
                yv = y_s[mask]
                f_ms = ((xv - xv.mean()) ** 2 + (yv - yv.mean()) ** 2).mean()
            per_field.append(torch.sqrt(f_ms + 1e-16))
            total_ms = total_ms + w * f_ms
            total_w += w
        rms = torch.sqrt(total_ms / max(total_w, 1e-12) + 1e-16)
        return rms, dz, per_field

    total_ms_f = 0.0
    total_w_f = 0.0
    per_field_f: list[float] = []
    for x_s, y_s, mask, w in shifted:
        n_valid = int(np.sum(mask))
        if n_valid < 2:
            f_ms_f = 1.0
        else:
            xv = x_s[mask]
            yv = y_s[mask]
            f_ms_f = float(np.mean((xv - np.mean(xv)) ** 2 + (yv - np.mean(yv)) ** 2))
        per_field_f.append(float(np.sqrt(f_ms_f)))
        total_ms_f += w * f_ms_f
        total_w_f += w
    rms_f = float(np.sqrt(total_ms_f / max(total_w_f, 1e-12)))
    return rms_f, dz, per_field_f
