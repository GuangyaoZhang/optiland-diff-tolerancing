"""Publication-grade figure generation for Tolerance-Aware Differentiable Optical Design."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optiland.backend as be

from diff_tol_optics.systems import LensPrescription, build_optic_from_prescription
from diff_tol_optics.validation import MonteCarloReport

METHOD_COLORS = {
    "patent": "#6c757d",
    "nominal": "#d62728",
    "jacobian_sens": "#ff7f0e",
    "stochastic_mc": "#1f77b4",
    "stochastic_cvar": "#2ca02c",
    "stochastic_mc_no_dfc": "#9467bd",
}

METHOD_LABELS = {
    "patent": "Reference Patent",
    "nominal": "Nominal Diff. Opt.",
    "jacobian_sens": "Jacobian Sens. Reg.",
    "stochastic_mc": "Stochastic MC + DFC",
    "stochastic_cvar": "Stochastic CVaR + DFC",
    "stochastic_mc_no_dfc": "Stochastic MC (No DFC)",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.8,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.dpi": 220,
            "savefig.bbox": "tight",
        }
    )


def _draw_lens_2d(ax: plt.Axes, presc: LensPrescription, title: str) -> None:
    """Draw clean 2D lens cross-section + traced fan rays in the YZ plane."""
    be.set_backend("numpy")
    optic = build_optic_from_prescription(presc, backend="numpy")

    n_surf = len(optic.surfaces)
    # Trace chief + marginal rays for fields 0 and 1
    field_colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for f_idx, hy in enumerate(presc.field_ys):
        col = field_colors[f_idx % len(field_colors)]
        optic.surfaces.store_data = True
        optic.trace(
            Hx=0.0,
            Hy=float(hy),
            wavelength=presc.primary_wavelength,
            num_rays=5,
            distribution="line_y",
        )
        zs = np.asarray(optic.surfaces.z, dtype=np.float64)
        ys = np.asarray(optic.surfaces.y, dtype=np.float64)
        # Skip object surface (index 0 at -inf)
        if zs.shape[0] >= n_surf:
            zs = zs[1:]
            ys = ys[1:]
        for r_idx in range(ys.shape[1]):
            if np.all(np.isfinite(zs[:, r_idx])) and np.all(np.isfinite(ys[:, r_idx])):
                ax.plot(zs[:, r_idx], ys[:, r_idx], color=col, lw=0.85, alpha=0.8)

    # Draw surface profiles
    for s_idx in range(1, n_surf):
        surf = optic.surfaces[s_idx]
        z0 = float(surf.geometry.cs.z)
        r_semi = presc.semi_diameters_mm.get(s_idx, 12.0)
        if s_idx == n_surf - 1:
            ax.plot([z0, z0], [-r_semi * 1.1, r_semi * 1.1], color="#111111", lw=2.2)
            continue
        R = float(surf.geometry.radius)
        y_pts = np.linspace(-r_semi, r_semi, 80)
        if np.isinf(R) or abs(R) > 1e5:
            z_pts = np.full_like(y_pts, z0)
        else:
            c = 1.0 / R
            rad = np.maximum(1.0 - (c * y_pts) ** 2, 1e-6)
            z_pts = z0 + (c * y_pts**2) / (1.0 + np.sqrt(rad))
        ls = "--" if surf.is_stop else "-"
        ax.plot(z_pts, y_pts, color="#222222", lw=1.4, ls=ls)

    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Axial z (mm)")
    ax.set_ylabel("Height y (mm)")
    ax.set_aspect("equal", adjustable="datalim")


def _draw_spot_panel(ax: plt.Axes, presc: LensPrescription, title: str) -> None:
    """Draw polychromatic full-field (Hy=1.0) spot diagram in microns."""
    be.set_backend("numpy")
    optic = build_optic_from_prescription(presc, backend="numpy")
    wl_colors = ["#1f77b4", "#2ca02c", "#d62728"]
    all_x, all_y = [], []
    per_wl = []
    for w_idx, wl in enumerate(presc.wavelengths):
        rays = optic.trace(Hx=0.0, Hy=1.0, wavelength=wl, num_rays=6, distribution="hexapolar")
        x = np.asarray(rays.x, dtype=np.float64)
        y = np.asarray(rays.y, dtype=np.float64)
        mask = np.isfinite(x) & np.isfinite(y) & (np.asarray(rays.i) > 0)
        per_wl.append((wl, wl_colors[w_idx % 3], x[mask], y[mask]))
        all_x.append(x[mask])
        all_y.append(y[mask])
    cx = float(np.mean(np.concatenate(all_x)))
    cy = float(np.mean(np.concatenate(all_y)))
    for wl, col, x, y in per_wl:
        ax.scatter(
            (x - cx) * 1000.0,
            (y - cy) * 1000.0,
            s=8,
            alpha=0.75,
            color=col,
            label=f"{int(round(wl * 1000))} nm",
        )
    rms = np.sqrt(
        np.mean((np.concatenate(all_x) - cx) ** 2 + (np.concatenate(all_y) - cy) ** 2)
    ) * 1000.0
    ax.set_title(f"{title}\nFull-Field RMS = {rms:.1f} µm", fontweight="bold")
    ax.set_xlabel("Δx (µm)")
    ax.set_ylabel("Δy (µm)")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper right", framealpha=0.85, markerscale=1.4)


def plot_layouts_and_spots(
    cooke_nom: LensPrescription,
    cooke_cvar: LensPrescription,
    dg_nom: LensPrescription,
    dg_cvar: LensPrescription,
    out_path: Path,
) -> None:
    _configure_style()
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 7.2))
    _draw_lens_2d(axes[0, 0], cooke_nom, "Cooke Triplet — Nominal Opt.")
    _draw_spot_panel(axes[0, 1], cooke_nom, "Cooke — Nominal")
    _draw_lens_2d(axes[0, 2], cooke_cvar, "Cooke Triplet — CVaR + DFC")
    _draw_spot_panel(axes[0, 3], cooke_cvar, "Cooke — CVaR + DFC")

    _draw_lens_2d(axes[1, 0], dg_nom, "Double Gauss — Nominal Opt.")
    _draw_spot_panel(axes[1, 1], dg_nom, "Double Gauss — Nominal")
    _draw_lens_2d(axes[1, 2], dg_cvar, "Double Gauss — CVaR + DFC")
    _draw_spot_panel(axes[1, 3], dg_cvar, "Double Gauss — CVaR + DFC")

    fig.suptitle(
        "Optical Layouts and Full-Field Polychromatic Spot Diagrams: Nominal vs. Tolerance-Aware (CVaR + DFC)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_mc_yield_distributions(
    cooke_reports: dict[str, MonteCarloReport],
    dg_reports: dict[str, MonteCarloReport],
    out_path: Path,
) -> None:
    _configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8))

    methods = ["nominal", "jacobian_sens", "stochastic_mc", "stochastic_cvar"]
    datasets = [
        ("Cooke Triplet (N=500 MC Builds, BFD Compensated)", cooke_reports, 0),
        ("Double Gauss (N=400 MC Builds, BFD Compensated)", dg_reports, 1),
    ]

    for title, reports, row in datasets:
        ax_hist = axes[row, 0]
        ax_cdf = axes[row, 1]

        all_p99 = max(float(np.percentile(reports[m].mc_rms_um, 99.0)) for m in methods if m in reports)
        bins = np.linspace(0.0, all_p99 * 1.05, 36)

        for m in methods:
            if m not in reports:
                continue
            rep = reports[m]
            col = METHOD_COLORS[m]
            lbl = f"{METHOD_LABELS[m]} (P95={rep.p95_rms_um:.1f} µm)"
            ax_hist.hist(
                rep.mc_rms_um,
                bins=bins,
                density=True,
                alpha=0.28,
                color=col,
                edgecolor=col,
                linewidth=1.1,
                label=lbl,
            )
            ax_hist.axvline(rep.p95_rms_um, color=col, ls="--", lw=1.4)

            s_vals = np.sort(rep.mc_rms_um)
            cdf = np.arange(1, len(s_vals) + 1) / len(s_vals) * 100.0
            ax_cdf.plot(s_vals, cdf, color=col, lw=2.2, label=lbl)

        ax_hist.set_title(f"{title} — Distribution", fontweight="bold")
        ax_hist.set_xlabel("As-Built Compensated Polychromatic RMS Spot (µm)")
        ax_hist.set_ylabel("Probability Density")
        ax_hist.set_xlim(0.0, all_p99 * 1.05)
        ax_hist.legend(loc="upper right", framealpha=0.9)

        ax_cdf.axhline(90.0, color="#555555", ls=":", lw=1.1, label="90% / 95% Yield")
        ax_cdf.axhline(95.0, color="#555555", ls="-.", lw=1.1)
        ax_cdf.set_title(f"{title} — Cumulative Yield (CDF)", fontweight="bold")
        ax_cdf.set_xlabel("As-Built RMS Spot Specification Threshold (µm)")
        ax_cdf.set_ylabel("Manufacturing Yield (%)")
        ax_cdf.set_xlim(0.0, all_p99 * 1.05)
        ax_cdf.set_ylim(0.0, 102.0)
        ax_cdf.legend(loc="lower right", framealpha=0.9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_pareto_frontier(
    pareto_rows: list[dict[str, Any]],
    ablation_points: dict[str, dict[str, float]],
    out_path: Path,
) -> None:
    _configure_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    nom_vals = [r["nominal_rms_um"] for r in pareto_rows]
    p95_vals = [r["p95_rms_um"] for r in pareto_rows]
    mean_vals = [r["mean_rms_um"] for r in pareto_rows]
    betas = [r["beta"] for r in pareto_rows]

    ax1.plot(nom_vals, p95_vals, "-o", color="#2ca02c", lw=2.2, ms=7, label="CVaR + DFC Pareto Sweep (β)")
    ax1.plot(nom_vals, mean_vals, "--s", color="#1f77b4", lw=1.6, ms=5.5, alpha=0.8, label="Mean As-Built RMS")

    offsets = [
        (8, 12),
        (10, -14),
        (-28, 12),
        (-12, -16),
        (-18, 12),
        (8, -15),
        (-26, -14),
    ]
    for idx, (x, y, b) in enumerate(zip(nom_vals, p95_vals, betas, strict=True)):
        dx_pt, dy_pt = offsets[idx % len(offsets)]
        ax1.annotate(
            f"β={b:g}",
            (x, y),
            textcoords="offset points",
            xytext=(dx_pt, dy_pt),
            fontsize=8.2,
            fontweight="bold",
            arrowprops={"arrowstyle": "-", "color": "#555555", "lw": 0.7, "alpha": 0.7},
        )

    # Overlay key comparison points (e.g. No-DFC ablation, Jacobian sensitivity)
    markers = {"stochastic_mc_no_dfc": ("X", 110), "jacobian_sens": ("D", 75), "patent": ("*", 130)}
    for key, pt in ablation_points.items():
        mk, sz = markers.get(key, ("^", 80))
        ax1.scatter(
            [pt["nominal_rms_um"]],
            [pt["p95_rms_um"]],
            color=METHOD_COLORS.get(key, "#333333"),
            marker=mk,
            s=sz,
            zorder=6,
            edgecolor="black",
            linewidth=0.6,
            label=f"{METHOD_LABELS.get(key, key)} (P95={pt['p95_rms_um']:.1f} µm)",
        )

    ax1.set_title("Nominal vs. As-Built P95 Pareto Frontier (Cooke Triplet)", fontweight="bold")
    ax1.set_xlabel("Nominal Polychromatic RMS Spot (µm)")
    ax1.set_ylabel("As-Built Compensated RMS Spot (µm)")
    ax1.margins(x=0.08, y=0.12)
    ax1.legend(loc="lower left", fontsize=8.0, framealpha=0.92)

    # Right panel: Yield vs beta across multiple RMS spec thresholds
    threshold_keys = [k for k in pareto_rows[0] if k.startswith("yield_le_")]
    palette = ["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"]
    x_idx = np.arange(len(betas))
    for i, tk in enumerate(threshold_keys):
        vals = [r[tk] for r in pareto_rows]
        lbl = tk.replace("yield_le_", "Spec ≤ ").replace("um", " µm")
        ax2.plot(x_idx, vals, "-o", color=palette[i % len(palette)], lw=2.0, ms=6, label=lbl)

    ax2.set_xticks(x_idx)
    ax2.set_xticklabels([f"{b:g}" for b in betas])
    ax2.set_title("Manufacturing Yield vs. Tolerance Weight β", fontweight="bold")
    ax2.set_xlabel("Tolerance Weight β (CVaR + DFC)")
    ax2.set_ylabel("Monte Carlo Production Yield (%)")
    ax2.set_ylim(-2.0, 108.0)
    ax2.legend(loc="upper left", ncol=2, fontsize=8.3, framealpha=0.92)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_tornado_sensitivity(
    nom_tornado: list[dict[str, Any]],
    cvar_tornado: list[dict[str, Any]],
    system_title: str,
    out_path: Path,
    top_k: int = 12,
) -> None:
    _configure_style()
    cvar_map = {r["label"]: r for r in cvar_tornado}
    top = nom_tornado[:top_k][::-1]  # ascending so largest at top

    labels = [r["label"] for r in top]
    nom_deg = [max(0.0, r["max_degradation_um"]) for r in top]
    cvar_deg = [max(0.0, cvar_map[r["label"]]["max_degradation_um"]) for r in top]

    y = np.arange(len(labels))
    h = 0.37

    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    ax.barh(y + h / 2, nom_deg, height=h, color=METHOD_COLORS["nominal"], alpha=0.88, label="Nominal Diff. Opt.")
    ax.barh(y - h / 2, cvar_deg, height=h, color=METHOD_COLORS["stochastic_cvar"], alpha=0.88, label="Stochastic CVaR + DFC")

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Worst-Case ±1σ Compensated RMS Degradation ΔRMS (µm)")
    ax.set_title(
        f"Per-Parameter Tolerance Sensitivity Breakdown ({system_title}, Top-{top_k} Critical Tolerances)",
        fontweight="bold",
    )
    ax.legend(loc="lower right", framealpha=0.92)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_mtf_and_convergence(
    cooke_histories: dict[str, list[dict[str, float]]],
    cooke_reports: dict[str, MonteCarloReport],
    dg_reports: dict[str, MonteCarloReport],
    out_path: Path,
) -> None:
    _configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    methods = ["nominal", "jacobian_sens", "stochastic_mc", "stochastic_cvar"]

    # Panel 1: Optimization convergence (log-scale Cooke Triplet nominal RMS trajectory)
    ax0 = axes[0]
    if cooke_histories:
        for m in methods:
            if m not in cooke_histories:
                continue
            hist = cooke_histories[m]
            steps = [h["step"] for h in hist]
            nom_rms = [h["nominal_rms_um"] for h in hist]
            ax0.plot(steps, nom_rms, color=METHOD_COLORS[m], lw=1.9, label=METHOD_LABELS[m])
        ax0.set_yscale("log")
        ax0.axvline(70, color="#666666", ls=":", lw=1.2, label="Warmup → Tol-Aware")
        ax0.set_title("Cooke Triplet — Nominal RMS Trajectory (Log)", fontweight="bold")
        ax0.set_xlabel("Adam Optimization Step")
        ax0.set_ylabel("Nominal Polychromatic RMS Spot (µm)")
        ax0.legend(loc="upper right", fontsize=8.0, framealpha=0.9)
    else:
        # Fallback: grouped bar comparison of Nominal / Mean / P95 across methods (Double Gauss)
        x = np.arange(len(methods))
        w = 0.25
        nom_v = [dg_reports[m].nominal_rms_um for m in methods]
        mean_v = [dg_reports[m].mean_rms_um for m in methods]
        p95_v = [dg_reports[m].p95_rms_um for m in methods]
        ax0.bar(x - w, nom_v, width=w, label="Nominal RMS", color="#4c78a8")
        ax0.bar(x, mean_v, width=w, label="MC Mean RMS", color="#f58518")
        ax0.bar(x + w, p95_v, width=w, label="MC P95 RMS", color="#e45756")
        ax0.set_xticks(x)
        ax0.set_xticklabels(["Nominal", "Jacobian", "Stoch. MC", "CVaR"], fontsize=8.5)
        ax0.set_title("Double Gauss — Nominal vs. As-Built RMS", fontweight="bold")
        ax0.set_ylabel("Polychromatic RMS Spot (µm)")
        ax0.legend(loc="upper right", fontsize=8.0, framealpha=0.9)

    # Panel 2 & 3: Nominal + Perturbed 10th-percentile FFT MTF
    for ax, title, reports in [
        (axes[1], "Cooke Triplet — Nominal & P10 As-Built MTF", cooke_reports),
        (axes[2], "Double Gauss — Nominal & P10 As-Built MTF", dg_reports),
    ]:
        for m in ["nominal", "jacobian_sens", "stochastic_mc", "stochastic_cvar"]:
            if m not in reports or reports[m].mtf_freqs is None:
                continue
            rep = reports[m]
            col = METHOD_COLORS[m]
            if rep.nominal_mtf_mean is not None:
                ax.plot(
                    rep.mtf_freqs,
                    rep.nominal_mtf_mean,
                    color=col,
                    lw=1.2,
                    ls="--",
                    alpha=0.55,
                )
            if rep.perturbed_mtf_p10 is not None:
                ax.plot(
                    rep.mtf_freqs,
                    rep.perturbed_mtf_p10,
                    color=col,
                    lw=2.1,
                    ls="-",
                    label=f"{METHOD_LABELS[m]} (P10)",
                )
        ax.plot([], [], color="#444444", ls="--", lw=1.2, label="Dashed = Nominal MTF")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Spatial Frequency (lp/mm)")
        ax.set_ylabel("Field-Averaged Diffraction MTF")
        ax.set_ylim(0.0, 1.03)
        ax.legend(loc="upper right", fontsize=7.6, framealpha=0.9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
