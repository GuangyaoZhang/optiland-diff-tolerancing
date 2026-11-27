"""One-command full reproduction of all experiments and publication figures."""

from __future__ import annotations

from pathlib import Path
import time

from diff_tol_optics.plotting import (
    plot_layouts_and_spots,
    plot_mc_yield_distributions,
    plot_mtf_and_convergence,
    plot_pareto_frontier,
    plot_tornado_sensitivity,
)
from run_cooke_study import run_cooke_study
from run_double_gauss import run_double_gauss_study


def main() -> None:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    results_dir = root / "results"
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    cooke_presc, cooke_reports, cooke_hist, pareto_rows, cooke_tornado, _ = run_cooke_study(
        root / "configs" / "cooke_triplet.yaml", results_dir
    )
    dg_presc, dg_reports, _, _, _ = run_double_gauss_study(
        root / "configs" / "double_gauss.yaml", results_dir
    )

    print("[Plots] Generating publication-grade figures...", flush=True)
    plot_layouts_and_spots(
        cooke_presc["nominal"],
        cooke_presc["stochastic_cvar"],
        dg_presc["nominal"],
        dg_presc["stochastic_cvar"],
        fig_dir / "fig1_lens_layouts_and_spots.png",
    )
    plot_mc_yield_distributions(
        cooke_reports,
        dg_reports,
        fig_dir / "fig2_mc_yield_distributions.png",
    )
    ablation_pts = {
        "stochastic_mc_no_dfc": {
            "nominal_rms_um": cooke_reports["stochastic_mc_no_dfc"].nominal_rms_um,
            "p95_rms_um": cooke_reports["stochastic_mc_no_dfc"].p95_rms_um,
        },
        "jacobian_sens": {
            "nominal_rms_um": cooke_reports["jacobian_sens"].nominal_rms_um,
            "p95_rms_um": cooke_reports["jacobian_sens"].p95_rms_um,
        },
        "patent": {
            "nominal_rms_um": cooke_reports["patent"].nominal_rms_um,
            "p95_rms_um": cooke_reports["patent"].p95_rms_um,
        },
    }
    plot_pareto_frontier(
        pareto_rows,
        ablation_pts,
        fig_dir / "fig3_pareto_frontier.png",
    )
    plot_tornado_sensitivity(
        cooke_tornado["nominal"],
        cooke_tornado["stochastic_cvar"],
        "Cooke Triplet",
        fig_dir / "fig4_tornado_sensitivity.png",
        top_k=12,
    )
    plot_mtf_and_convergence(
        cooke_hist,
        cooke_reports,
        dg_reports,
        fig_dir / "fig5_mtf_and_convergence.png",
    )
    print(f"[Done] Full study completed in {(time.perf_counter() - t0) / 60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
