"""One-command full reproduction of all experiments and publication figures."""

from __future__ import annotations

import argparse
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce tolerance-aware differentiable optical design benchmarks."
    )
    parser.add_argument(
        "--system",
        choices=["cooke", "double_gauss", "all"],
        default="all",
        help="Optical system benchmark(s) to run (default: all).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory for JSON/CSV summaries and figures (default: results/).",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Skip figure generation after saving numerical JSON/CSV outputs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    results_dir = args.output_dir if args.output_dir is not None else (root / "results")
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    run_cooke = args.system in ("cooke", "all")
    run_dg = args.system in ("double_gauss", "all")

    cooke_out = run_cooke_study(root / "configs" / "cooke_triplet.yaml", results_dir) if run_cooke else None
    dg_out = run_double_gauss_study(root / "configs" / "double_gauss.yaml", results_dir) if run_dg else None

    if not args.skip_plots and cooke_out is not None and dg_out is not None:
        cooke_presc, cooke_reports, cooke_hist, pareto_rows, cooke_tornado, _ = cooke_out
        dg_presc, dg_reports, _, _, _ = dg_out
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
    print(f"[Done] Study ({args.system}) completed in {(time.perf_counter() - t0) / 60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
