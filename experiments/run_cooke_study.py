"""Run Cooke Triplet tolerance-aware differentiable optimization study, DFC ablation, and Pareto sweep."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml

from diff_tol_optics.optimizer import OptimizationConfig, OptimizationResult, run_optimization
from diff_tol_optics.perturbations import ToleranceSpec
from diff_tol_optics.systems import LensPrescription, build_system_spec
from diff_tol_optics.validation import (
    MonteCarloReport,
    compute_tornado_sensitivity,
    cross_check_optiland_monte_carlo,
    evaluate_monte_carlo,
)


def _worker_optimize(
    tag: str,
    init_presc: LensPrescription,
    tol_spec: ToleranceSpec,
    opt_cfg: OptimizationConfig,
) -> tuple[str, OptimizationResult]:
    torch.set_num_threads(1)
    res = run_optimization(init_presc, tol_spec, opt_cfg)
    return tag, res


def _worker_validate(
    tag: str,
    presc: LensPrescription,
    tol_spec: ToleranceSpec,
    val_kwargs: dict[str, Any],
) -> tuple[str, MonteCarloReport]:
    torch.set_num_threads(1)
    rep = evaluate_monte_carlo(presc, tol_spec, **val_kwargs)
    return tag, rep


def run_cooke_study(
    config_path: Path,
    results_dir: Path,
    max_workers: int = 6,
) -> tuple[
    dict[str, LensPrescription],
    dict[str, MonteCarloReport],
    dict[str, list[dict[str, float]]],
    list[dict[str, Any]],
    dict[str, list[dict[str, Any]]],
    dict[str, Any],
]:
    cfg = yaml.safe_load(config_path.read_text())
    tol_cfg = cfg["tolerances"]
    opt_cfg = cfg["optimization"]
    val_cfg = cfg["validation"]

    tol_spec = ToleranceSpec(
        curvature_rel_std=tol_cfg["curvature_rel_std"],
        thickness_std_mm=tol_cfg["thickness_std_mm"],
        decenter_std_mm=tol_cfg["decenter_std_mm"],
        tilt_std_rad=tol_cfg["tilt_std_rad"],
    )

    init_presc, patent_presc = build_system_spec(
        "cooke_triplet", detune_scale=cfg["detune_scale"], seed=cfg["seed"]
    )

    common_kwargs = dict(
        warmup_steps=opt_cfg.get("warmup_steps", 0),
        steps=opt_cfg["steps"],
        lr=opt_cfg["lr"],
        num_rays_ring=opt_cfg["num_rays_ring"],
        mc_samples_per_step=opt_cfg["mc_samples_per_step"],
        cvar_alpha=opt_cfg["cvar_alpha"],
        max_bfd_shift_mm=cfg["max_bfd_shift_mm"],
        min_glass_thickness_mm=cfg["min_glass_thickness_mm"],
        min_air_thickness_mm=cfg["min_air_thickness_mm"],
        max_curvature_inv_mm=cfg["max_curvature_inv_mm"],
        efl_weight=opt_cfg["efl_weight"],
        constraint_weight=opt_cfg["constraint_weight"],
        seed=cfg["seed"],
    )

    # All main methods + DFC ablation + Pareto betas submitted together in parallel
    jobs: list[tuple[str, OptimizationConfig]] = [
        ("nominal", OptimizationConfig(method="nominal", beta=0.0, use_dfc=True, **common_kwargs)),
        (
            "jacobian_sens",
            OptimizationConfig(
                method="jacobian_sens", beta=opt_cfg["jacobian_lambda"], use_dfc=True, **common_kwargs
            ),
        ),
        (
            "stochastic_mc",
            OptimizationConfig(
                method="stochastic_mc", beta=opt_cfg["mc_beta"], use_dfc=True, **common_kwargs
            ),
        ),
        (
            "stochastic_cvar",
            OptimizationConfig(
                method="stochastic_cvar", beta=opt_cfg["cvar_beta"], use_dfc=True, **common_kwargs
            ),
        ),
        (
            "stochastic_mc_no_dfc",
            OptimizationConfig(
                method="stochastic_mc", beta=opt_cfg["mc_beta"], use_dfc=False, **common_kwargs
            ),
        ),
    ]

    for beta in cfg["pareto_betas"]:
        beta_f = float(beta)
        if abs(beta_f - 0.0) < 1e-12 or abs(beta_f - float(opt_cfg["cvar_beta"])) < 1e-12:
            continue
        jobs.append(
            (
                f"pareto_beta_{beta_f:g}",
                OptimizationConfig(
                    method="stochastic_cvar", beta=beta_f, use_dfc=True, **common_kwargs
                ),
            )
        )

    print(f"[Cooke] Launching {len(jobs)} optimization jobs across {max_workers} workers...", flush=True)
    opt_results: dict[str, OptimizationResult] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_worker_optimize, tag, init_presc, tol_spec, ocfg) for tag, ocfg in jobs]
        for fut in as_completed(futs):
            tag, res = fut.result()
            opt_results[tag] = res
            print(
                f"  [Cooke] {tag:22s} done in {res.elapsed_sec:5.1f}s | nom_rms={res.final_nominal_rms_um:6.2f} um | efl={res.final_efl_mm:5.2f} mm",
                flush=True,
            )

    main_tags = ["patent", "nominal", "jacobian_sens", "stochastic_mc", "stochastic_cvar", "stochastic_mc_no_dfc"]
    prescriptions: dict[str, LensPrescription] = {"patent": patent_presc}
    histories: dict[str, list[dict[str, float]]] = {}
    for tag, res in opt_results.items():
        prescriptions[tag] = res.prescription
        histories[tag] = res.history

    # Parallel independent Monte Carlo validation for all optimized designs + patent
    print(f"[Cooke] Running independent N={val_cfg['mc_trials']} Monte Carlo across {len(prescriptions)} designs...", flush=True)
    reports: dict[str, MonteCarloReport] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futs = []
        for tag, presc in prescriptions.items():
            v_kwargs = dict(
                n_trials=val_cfg["mc_trials"],
                num_rays_ring=val_cfg["num_rays_ring_eval"],
                max_bfd_shift_mm=cfg["max_bfd_shift_mm"],
                yield_thresholds_um=val_cfg["yield_thresholds_um"],
                mtf_freqs_lpmm=val_cfg["mtf_freqs_lpmm"],
                n_mtf_mc_trials=35 if tag in main_tags else 0,
                seed=2026,
            )
            futs.append(pool.submit(_worker_validate, tag, presc, tol_spec, v_kwargs))
        for fut in as_completed(futs):
            tag, rep = fut.result()
            reports[tag] = rep
            print(
                f"  [Cooke MC] {tag:22s} | nom={rep.nominal_rms_um:5.2f} | mean={rep.mean_rms_um:5.2f} | P95={rep.p95_rms_um:5.2f} | CVaR90={rep.cvar90_rms_um:5.2f} um",
                flush=True,
            )

    # Assemble Pareto frontier rows
    pareto_rows: list[dict[str, Any]] = []
    for beta in cfg["pareto_betas"]:
        beta_f = float(beta)
        if abs(beta_f - 0.0) < 1e-12:
            rep = reports["nominal"]
        elif abs(beta_f - float(opt_cfg["cvar_beta"])) < 1e-12:
            rep = reports["stochastic_cvar"]
        else:
            rep = reports[f"pareto_beta_{beta_f:g}"]
        row = {
            "beta": beta_f,
            "nominal_rms_um": rep.nominal_rms_um,
            "mean_rms_um": rep.mean_rms_um,
            "p90_rms_um": rep.p90_rms_um,
            "p95_rms_um": rep.p95_rms_um,
            "p98_rms_um": rep.p98_rms_um,
            "cvar90_rms_um": rep.cvar90_rms_um,
            "efl_mm": rep.nominal_efl_mm,
        }
        row.update(rep.yield_rates)
        pareto_rows.append(row)

    # Tornado sensitivity breakdown
    tornado = {
        "nominal": compute_tornado_sensitivity(
            prescriptions["nominal"],
            tol_spec,
            num_rays_ring=val_cfg["num_rays_ring_eval"],
            max_bfd_shift_mm=cfg["max_bfd_shift_mm"],
        ),
        "stochastic_cvar": compute_tornado_sensitivity(
            prescriptions["stochastic_cvar"],
            tol_spec,
            num_rays_ring=val_cfg["num_rays_ring_eval"],
            max_bfd_shift_mm=cfg["max_bfd_shift_mm"],
        ),
    }

    # Official Optiland Tolerancing + MonteCarlo cross-check
    optiland_crosscheck = {}
    for tag in ("nominal", "stochastic_cvar"):
        print(f"[Cooke] Optiland official MonteCarlo cross-check for {tag}...", flush=True)
        optiland_crosscheck[tag] = cross_check_optiland_monte_carlo(
            prescriptions[tag],
            tol_spec,
            n_trials=val_cfg["optiland_mc_crosscheck_trials"],
            seed=77,
        )
        print(f"  -> {optiland_crosscheck[tag]}", flush=True)

    summary = {
        "system": "cooke_triplet",
        "config": cfg,
        "methods": {
            tag: {
                "optimization_time_sec": (
                    0.0 if tag == "patent" else float(opt_results[tag].elapsed_sec)
                ),
                "prescription": prescriptions[tag].to_dict(),
                "monte_carlo": reports[tag].to_summary_dict(),
            }
            for tag in main_tags
        },
        "pareto_frontier": pareto_rows,
        "tornado_top12": {k: v[:12] for k, v in tornado.items()},
        "optiland_official_mc_crosscheck": optiland_crosscheck,
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "cooke_triplet_summary.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame(pareto_rows).to_csv(results_dir / "pareto_frontier.csv", index=False)

    return prescriptions, reports, histories, pareto_rows, tornado, summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    run_cooke_study(root / "configs" / "cooke_triplet.yaml", root / "results")
