"""Minimal runnable quickstart: tolerance-aware Cooke Triplet optimization + ISO-10110 budget."""

from __future__ import annotations

from pathlib import Path
import tempfile

from diff_tol_optics import (
    OptimizationConfig,
    ToleranceSpec,
    build_system_spec,
    export_tolerance_budget_csv,
    format_iso10110_prescription_table,
    rank_sensitivity_contributors,
    run_optimization,
)
from diff_tol_optics.validation import compute_tornado_sensitivity, evaluate_monte_carlo


def main() -> None:
    _, detuned = build_system_spec("cooke_triplet", detune_scale=0.10, seed=42)
    tol = ToleranceSpec(
        curvature_rel_std=0.005,
        thickness_std_mm=0.06,
        decenter_std_mm=0.05,
        tilt_std_rad=0.0025,
    )

    print("Running 2nd-order Jacobian sensitivity-regularized optimization (fast demo)...")
    cfg = OptimizationConfig(
        method="jacobian_sens",
        steps=35,
        warmup_steps=15,
        lr=0.012,
        beta=1.5,
        use_dfc=True,
        seed=42,
        log_every=15,
    )
    res = run_optimization(detuned, tol, cfg)

    mc = evaluate_monte_carlo(
        res.prescription,
        tol,
        n_trials=60,
        yield_thresholds_um=(26.0, 32.0),
        n_mtf_mc_trials=0,
        seed=123,
    )
    print(
        f"\nOptimized EFL = {mc.nominal_efl_mm:.2f} mm | Nominal RMS = {mc.nominal_rms_um:.2f} um | "
        f"MC Mean = {mc.mean_rms_um:.2f} um | P95 = {mc.p95_rms_um:.2f} um | "
        f"Yield(<=32 um) = {mc.yield_rates['yield_le_32um']:.1f}%"
    )

    _, md_table = format_iso10110_prescription_table(res.prescription, tol, sigma_multiplier=3.0)
    print("\nISO-10110 (+/- 3 sigma) Tolerance Budget:")
    print(md_table)

    tornado = compute_tornado_sensitivity(res.prescription, tol, num_rays_ring=4)
    ranked = rank_sensitivity_contributors(tornado, top_k=5)
    print("\nTop-5 RSS Sensitivity Contributors:")
    for item in ranked["top_k"]:
        print(
            f"  #{item['rank']} {item['label']:16s} | +{item['max_degradation_um']:.2f} um "
            f"| RSS share = {item['rss_variance_share_pct']:.1f}%"
        )

    with tempfile.TemporaryDirectory() as tmp:
        csv_path = export_tolerance_budget_csv(res.prescription, tol, Path(tmp) / "cooke_budget.csv")
        print(f"\nVerified CSV export ({len(csv_path.read_text().splitlines()) - 1} surface rows).")


if __name__ == "__main__":
    main()
