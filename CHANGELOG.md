# Changelog

All notable changes to `optiland-diff-tolerancing` will be documented in this file.

## [0.2.0] - 2026-11-30

### Added
- `diff_tol_optics.reporting`: ISO-10110-style tolerance budget & Newton test-plate fringe exporter (`format_iso10110_prescription_table`) and RSS variance-share Pareto analyzer (`rank_sensitivity_contributors`).
- `experiments/run_all.py`: CLI flags (`--system {cooke,double_gauss,all}`, `--output-dir`, `--skip-plots`) for selective experiment reproduction.
- `tests/test_reporting.py`: Unit test coverage for ISO-10110 fringe conversions and RSS sensitivity share normalization.
- `.github/workflows/ci.yml`: Automated GitHub Actions CI running the full physics, autograd finite-difference, and pipeline test suite on Python 3.12.

## [0.1.0] - 2026-11-28

### Added
- Initial release with Closed-Form Differentiable Focus Compensator (DFC), second-order Jacobian sensitivity regularization, stochastic MC & CVaR as-built optimization, independent NumPy Monte Carlo validation, official Optiland `MonteCarlo` cross-check, and publication figures for Cooke Triplet and Double Gauss systems.
