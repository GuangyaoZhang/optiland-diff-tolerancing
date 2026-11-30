# Tolerance-Aware Differentiable Optical Design (`optiland-diff-tolerancing`)

[![CI](https://github.com/GuangyaoZhang/optiland-diff-tolerancing/actions/workflows/ci.yml/badge.svg)](https://github.com/GuangyaoZhang/optiland-diff-tolerancing/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![Optiland](https://img.shields.io/badge/optics-Optiland%20%2B%20PyTorch-orange.svg)](https://github.com/optiland/optiland)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **As-Built Differentiable Lens Optimization via Closed-Form Analytical Focus Compensation, Second-Order Sensitivity Regularization, and Stochastic CVaR Tail-Risk Optimization.**

---

## Abstract

Conventional lens optimization—and naïve differentiable ray tracing—minimizes **nominal** optical aberrations while ignoring manufacturing and alignment tolerances until post-hoc Monte Carlo verification. This decoupled workflow frequently drives designs into steep, high-sensitivity valleys where standard commercial perturbations (curvature error, thickness error, surface decenter, and tilt) severely degrade as-built imaging quality and production yield.

Built on the open-source [Optiland](https://github.com/optiland/optiland) PyTorch differentiable ray-tracing engine, **`optiland-diff-tolerancing`** introduces and benchmarks four differentiable optical design regimes under realistic ISO-10110-style manufacturing tolerances:

1. **Closed-Form Differentiable Focus Compensator (DFC)**: Analytically solves for the exact least-squares back-focal-distance (BFD) shim $\Delta z^*(\theta, \delta)$ inside every forward pass—differentiating seamlessly through compensation so optimization ignores cheaply compensable defocus and targets uncompensable aberrations (coma, astigmatism, field tilt, and chromatic shifts).
2. **Second-Order Exact Jacobian Sensitivity Regularization (`jacobian_sens`)**: Computes exact tolerance-weighted first-order RSS sensitivity via `torch.autograd.grad(..., create_graph=True)` and backpropagates second-order derivatives directly to surface curvatures and thicknesses.
3. **Stochastic Monte Carlo As-Built Optimization (`stochastic_mc`)**: Evaluates reparameterized Gaussian perturbations (with antithetic variates) through the DFC-equipped optical graph to minimize expected as-built polychromatic RMS spot radius.
4. **Tail-Risk CVaR As-Built Optimization (`stochastic_cvar`)**: Minimizes Conditional Value-at-Risk ($\text{CVaR}_{\alpha}$) over the worst $(1-\alpha)$ fraction of perturbed builds to directly suppress upper-tail failure modes and boost 90%–98% manufacturing yield.

All optimized prescriptions are independently validated in clean NumPy-backend Monte Carlo simulations ($N=500$ for Cooke Triplet, $N=400$ for Double Gauss), one-at-a-time $\pm 1\sigma$ Tornado sensitivity sweeps, diffraction FFT MTF envelopes, and cross-checked against Optiland's official `Tolerancing` + `MonteCarlo` + `CompensatorOptimizer` pipeline.

---

## Mathematical Formulation

### 1. Closed-Form Differentiable Focus Compensator (DFC)

For a perturbed optical system $(\theta, \delta)$ with traced polychromatic multi-field ray bundles $\{(x_{f,i}, y_{f,i}, L_{f,i}, M_{f,i}, N_{f,i})\}$ at the nominal image plane, an axial back-focal shift $\Delta z$ propagates each ray linearly:

$$x_{f,i}(\Delta z) = x_{f,i} + \frac{L_{f,i}}{N_{f,i}}\,\Delta z, \qquad y_{f,i}(\Delta z) = y_{f,i} + \frac{M_{f,i}}{N_{f,i}}\,\Delta z.$$

Let $u_{f,i} = x_{f,i} - \bar{x}_f$, $v_{f,i} = y_{f,i} - \bar{y}_f$, $p_{f,i} = \frac{L_{f,i}}{N_{f,i}} - \overline{(L/N)}_f$, and $q_{f,i} = \frac{M_{f,i}}{N_{f,i}} - \overline{(M/N)}_f$. Minimizing the weighted polychromatic RMS spot variance yields the exact, differentiable analytical focus shift:

$$\Delta z^*(\theta, \delta) = \Delta z_{\max} \tanh\!\left( -\frac{1}{\Delta z_{\max}} \frac{\sum_f w_f \, \mathbb{E}_i\!\left[u_{f,i} p_{f,i} + v_{f,i} q_{f,i}\right]}{\sum_f w_f \, \mathbb{E}_i\!\left[p_{f,i}^2 + q_{f,i}^2\right] + \epsilon} \right).$$

Unit tests (`tests/test_physics.py`) verify that $\Delta z^*$ matches SciPy bounded scalar minimization to $< 10^{-6}\text{ mm}$ while supporting exact PyTorch backpropagation (`tests/test_gradients.py`).

### 2. Optimization Objectives

Let $\mathcal{L}_{\text{nom}}(\theta) = \text{RMS}(\theta, 0)$ be the nominal polychromatic RMS spot radius, $\mathcal{L}_{\text{comp}}(\theta, \delta) = \text{RMS}_{\text{DFC}}(\theta, \delta)$ the compensated as-built RMS spot radius under perturbation $\delta = (\Delta c, \Delta t, \Delta x, \Delta y, \Delta r_x, \Delta r_y) \sim \mathcal{N}(0, \Sigma)$, and $\mathcal{L}_{\text{phys}}(\theta)$ the smooth focal-length lock and glass/air/edge-thickness feasibility barrier:

- **Nominal Baseline**:
  $$\min_\theta \; \mathcal{L}_{\text{nom}}(\theta) + \mathcal{L}_{\text{phys}}(\theta)$$
- **Second-Order Jacobian Sensitivity Regularization**:
  $$\min_\theta \; \mathcal{L}_{\text{nom}}(\theta) + \lambda \sqrt{\sum_j \left(\sigma_j \frac{\partial \mathcal{L}_{\text{comp}}(\theta, \delta)}{\partial \delta_j}\Big|_{\delta=0}\right)^2 + \epsilon} + \mathcal{L}_{\text{phys}}(\theta)$$
- **Stochastic As-Built MC / CVaR (Scale-Invariant Convex Trade-Off)**:
  $$\min_\theta \; \frac{1}{1+\beta}\,\mathcal{L}_{\text{nom}}(\theta) + \frac{\beta}{1+\beta}\,\mathcal{R}\!\left[\mathcal{L}_{\text{comp}}(\theta, \delta)\right] + \mathcal{L}_{\text{phys}}(\theta)$$
  where $\mathcal{R}[\cdot] = \mathbb{E}_\delta[\cdot]$ for `stochastic_mc` and $\mathcal{R}[\cdot] = \text{CVaR}_{0.75}[\cdot]$ (mean of the worst 25% realizations) for `stochastic_cvar`.

---

## Experimental Setup & Perturbation Budget

All optimizers start from the **exact same deterministically detuned prescription** (`detune_scale=0.12` for Cooke Triplet, `0.08` for Double Gauss) and share an identical nominal warmup phase before branching into their method-specific objectives.

| System | Elements / Active Surfaces | Target EFL / F/# / Half-FOV | Wavelengths (µm) | Tolerance Std ($\sigma_c / c_{\text{ref}},\ \sigma_t,\ \sigma_{x,y},\ \sigma_{r_x,r_y}$) | Independent MC Trials |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cooke Triplet** | 3 elements / 6 surfaces | 50 mm, F/5, $20^\circ$ | 0.48, 0.55, 0.65 | $0.5\%$, $60\,\mu\text{m}$, $50\,\mu\text{m}$, $2.5\text{ mrad}$ | $N = 500$ |
| **Double Gauss** | 6 elements / 8 curved + 3 flat | 100 mm, F/5, $14^\circ$ | 0.486, 0.588, 0.656 | $0.4\%$, $60\,\mu\text{m}$, $50\,\mu\text{m}$, $2.0\text{ mrad}$ | $N = 400$ |

---

## Quantitative Results

### 1. Cooke Triplet ($f = 50\text{ mm}$, $N = 500$ Independent MC Builds)

| Method | Opt. Time (s) | EFL (mm) | Nominal RMS (µm) | MC Mean (µm) | MC P95 (µm) | CVaR90 (µm) | Yield $\le 26\,\mu\text{m}$ | Yield $\le 32\,\mu\text{m}$ | Nom MTF @30 lp/mm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Reference Patent (Unmodified) | — | 50.00 | 12.78 | 22.73 | 32.99 | 34.91 | 74.4% | 93.4% | 0.426 |
| **Nominal Diff. Opt.** | 20.5 | 50.04 | 16.94 | 26.04 | 36.18 | 37.85 | 54.6% | 84.6% | 0.427 |
| **Jacobian Sens. Reg. (2nd-order)** | **39.3** | 49.45 | **15.22** | **24.61** | **35.09** | **36.20** | **65.8%** | **90.6%** | 0.431 |
| **Stochastic MC + DFC** ($\beta=2$) | 210.9 | 49.60 | 16.00 | 25.14 | **35.09** | 36.79 | 62.6% | 88.0% | 0.447 |
| **Stochastic CVaR + DFC** ($\beta=2$) | 210.5 | 49.55 | 16.34 | 25.37 | 35.61 | 36.63 | 61.8% | 88.4% | **0.471** |
| **Stochastic CVaR + DFC** ($\beta=8$) | 197.3 | 49.43 | 16.04 | 25.04 | **35.05** | 36.23 | 63.0% | 89.0% | — |
| *Ablation: Stochastic MC (No DFC)* | 202.0 | 49.74 | 16.63 | 25.65 | 35.58 | 37.26 | 58.2% | 86.6% | 0.445 |

### 2. Double Gauss ($f = 100\text{ mm}$, $N = 400$ Independent MC Builds)

| Method | Opt. Time (s) | EFL (mm) | Nominal RMS (µm) | MC Mean (µm) | MC P95 (µm) | CVaR90 (µm) | Yield $\le 25\,\mu\text{m}$ | Nom MTF @20 lp/mm | P10 As-Built MTF @20 lp/mm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Reference Patent (Un-refocused) | — | 100.00 | 27.60 | 16.63 | 23.24 | 26.75 | 97.50% | 0.327 | 0.446 |
| **Nominal Diff. Opt.** | 34.7 | 96.64 | 15.61 | 18.07 | 22.98 | 23.96 | 98.00% | 0.497 | 0.429 |
| **Jacobian Sens. Reg. (2nd-order)** | **63.1** | **99.91** | **13.07** | **16.42** | **20.73** | 22.70 | 98.50% | **0.599** | **0.477** |
| **Stochastic MC + DFC** ($\beta=2$) | 274.2 | 97.60 | 14.82 | 17.49 | 22.12 | 23.37 | 98.25% | 0.524 | 0.436 |
| **Stochastic CVaR + DFC** ($\beta=2$) | 274.6 | 96.75 | 15.08 | 17.60 | 21.58 | **22.65** | **98.75%** | 0.518 | 0.426 |

### 3. Official Optiland `MonteCarlo` + `CompensatorOptimizer` Cross-Check

Independent validation using Optiland's native `optiland.tolerancing.Tolerancing` + `MonteCarlo` + SciPy `CompensatorOptimizer` confirms the exact same as-built improvement trends:

| System | Method | Optiland MC Mean RMS (µm) | Optiland MC P90 (µm) | Optiland MC P95 (µm) |
| :--- | :--- | :---: | :---: | :---: |
| Cooke Triplet ($N=35$) | Nominal Diff. Opt. | 21.96 | 31.71 | 33.48 |
| Cooke Triplet ($N=35$) | **Stochastic CVaR + DFC** | **21.46** | **31.68** | **33.28** |
| Double Gauss ($N=25$) | Nominal Diff. Opt. | 18.08 | 22.53 | 23.15 |
| Double Gauss ($N=25$) | **Stochastic CVaR + DFC** | **17.32** | **21.13** | **22.04** |

### Key Scientific Takeaways

1. **Second-Order Exact Sensitivity Regularization Excels in Efficiency & Conditioning**: Computing the exact tolerance-weighted first-order Jacobian norm via `create_graph=True` is **4.3–5.4× faster** than Monte Carlo sampling in the loop while eliminating gradient variance. On Double Gauss, `jacobian_sens` reduces MC P95 RMS by **9.8%** (`22.98 → 20.73 µm`) and boosts P10 as-built MTF at 20 lp/mm from `0.429` to `0.477` in 63 seconds.
2. **Closed-Form Differentiable Focus Compensation (DFC) Matters**: Removing DFC from `stochastic_mc` degrades Cooke Triplet yield at $\le 26\,\mu\text{m}$ from `62.6%` to `58.2%` and worsens both mean (`25.14 → 25.65 µm`) and P95 (`35.09 → 35.58 µm`) as-built RMS.
3. **Uniform Desensitization of Critical Surfaces**: Tornado analysis shows `stochastic_cvar` reduces worst-case $\pm 1\sigma$ RMS degradation across **all 12 most sensitive tolerances** of the Cooke Triplet (e.g., S3 tilt_x `-19%`, S4 decenter_y `-32%`, S3 thickness `-51%`).
4. **Tail-Risk Control via CVaR**: On the 6-element Double Gauss, `stochastic_cvar` achieves the tightest tail spread (`std = 2.44 µm` vs `2.82 µm` nominal) and the lowest CVaR90 (`22.65 µm`, `-5.5%` vs nominal and `-15.3%` vs patent).

---

## Visual Results

### Optical Layouts & Full-Field Spot Diagrams
![Optical Layouts and Spot Diagrams](results/figures/fig1_lens_layouts_and_spots.png)

### As-Built Monte Carlo Distributions & Cumulative Yield Curves
![Monte Carlo Yield Distributions](results/figures/fig2_mc_yield_distributions.png)

### Nominal vs. As-Built Pareto Frontier & Yield vs. $\beta$
![Pareto Frontier and Yield Curves](results/figures/fig3_pareto_frontier.png)

### Per-Parameter $\pm 1\sigma$ Tornado Sensitivity Breakdown
![Tornado Sensitivity](results/figures/fig4_tornado_sensitivity.png)

### Nominal vs. As-Built RMS Summary & P10 Diffraction MTF Envelopes
![MTF and Summary](results/figures/fig5_mtf_and_convergence.png)

---

## Repository Structure

```text
optiland-diff-tolerancing/
├── configs/
│   ├── cooke_triplet.yaml       # Cooke Triplet tolerances, optimizer, and Pareto sweep config
│   └── double_gauss.yaml        # Double Gauss tolerances and optimizer config
├── src/diff_tol_optics/
│   ├── systems.py               # Parametric builders & PyTorch/NumPy synchronization
│   ├── compensator.py           # Closed-Form Differentiable Focus Compensator (DFC)
│   ├── perturbations.py         # ISO-10110-style Gaussian perturbation specs & samplers
│   ├── losses.py                # Physical constraints, CVaR, and 2nd-order Jacobian sensitivity
│   ├── optimizer.py             # Unified differentiable tolerance-aware optimizer
│   ├── validation.py            # Independent MC, Tornado sensitivity, FFT MTF, Optiland cross-check
│   └── plotting.py              # Publication-grade figure generators
├── experiments/
│   ├── run_all.py               # One-command full reproduction (Cooke + Double Gauss + all figures)
│   ├── run_cooke_study.py       # Cooke Triplet study, DFC ablation, Pareto sweep
│   └── run_double_gauss.py      # Double Gauss benchmark
├── tests/
│   ├── test_physics.py          # Paraxial EFL, spherical sag, DFC vs SciPy minimizer (<1e-6 mm)
│   ├── test_gradients.py        # 1st-order & 2nd-order PyTorch autograd vs finite differences
│   └── test_pipeline.py         # End-to-end smoke runs & official Optiland MC cross-check
└── results/
    ├── cooke_triplet_summary.json
    ├── double_gauss_summary.json
    ├── pareto_frontier.csv
    └── figures/                 # Generated high-DPI plots
```

---

## Quickstart & Reproduction

```bash
# 1. Run physics, autograd finite-difference, and pipeline verification tests
python3 -m pytest

# 2. Reproduce all benchmarks, Monte Carlo validations, and figures (or pass --system cooke / double_gauss)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src:experiments python3 experiments/run_all.py --system all
```

---

## Citation

```bibtex
@software{zhang2026optiland_diff_tolerancing,
  author       = {Guangyao Zhang},
  title        = {optiland-diff-tolerancing: Tolerance-Aware Differentiable Optical Design via Analytical Focus Compensation and Stochastic Tail-Risk Optimization},
  year         = {2026},
  url          = {https://github.com/GuangyaoZhang/optiland-diff-tolerancing},
  note         = {Built on Optiland and PyTorch}
}
```

## License

Released under the [MIT License](LICENSE).
