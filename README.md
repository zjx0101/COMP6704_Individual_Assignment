# Unconstrained Optimization for Image Super-Resolution

COMP 6704 Individual Assignment — PolyU Fall 2026

## Overview

This project formulates single-image super-resolution (SR) as an unconstrained quadratic optimization problem and benchmarks four solvers:

| Solver | Type | Line search |
|--------|------|-------------|
| Gradient Descent (GD) | First-order | Armijo backtracking |
| Conjugate Gradient (CG) | First-order (Krylov) | Exact (quadratic problem) |
| L-BFGS | Quasi-Newton | Strong Wolfe |
| Adam | Adaptive gradient | Fixed step + bias correction |

## Problem Formulation

Given a low-resolution observation **y = A x* + noise**, we solve:

```
min_x  f(x) = (1/2) ||Ax - y||^2  +  (lambda/2) x^T L x
```

where **A** is a Gaussian blur + downsampling operator, and **L** is the image graph Laplacian (Tikhonov regularization). The problem is strictly convex and smooth, with a constant Hessian `H = A^T A + lambda L`.

## Repository Structure

```
Individual_Assignment/
├── code/
│   ├── sr_problem.py        # Problem definition: objective, gradient, Hessian-vec
│   ├── solvers.py           # GD, CG, L-BFGS, Adam implementations
│   ├── run_experiments.py   # Full benchmark on 3 images → results/
│   └── visualise_sr.py      # Side-by-side SR image comparison
├── results/                 # Auto-created by run_experiments.py
│   ├── convergence.png
│   ├── psnr_bar.png
│   ├── time_bar.png
│   ├── sr_comparison.png
│   └── results.npz
└── report/
    └── main.tex
```

## Requirements

```
numpy >= 1.24
scipy >= 1.10
scikit-image >= 0.21
matplotlib >= 3.7
```

Install with:
```bash
pip install numpy scipy scikit-image matplotlib
```

## Running

```bash
cd code

# Run all solvers, generate all figures and results.npz
python -I run_experiments.py

# Generate side-by-side SR image comparison
python -I visualise_sr.py
```

All output files are written to `../results/`.

## Reproducing the Report Figures

The three figures in the report map directly to output files:

| Figure in report | File |
|-----------------|------|
| Figure 1 — convergence curves | `results/convergence.png` |
| Figure 2 — PSNR / SSIM bars | `results/psnr_bar.png` |
| Figure 3 — SR visual comparison | `results/sr_comparison.png` |
| Table 2 — timing + iterations | printed to stdout and saved in `results.npz` |

## Notes

- All solvers start from the same warm-start `x_0 = A^T y`.
- Random seed is fixed (`np.random.default_rng(0)`) for reproducibility.
- Images used: `skimage.data.astronaut` (channel 0), `camera`, `coins`.
- Scale factor 2×, Gaussian blur σ = 1.0, λ = 5×10⁻⁴.
