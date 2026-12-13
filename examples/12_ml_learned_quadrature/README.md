# Example 12 — Differentiable & Machine-Learned Quadrature

Demonstrates `femx`'s pure-JAX differentiable and machine-learned quadrature framework (`LearnedQuadrature`, `MockLearnedQuadrature`, `ParameterizedQuadrature`, `AdaptiveMLPQuadrature`, `CustomLearnedQuadrature`, and `validate_learned_quadrature`) on a 2D heterogeneous composite heat-diffusion plate with a localized high-conductivity inclusion and Gaussian heat source (`6 x 6` `Q1` quads).

## Highlights

1. **Mock-Up Verification (`MockLearnedQuadrature`):** Wraps a known analytical 2×2 Gauss–Legendre `QuadratureRule` as if ML-learned, verifies machine-precision agreement with standard `make_quadrature` (`max |u_mock - u_gauss| = 8.882e-16`), validates positivity, strict interiority, exact reference volume, and exact centroid moment, and verifies reverse-mode AD through `Problem.differentiable_solve(wrt="quadrature")` (including spatially varying `body_force`) against central finite differences (`max rel. err = 4.448e-08`).
2. **End-to-End Shared Rule Training (`ParameterizedQuadrature`):** Optimizes a 4-point centroid-exact shared rule from a random interior initialization via `jax.grad` against a 16-point high-order Gauss reference (`degree=7`), achieving a **303.1×** MSE reduction (`6.682e-06 -> 2.204e-08`) in `6.13 s` on GPU while preserving exact volume (`0.00e+00`) and centroid (`5.55e-17`).
3. **Per-Element Neural Quadrature (`AdaptiveMLPQuadrature`):** Conditions a smooth `tanh` MLP on local element features `(x_c - 0.5, y_c - 0.5, r_inc)` with exact convex centroid projection (`enforce_centroid_exactness=True`), passing the Q1 constant-strain linear elasticity patch test to **`3.316e-18`** and outperforming standard 2×2 Gauss (`2.632e-09 -> 1.044e-09`, **2.52× lower MSE** at the same 4 points/cell budget).

## Verified Summary Table

| Experiment | Quadrature Budget | Metric | Verified Result |
| :--- | :---: | :--- | :--- |
| **Part 1** — `MockLearnedQuadrature` (wrapped 2×2 Gauss) | 4 pts (shared) | $\max |u_{\text{mock}} - u_{\text{gauss}}|$ | `8.882e-16` |
| **Part 1** — Reverse-mode AD (`wrt="quadrature"`) vs FD | 4 pts (shared) | Max rel. grad error | `4.448e-08` |
| **Part 2** — Standard 2×2 Gauss baseline vs 16-pt ref | 4 pts (shared) | Nodal MSE | `2.632e-09` |
| **Part 2** — `ParameterizedQuadrature` (90 Adam steps) | 4 pts (shared) | Nodal MSE (init $\to$ trained) | `6.682e-06 -> 2.204e-08` (`303.1x`) |
| **Part 3** — `AdaptiveMLPQuadrature` Q1 patch test | 4 pts/cell | Elasticity $L^2$ error | `3.316e-18` |
| **Part 3** — `AdaptiveMLPQuadrature` (80 Adam steps) | 4 pts/cell | Nodal MSE (init $\to$ trained) | `1.405e-08 -> 1.044e-09` (`2.52x` better than 2×2 Gauss) |

## Figures

| Training Convergence & Shared Reference Rule | Per-Element Adaptive MLP Points & Reference Field |
| :---: | :---: |
| ![Shared & Training Convergence](figures/shared_and_training_convergence.png) | ![Adaptive MLP Quadrature](figures/adaptive_mlp_quadrature.png) |

## Running

```bash
python examples/12_ml_learned_quadrature/run.py
```
