# Technical Handoff: Beam Solver, Line Search, & Preconditioning Roadmap

**Date:** December 2026  
**Target Hardware:** NVIDIA GPU / Multi-Core Workstation (JAX, CUDA 12+, PyPardiso, AMGX)  
**Active Branch:** `nathan/beams`  
**Key Modules:** `src/fe_jax/fea.py`, `src/fe_jax/sparse_linear_solve.py`, `src/fe_jax/fiber_mechanics/`  
**Related ADRs:** [ADR 0004: 3D Euler-Bernoulli Beams](file:///home/user/femx/docs/adr/0004-3d-euler-bernoulli-beam-formulation-and-contact-coupling.md), [ADR 0005: Line Search Failure Recovery](file:///home/user/femx/docs/adr/0005-backtracking-line-search-failure-modes-and-hierarchical-recovery.md)

---

## 1. Executive Summary & Current Status

In December 2026, the `femx` non-linear structural solver underwent major algorithmic upgrades to support geometrically exact 3D Euler–Bernoulli beam elements with non-linear contact. While the beam formulation provided essential transverse flexural rigidity ($EI > 0$) absent in pure truss formulations, large-scale benchmarks (`19Tow_beam.py`, `AngleInterlock_beam.py`) exposed two interrelated challenges:
1. **Beam Jacobian Asymmetry & Merit Function Inconsistency:** Restored to machine precision ($10^{-16}$).
2. **Line Search Inefficiency & Brittleness:** Replaced ad-hoc halving with a non-monotone Armijo condition (Stage 1) and PETSc-style safeguarded quadratic/cubic polynomial interpolation (Stage 2).
3. **Linear Solver Bottlenecks:** Line search improvements eliminated redundant residual evaluations, but overall wall-clock time remains dominated by the linear solve (Pardiso factorization overhead and iterative solver conditioning).

All Stage 1 and Stage 2 line search algorithms and the 7 unit tests in `tests/unit/test_line_search.py` are fully implemented, JIT-compatible, and committed in `ac2c529`.

---

## 2. Landed Mathematical & Algorithmic Improvements

### 2.1 Beam Jacobian Symmetrization
- **Problem:** Earlier iterations of `_beam_residual_impl` exhibited an ~11.7% asymmetry in the global tangent stiffness matrix under general 3D finite rotations and displacements. This asymmetry prevented the use of symmetric positive-definite (SPD) linear solvers (like Preconditioned Conjugate Gradient) and distorted descent directions $\Delta \mathbf{u} = -\mathbf{J}^{-1}\mathbf{R}$.
- **Resolution:** Symmetrization was traced to the finite chord elongation strain measure. Switching to `GREEN_LAGRANGE` (as well as `ENGINEERING` or `LOGARITHMIC`) chord measures resolved the asymmetry down to machine precision ($\sim 10^{-16}$ relative). Autodiff verification scripts confirmed exact symmetry under arbitrary 3D motions.

### 2.2 Merit Function Formulation
To ensure mathematical consistency across the line search and non-monotone Armijo acceptance, the solver standardizes on the quadratic merit function:
$$\phi(\alpha) = \frac{1}{2} \|\mathbf{R}(\mathbf{u}_f + \alpha \Delta \mathbf{u})\|_2^2$$
- At $\alpha = 0$: $\phi(0) = \frac{1}{2}\|\mathbf{R}_0\|_2^2$.
- For standard Newton directions ($\mathbf{J} \Delta \mathbf{u} = -\mathbf{R}_0$), the directional derivative satisfies:
  $$\phi'(0) = \nabla \phi(\mathbf{u}_f) \cdot \Delta \mathbf{u} = \mathbf{R}_0^T \mathbf{J} \Delta \mathbf{u} = -\mathbf{R}_0^T \mathbf{R}_0 = -2\phi(0) = -\|\mathbf{R}_0\|_2^2$$
- In `src/fe_jax/fea.py`, $\phi'(0)$ is computed via `jax.grad(phi)(0.0)`. This guarantees exact directional derivatives even if non-Newton updates, line search scaling, or modified Jacobians are introduced in the future.

### 2.3 Stage 1: Non-Monotone Armijo Backtracking
Instead of enforcing strict monotonic residual reduction ($\|\mathbf{R}_{\text{trial}}\| \le \|\mathbf{R}_0\|$), which frequently stalls in contact problems due to high-frequency active-set chattering, the solver adopts the Grippo–Lampariello–Lucidi non-monotone Armijo condition:
$$\phi(\alpha) \le \gamma \tilde{\phi}_M + c_1 \alpha \phi'(0)$$
where:
- $\tilde{\phi}_M = \max_{i=0,\dots,M-1} \phi_{k-i}$ is the maximum merit function value over a rolling history window of size $M$ (`line_search_memory_window`, default 3).
- $\gamma$ (`line_search_residual_growth_scale`, default 1.0) sets the allowable growth envelope.
- $c_1$ (`line_search_c1`, default $10^{-4}$) enforces the standard sufficient decrease slope.
- **Outcome:** Transient residual spikes caused by contact spring initialization or sudden penetration can be accepted within the rolling window without stalling Newton convergence.

### 2.4 Stage 2: PETSc-Style Safeguarded Polynomial Interpolation
Rather than blindly cutting $\alpha \leftarrow 0.5 \alpha$, the solver models the 1D merit function $\phi(\alpha)$ using polynomial fits:

#### Step 1: Quadratic Interpolation ($n = 0$)
On the first backtrack, we have $\phi(0)$, $\phi'(0)$, and the rejected full step $\phi(\alpha_{\text{curr}})$ (where $\alpha_{\text{curr}} = 1.0$). Fitting a quadratic yields the minimizer:
$$\alpha_{\text{quad}} = -\frac{\phi'(0) \alpha_{\text{curr}}^2}{2 \left[\phi(\alpha_{\text{curr}}) - \phi(0) - \alpha_{\text{curr}}\phi'(0)\right]}$$

#### Step 2: Cubic Interpolation ($n \ge 1$)
On subsequent backtracks, we have $\phi(0)$, $\phi'(0)$, and two previous evaluations: $\phi(\alpha_{\text{prev}})$ and $\phi(\alpha_{\text{curr}})$. Defining:
$$\Delta\phi_{\text{prev}} = \phi(\alpha_{\text{prev}}) - \phi(0) - \alpha_{\text{prev}}\phi'(0), \quad \Delta\phi_{\text{curr}} = \phi(\alpha_{\text{curr}}) - \phi(0) - \alpha_{\text{curr}}\phi'(0)$$
The cubic polynomial coefficients are:
$$a = \frac{\alpha_{\text{curr}}^2 \Delta\phi_{\text{prev}} - \alpha_{\text{prev}}^2 \Delta\phi_{\text{curr}}}{\alpha_{\text{prev}}^2 \alpha_{\text{curr}}^2 (\alpha_{\text{prev}} - \alpha_{\text{curr}})}, \quad b = \frac{\alpha_{\text{prev}}^3 \Delta\phi_{\text{curr}} - \alpha_{\text{curr}}^3 \Delta\phi_{\text{prev}}}{\alpha_{\text{prev}}^2 \alpha_{\text{curr}}^2 (\alpha_{\text{prev}} - \alpha_{\text{curr}})}$$
The local minimizer is the root:
$$\alpha_{\text{cubic}} = \frac{-b + \sqrt{b^2 - 3 a \phi'(0)}}{3 a}$$
If $b^2 - 3 a \phi'(0) < 0$ or $|a| < 10^{-12}$, the algorithm falls back to simple bisection $0.5 \alpha_{\text{curr}}$.

#### Step 3: Safeguarding
To prevent wildly small or large steps, the candidate step is clamped:
$$\alpha_{n+1} = \text{clip}(\alpha, 0.1 \alpha_{\text{curr}}, 0.5 \alpha_{\text{curr}})$$

---

## 3. Critical JAX Tracing & JIT Compatibility Gotchas

Implementing polynomial line searches inside JAX requires strict adherence to XLA tracing rules:

1. **Floating-Point Differentiation Arguments:**
   `jax.grad(phi)(0)` fails with `TypeError: grad requires real- or complex-valued inputs, but got int32`. Always use `0.0` (`jax.grad(phi)(0.0)`).
2. **Eager Evaluation of Function Arguments in `jnp.where`:**
   In Python, positional arguments are evaluated *before* the function executes. In:
   ```python
   alpha_next = jnp.where(n == 0, alpha_quad(alpha_curr), alpha_cubic(alpha_prev, alpha_curr))
   ```
   `alpha_cubic(alpha_prev, alpha_curr)` is evaluated on **every** iteration, including iteration $n=0$ where `alpha_prev == alpha_curr == 1.0`.
   - Without safeguarding, `denom = alpha_prev**2 * alpha_curr**2 * (alpha_prev - alpha_curr)` produces `0.0`.
   - Dividing by zero yields `NaN` or `Inf`. Even though `jnp.where` selects `alpha_quad`, intermediate `NaN` values pollute gradients or trigger runtime exceptions.
   - **Fix:** Both `alpha_quad` and `alpha_cubic` must guard denominators with `denom_safe = jnp.where(denom == 0.0, 1.0, denom)` and `a_safe = jnp.where(jnp.abs(a) < 1e-12, 1.0, a)`.
3. **No Unshielded Python Exceptions:**
   `raise RuntimeError(...)` inside `jax.lax.while_loop` or `jax.lax.cond` executes during graph compilation at trace time. Error handling must use NaN propagation (`jnp.full_like(...)`) or status flags (`ls_failed = True`).
4. **State Minimization:**
   Do not pass large displacement vectors $\mathbf{u}$ or residuals $\mathbf{R}$ through `body_fun` during line search. Tracking `(alpha_prev, alpha_curr, n, accepted)` is sufficient; reconstruct $\mathbf{u}_{\text{final}} = \mathbf{u}_f + \alpha_{\text{final}} \Delta \mathbf{u}$ once upon exiting the loop.

---

## 4. Empirical Benchmark Observations (`19Tow_beam.py`)

When testing the polynomial line search on `experiments/benchmarks/beam/19Tow_beam.py`, we observed:
- **Line search backtracks were significantly reduced:** Steps that previously required 3–5 halving steps converged in 1–2 polynomial steps.
- **However, overall wall-clock runtime did not drop proportionally.**
- **Why?** Profiling revealed two separate bottlenecks that dwarf line search evaluation time:
  1. **Linear Solver Time:** Each Newton iteration spends 85–95% of its time forming and solving $\mathbf{J} \Delta \mathbf{u} = -\mathbf{R}$. Pardiso (direct CPU LU) is bottlenecked by factorization memory traffic and CPU-GPU synchronization, while iterative solvers (CG/GMRES) take excessive iterations due to poor conditioning.
  2. **Active-Set Churn:** In dense fiber-to-fiber contact, small Newton increments shift contact pairs in and out of the active set. When the active set is frozen during the step, the solver fights artificial constraints, triggering repeated line search failures.

This motivates the immediate roadmap: **Stage 3 (Preconditioning)** and **Stage 4 (Hierarchical Recovery & Contact Refresh)**.

---

## 5. Stage 3 Roadmap: Preconditioning (The Primary Performance Frontier)

### 5.1 Why the Beam + Contact System is Severely Ill-Conditioned
The linearized global tangent stiffness $\mathbf{J}$ combines three disparate physical scales:
1. **Axial vs. Flexural Disparity:** Axial stiffness scales as $k_{\text{axial}} \sim \frac{EA}{L}$, while bending stiffness scales as $k_{\text{bending}} \sim \frac{12 EI}{L^3}$. For slender fibers ($r \ll L$), the ratio $\frac{k_{\text{axial}}}{k_{\text{bending}}} \sim \left(\frac{L}{r}\right)^2$ exceeds $10^4 - 10^7$.
2. **Translational vs. Rotational Units:** 3D Euler–Bernoulli nodes possess 6 DoFs: 3 translational $(u_x, u_y, u_z)$ in displacement units $[L]$ and 3 rotational $(\theta_x, \theta_y, \theta_z)$ in radians $[-]$. This unit mismatch induces huge disparity in matrix row norms.
3. **Contact Spring Penalties:** Penalty contact inserts massive stiffness terms ($k_{\text{contact}} \sim 10^3 - 10^6 \times k_{\text{beam}}$) across pairs of nodes, creating localized stiff sub-networks and poor spectral clustering.

### 5.2 Limitations of Current Solvers
- **PyPardiso (CPU Direct):** Robust against ill-conditioning, but scales as $O(N^{1.5} - N^2)$ in 3D and requires bidirectional GPU-host memory transfers on every Newton step.
- **Current Jacobi (`PreconditionerType.JACOBI`):** Point-Jacobi (`x / safe_diag`) balances the diagonal magnitude between translations and rotations, but ignores all cross-coupling:
  - Bending moments couple translation and rotation off-diagonally ($EI/L^2$).
  - Off-diagonal contact stiffness is completely ignored.
  - Result: CG/GMRES requires 500+ iterations or stalls completely.

### 5.3 Proposed Preconditioning Approaches for Stage 3

When resuming work in the new environment, investigate the following three preconditioning architectures in `src/fe_jax/sparse_linear_solve.py`:

```
+-----------------------------------------------------------------------------------------+
|                               STAGE 3 PRECONDITIONER SPECTRUM                           |
+-----------------------------------------------------------------------------------------+
| 1. Block Jacobi (6x6 Nodal Blocks)                                                      |
|    - Invert dense 6x6 blocks per node (couples ux, uy, uz with thetax, thetay, thetaz).|
|    - Trivial to parallelize on GPU via batched matrix inverse (jax.vmap).               |
|    - Completely eliminates displacement-rotation unit scaling issues.                   |
+-----------------------------------------------------------------------------------------+
                                           |
                                           v
+-----------------------------------------------------------------------------------------+
| 2. AMGX / Algebraic Multigrid (GPU-Native)                                              |
|    - NVIDIA AMGX provides classical / aggregation AMG on GPU.                          |
|    - Excellent for elliptic operators; requires configuring block size (dim=6 or 3).   |
|    - Keeps entire solve on GPU, eliminating host transfers.                             |
+-----------------------------------------------------------------------------------------+
                                           |
                                           v
+-----------------------------------------------------------------------------------------+
| 3. Physics-Based Field Splitting / Schur Complement                                     |
|    - Reorder system into:                                                               |
|        [ K_uu   K_ur ] [ du ] = [ -R_u ]                                                |
|        [ K_ru   K_rr ] [ dr ] = [ -R_r ]                                                |
|    - Approximate K_rr (rotational block) with block diagonal.                           |
|    - Solve displacement-contact Schur complement via AMG or iterative Krylov.          |
+-----------------------------------------------------------------------------------------+
```

#### Immediate Next Experiment for Stage 3:
Implement **6×6 Nodal Block Jacobi** in JAX:
- Beam nodes naturally cluster into 6 DoFs per node.
- Extract the $6 \times 6$ diagonal blocks $\mathbf{D}_i$ from $\mathbf{J}$.
- Invert each block in parallel: $\mathbf{D}_i^{-1} = \text{inv}(\mathbf{D}_i)$ using batched small-matrix inversion.
- Apply preconditioner $\mathbf{M}^{-1}\mathbf{r} = \text{block\_diag}(\mathbf{D}_1^{-1}, \dots, \mathbf{D}_N^{-1})\mathbf{r}$.
- Test convergence rate with BiCGSTAB / GMRES on `19Tow_beam.py`.

---

## 6. Stage 4 Roadmap: Hierarchical Solver Recovery (Implementing ADR 0005)

When line search exhausts `max_backtracks`, the solver must not force an unverified full step ($\alpha = 1.0$), nor stall silently at $\alpha \approx 10^{-6}$.

Implement the **4-Phase Plan** outlined in [ADR 0005](file:///home/user/femx/docs/adr/0005-backtracking-line-search-failure-modes-and-hierarchical-recovery.md):

### Phase 1: Terminal Safeguard (Immediate)
In `line_search`'s `fallback_branch`:
- When backtracks are exhausted, return `jnp.full_like(u_trial, jnp.nan)` instead of accepting `alpha = 1.0`.
- Signals failure cleanly to the outer loop without polluting the state or burning GPU cycles on exploded meshes.

### Phase 2: Inner Loop Best-State Tracking (`fea.py`)
In `solve_nonlinear_step`:
- Carry `(u_best, R_best, norm_R_best, ls_failed)` in `while_loop`.
- After each line search, update `u_best = jnp.where(norm_R < norm_R_best, u_trial, u_best)`.
- If line search fails, set `ls_failed = True` and terminate the while loop immediately.
- Evaluate convergence against loose tolerances (`loose_nonlinear_relative_tol = 1e-4`): if $\|R_{\text{best}}\|$ meets loose criteria, log a warning and advance rather than failing the run.

### Phase 3: On-Demand Contact Refresh (`RELAX` in `fiber_mechanics_fea.py`)
- If Newton fails, revert to `u_best`.
- Keep the external load constant.
- Re-run `preprocess_bvp_update(vertices_vd + u_best)` to refresh the active contact pair topology.
- Re-attempt the Newton solve with fresh contact topology.

### Phase 4: Adaptive Parameter Bisection
- If contact refresh fails, cut the load/pseudo-time step in half ($\Delta t \leftarrow \Delta t / 2$).
- Revert coordinates to `last_converged_vertices` and retry.
- Only terminate if $\Delta t < \Delta t_{\min}$.

---

## 7. Migration & Spin-Up Guide for the New Environment

### 7.1 Verify Environment & GPU Visibility
```bash
# Verify Python venv and JAX installation
python3 -c "import jax; print('JAX devices:', jax.devices())"

# If GPU is present, verify CUDA visible devices
CUDA_VISIBLE_DEVICES="0" python3 -c "import jax; print(jax.devices())"
```

### 7.2 Run Line Search Unit Tests
```bash
# Run all 7 line search unit tests (quadratic, cubic, Armijo, non-monotone spike, JIT)
CUDA_VISIBLE_DEVICES="" pytest tests/unit/test_line_search.py -v
```

### 7.3 Run Integration Solves
```bash
# Simple elasticity solve integration test
CUDA_VISIBLE_DEVICES="" pytest tests/integration/elasticity/test_simple_fea_solve.py -v
```

### 7.4 Run Beam Benchmark
```bash
# Run the 19Tow beam benchmark with line search and profiler
python3 experiments/benchmarks/beam/19Tow_beam.py
```

### 7.5 Pre-Shutdown Git Commit Checklist
Ensure the following files are committed and pushed before terminating this Google Cloud instance:
```bash
git add docs/adr/0004-3d-euler-bernoulli-beam-formulation-and-contact-coupling.md
git add docs/adr/0005-backtracking-line-search-failure-modes-and-hierarchical-recovery.md
git add docs/ml_initial_guess_warm_start.md
git add docs/beam_line_search_and_solver_handoff.md
git commit -m "docs: add beam line search and solver handoff and finalize ADRs 0004 and 0005"
git push origin nathan/beams
```
