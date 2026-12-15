# 0005: Line Search Failure Modes, Fallback Policies, and Hierarchical Solver Recovery

## Status
**Proposed** (Drafted prior to workstation migration; captures analysis, trade-offs, and staged implementation plan)

---

## Context

In `femx` (specifically within `src/fe_jax/fea.py`), the nonlinear boundary value problems emerging from structural deformation and contact are solved using Newton–Raphson with an Armijo-type backtracking line search (`line_search`).

When the line search fails (i.e. exhausts `max_backtracks` without satisfying the residual reduction criterion $\|R(u + \alpha \Delta u)\| \le \gamma R_{\max}$), how the solver handles this failure determines whether the simulation succeeds, stalls, or explodes:

1. **Previous Behavior (Smallest Step Fallback):**
   The solver historically accepted the smallest evaluated step: $\alpha = \alpha_{\min} \approx 2^{-\text{max\_backtracks}}$ (e.g. $\approx 10^{-6}$).
   - *Failure Mode:* The state barely moved ($u_{k+1} \approx u_k$). The subsequent Newton iteration formed nearly the identical Jacobian and residual, recomputed the same ill-conditioned search direction, backtracked again to $10^{-6}$, and entered a state of complete numerical stagnation. Because no error was raised, this stagnation ran silently until `nonlinear_max_iter`, and the unconverged state was accepted into subsequent load increments.

2. **Current Behavior (Full Step Fallback):**
   In `src/fe_jax/fea.py:772`, the line search currently falls back to `fallback_alpha = 1.0` and takes the full Newton step:
   $$\mathbf{u}_{\text{trial}} = \mathbf{u} + 1.0 \cdot \Delta \mathbf{u}$$
   - *Failure Mode:* A warning is printed to the screen via `jax.debug.print`, but the full step is accepted. Because the line search already proved that $\alpha = 1.0$ increased the residual, taking the full step forcibly injects a non-physical deformation. In dense contact or geometric nonlinearity, this corrupts subsequent tangent stiffness matrices, leading to severe mesh distortion, NaNs, and eventual catastrophic blow-up (`blow_up_threshold` exceeded).

3. **The JAX Tracing Constraint:**
   Simply uncommenting `raise RuntimeError(...)` inside `fallback_branch` does not work in JAX. Because `solve_nonlinear_step` is compiled with `@jax.jit`, JAX traces *both* branches of `jax.lax.cond` during abstract evaluation / JIT compilation. An unshielded Python `raise` executes during graph compilation on step 0, crashing before any computation occurs.

4. **Truss vs. Beam Mechanics:**
   In earlier truss-only models ($EI = 0$), transverse contact forces pushed against nodes with zero flexural resistance. The tangent stiffness matrix in transverse directions was singular or indefinite unless the fibers were in high tension. Consequently, traditional numerical remedies (like smaller load steps) failed because step reduction cannot invert a singular matrix. With the recent introduction of 3D Euler–Bernoulli beam elements (ADR 0004), bending stiffness ($EI > 0$) provides genuine physical transverse stiffness, fundamentally altering how solver failures can be resolved.

---

## Evaluation of Explored Strategies

Seven candidate failure-handling strategies were analyzed:

| # | Strategy | Verdict | Mechanics & Trade-offs |
|---|---|---|---|
| **1** | **Fallback to $\alpha = 0.25$ or $0.125$** | **Rejected as standalone** | $\alpha = 0.25$ was already evaluated during backtracking and proven to increase $\|R\|$. Taking it injects an unverified step that degrades equilibrium. While less explosive than $\alpha = 1.0$, it still corrupts the Jacobian on the next iteration. |
| **2** | **Terminate Newton immediately & proceed** | **Dangerous alone; viable if guarded by (4)** | Halting Newton upon line search failure stops bad steps from corrupting the state. However, if failure occurs on iteration 0 or 1 where $\|R\| \sim 10^1 - 10^3$, advancing to the next load increment introduces massive out-of-balance forces, guaranteeing divergence. |
| **3** | **Terminate Newton & trigger on-demand `RELAX` (refresh contact)** | **High Value / Strongly Recommended** | In `femx`, contact pair generation is frozen during the Newton loop. Line search failure in contact problems is overwhelmingly caused by a **stale active set** (fibers penetrating or snagging outside pre-detected pairs). Terminating Newton and running contact search at the current geometry fixes the physical root cause. |
| **4** | **Loose tolerance residual acceptance (4a: accept, 4b: reject)** | **Essential / Industry Standard** | Demanding $10^{-10}$ relative tolerance in contact problems with penalty or chattering is often physically unnecessary. If $\|R\| < 10^{-5}$ or $10^{-6}$, the system is in $99.999\%$ equilibrium. Accepting loose tolerance (4a) avoids discarding physically sound states; rejecting if outside loose tolerance (4b) prevents garbage from propagating. |
| **5** | **Terminal kill (fail-fast with clear diagnostics)** | **Essential as terminal safeguard** | Failing immediately with informative diagnostics (failed step, stage, $\|R\|$, and critical node IDs) is vastly superior to burning GPU hours producing NaNs or exploded meshes. |
| **6** | **Adaptive load stepping (substepping / step bisection)** | **High Value with Beams** | **Why it failed for trusses:** Trusses have $EI=0$; slack or transversely loaded trusses have zero/negative stiffness eigenvalues that step reduction cannot fix.<br>**Why it works for beams:** Beams have flexural rigidity ($EI>0$), guaranteeing positive-definite transverse stiffness. Beam convergence failures come from geometric rotations and contact penetration depth—both of which scale directly with step size $\Delta t$. |
| **7** | **Track best solution $\arg\min \|R_k\|$ across iterations** | **High Value Defensive Mechanism** | Tracking $(\mathbf{u}_{\text{best}}, \mathbf{R}_{\text{best}})$ in `jax.lax.while_loop` costs virtually nothing. If Newton diverges in later iterations, returning $\mathbf{u}_{\text{best}}$ guarantees the solver never outputs an exploded state. |

---

## Architectural Decisions & Proposed Design

Rather than relying on a single ad-hoc fallback, `femx` adopts a **3-Tier Multi-Scale Recovery Architecture**:

```
+-----------------------------------------------------------------------------------+
| LEVEL 1: Inner Newton Loop (src/fe_jax/fea.py)                                   |
| - Track best state: u_best = argmin_k ||R(u_k)|| across iterations               |
| - If line search fails: DO NOT take alpha = 1.0 or alpha = 0.25                  |
| - Mark ls_failed = True and terminate while_loop early (stop wasting iters)       |
| - Return (u_best, R_best)                                                         |
+-----------------------------------------------------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
| LEVEL 2: Increment Convergence Check (src/fe_jax/fea.py)                         |
| - Check ||R_best|| against strict tolerances (e.g. rel=1e-8, abs=1e-8)            |
|   -> If passed: status = CONVERGED_STRICT                                         |
| - Else check ||R_best|| against loose tolerances (e.g. rel=1e-4, abs=1e-4)        |
|   -> If passed: status = CONVERGED_LOOSE (log warning, advance)                   |
| - Else: status = INCREMENT_FAILED                                                 |
+-----------------------------------------------------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
| LEVEL 3: Outer Step Recovery (src/fe_jax/fiber_mechanics/fiber_mechanics_fea.py)  |
| If status == INCREMENT_FAILED:                                                    |
|   Attempt 1 (Contact Refresh / RELAX):                                            |
|     Revert to u_best. Keep external load constant.                                |
|     Re-run contact detection (preprocess_bvp_update) to refresh active pairs.     |
|     Re-solve Newton step with fresh contact topology.                             |
|   Attempt 2 (Adaptive Step Cutback / Bisection):                                  |
|     If contact refresh was exhausted or failed:                                   |
|     Bisect the load increment: dt = dt / 2 (or delta_param / 2).                  |
|     Retry from last converged equilibrium state.                                  |
|   Attempt 3 (Terminal Kill):                                                      |
|     If dt < dt_min or retries exceeded:                                           |
|     Halt simulation immediately. Raise RuntimeError with comprehensive diagnostics.|
+-----------------------------------------------------------------------------------+
```

---

## Detailed Technical Specifications

### 1. Level 1: Best-State Tracking & Early Exit in `fea.py`
Inside `solve_nonlinear_step`, the `jax.lax.while_loop` state carries the best state found so far:
- Loop state: `(iter, u, R, isv, info, res_hist, u_best, R_best, norm_R_best, ls_failed)`
- In `while_body`, after `line_search`:
  ```python
  norm_R_trial = jnp.linalg.norm(R_trial)
  is_better = norm_R_trial < norm_R_best
  u_best = jnp.where(is_better, u_trial, u_best)
  R_best = jnp.where(is_better, R_trial, R_best)
  norm_R_best = jnp.where(is_better, norm_R_trial, norm_R_best)
  ```
- In `while_cond`:
  ```python
  def while_cond(state):
      iter, u, R, _, _, _, _, _, _, ls_failed = state
      return (
          (iter < solver_options.nonlinear_max_iter)
          & (relative_error > solver_options.nonlinear_relative_tol)
          & (absolute_error > solver_options.nonlinear_absolute_tol)
          & (~ls_failed)  # Terminate immediately if line search fails
      )
  ```
- If line search fails, `fallback_branch` does not overwrite `u` with a bad step; it flags `ls_failed = True`.

### 2. Level 2: Loose Convergence Tolerances in `SolverOptions`
Add fields to `SolverOptions` in `src/fe_jax/sparse_linear_solve.py`:
```python
@dataclass(eq=True, frozen=True)
class SolverOptions:
    ...
    loose_nonlinear_relative_tol: float = 1e-4
    loose_nonlinear_absolute_tol: float = 1e-4
    allow_loose_convergence: bool = True
```
At the exit of `solve_nonlinear_step`:
- Evaluate convergence against strict tolerances $\implies \text{status} = \text{STRICT}$.
- If failed and `allow_loose_convergence`, evaluate against loose tolerances $\implies \text{status} = \text{LOOSE}$.
- Return `(u_best, R_best, status, info)`.

### 3. Level 3: Outer Recovery in `fiber_mechanics_fea.py`
In `solve_fiber_mechanics_bvp`:
- Track `last_converged_vertices` and `last_converged_isvs`.
- When an increment fails:
  1. **On-Demand RELAX:** If `stage == "LOAD"` and on-demand relax is enabled, insert a localized `RELAX` step holding the load parameter fixed at the current value, run `preprocess_bvp_update(vertices_vd + u_best)` to re-generate contact pairs, and solve.
  2. **Adaptive Cutback:** If the step still fails, cut the parameter increment in half ($\Delta p \leftarrow \Delta p / 2$), revert coordinates to `last_converged_vertices`, and retry.
  3. **Immediate Fail-Fast:** If cutback reaches a minimum threshold ($\Delta p < \Delta p_{\min}$), raise `RuntimeError` immediately with full diagnostics.

---

## Phased Implementation Plan

- [ ] **Phase 1: Immediate GPU-Waste Safeguard (Zero Risk)**
  - In `src/fe_jax/fea.py:line_search`, update `fallback_branch` to return `jnp.full_like(u_trial, jnp.nan)` instead of accepting `alpha = 1.0`.
  - This safely escapes JIT tracing and triggers the existing `jnp.isnan(du_truss).any()` check in `fiber_mechanics_fea.py:422`, cleanly halting simulations on line search failure.

- [ ] **Phase 2: JAX Loop Refinement (`u_best` & Early Exit)**
  - Update `while_body` and `while_cond` in `fea.py` to track `u_best` and break out when line search fails.
  - Add `loose_nonlinear_relative_tol` to `SolverOptions`.
  - Accept steps meeting loose tolerance with a logged warning.

- [ ] **Phase 3: Outer Loop Contact Refresh (`RELAX` on Demand)**
  - In `fiber_mechanics_fea.py`, add retry logic upon step failure that re-evaluates contact connectivity on `vertices_vd + u_best` before declaring increment failure.

- [ ] **Phase 4: Adaptive Parameter Bisection for Beam BVPs**
  - Implement dynamic pseudo-timestep bisection for `19Tow_beam` and `AngleInterlock` benchmarks.
