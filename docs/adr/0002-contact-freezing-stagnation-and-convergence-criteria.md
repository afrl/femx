# 0002: Contact Tangent Freezing Failure, Solver Stagnation, and Realistic Convergence Tolerances

## Context
In multi-tow textile simulations with dense contact (e.g., `19Tow_beam` with pin compaction), the nonlinear Newton-Raphson solver frequently stagnates at relative force residuals around $10^{-4}$ to $10^{-5}$ instead of converging to the default tolerances (`nonlinear_relative_tol = 1e-10`, `nonlinear_absolute_tol = 1e-8`). This burns significant GPU compute time in oscillatory limit cycles.

To eliminate this oscillation, a "hard contact freeze" was prototyped: during secondary sub-steps (`FREEZE` stage in schedule `LOAD FREEZE`), the contact tangent stiffness was held constant by setting $E_{\text{frozen}} = E(L_{\text{start}})$ and switching the contact element to `elastic_contact_truss_constant`.

The prototype failed catastrophically: `LOAD FREEZE` diverged rapidly, failed line search by step 8, and completely exploded by step 10 (beam expanding laterally to $z \in [-9.5, 13.5]$ with node displacements $> 16.0$). In contrast, `LOAD RELAX` ran stably for all 60 steps.

## Technical Diagnosis: Why Scalar Modulus Freezing Failed

1. **Collapse of Barrier Tangent Stiffness:**
   In `elastic_contact_truss_piecewise_quadratic`, the contact tangent stiffness is:
   $$\frac{\partial \sigma}{\partial d} = \frac{\partial E(d)}{\partial d} \epsilon_a + \frac{E(d)}{L_{\text{ref}}}$$
   At nominal contact penetration ($d = 0.16$), $\frac{\partial E}{\partial d} \epsilon_a = 55.36$ (accounting for $92\%$ of the total barrier stiffness), while $\frac{E}{L_{\text{ref}}} = 4.61$ (total stiffness $59.98$).
   Switching to `elastic_contact_truss_constant` zeroes $\frac{\partial E}{\partial d}$, collapsing the tangent stiffness by **$13\times$ at step entry and $>38\times$ under penetration**. The linear step overshoots violently ($\Delta u = -K^{-1} R$).

2. **Kinematic Zero-Strain Reference Distance Mismatch:**
   In `constitutive.py`, contact axial strain is computed as $\epsilon_a = \min(0, (L - L_{\text{ref}})/L_{\text{ref}})$ where $L_{\text{ref}} = \text{search\_radius} = 0.40$ (not the contact radius $r_1 + r_2 = 0.20$). A constant $E_{\text{frozen}}$ truss acts as a linear compressed spring pushing outward until $L = 0.40$, applying artificial expansion forces on fibers that are only in the halo.

3. **Halo Pair Deactivation:**
   Fiber pairs that start the stage in the halo ($0.20 < L \le 0.40$) have $E(L_{\text{start}}) = 0$. Freezing their modulus locks $E = 0$ for the entire stage, offering zero resistance when fibers subsequently penetrate during the step.

4. **Constitutive Parameter Freezing vs. Modified Newton-Raphson:**
   Modifying the physical constitutive relation ($E_{\text{frozen}}$) fundamentally alters the equilibrium equations. A true Modified Newton-Raphson scheme freezes the algebraic Jacobian matrix $K_0 = \left. \frac{\partial R}{\partial u} \right|_{u_0}$ during the linear solve ($K_0 \Delta u = -R(u_k)$) while evaluating the exact nonlinear residual $R(u_k)$ at every iteration.

## Decisions

1. **Reject Constitutive Parameter Freezing:**
   Do not freeze scalar contact moduli or switch constitutive kernels to constant stiffness during solve stages. Prototype code backed up to branch `nathan/backup/freeze-contact-attempt` (commit `143989e4`). Main line restored to clean `HEAD`.

2. **Lower Solver Convergence Tolerances for Penalty Contact:**
   Cease chasing $10^{-9}$ / $10^{-10}$ convergence in dense contact simulations. 
   - Standard industrial solvers (Abaqus/Standard, LS-DYNA Implicit) converge force residuals to $0.5\% - 1\%$ ($10^{-2} - 5\times 10^{-3}$) and rely on displacement increments $\|\Delta u\| / \|u\| \le 10^{-3}$.
   - Chasing sub-$10^{-6}$ tolerances with penalty contact is mathematically ill-posed due to non-smooth contact activation kinks and floating-point condition limits ($\kappa(K) \sim 10^8 - 10^{10} \implies \epsilon_{\text{mach}} \kappa(K) \sim 10^{-6}$).
   - Set target nonlinear relative tolerance to $\approx 10^{-4}$ and absolute tolerance to $\approx 10^{-4}$ for multi-tow contact BVPs.

## High-Priority Follow-ups & Future Directions

1. **Fix Line Search Fallback Mode:**
   In `fea.py:894`, when backtracking line search exhausts `max_backtracks`, it currently resets `alpha = fallback_alpha` (default $1.0$). Taking $\alpha = 1.0$ in a direction proven to increase energy causes catastrophic divergence.
   - *Action:* Update line search fallback to select the best evaluated trial step $\arg\min_\alpha \|R(\alpha)\|$ or fall back to $\alpha = 0.0$ / early step termination.

2. **Displacement Increment & Stagnation Stopping Criteria:**
   Add stopping criteria to `while_cond` in `fea.py`:
   - Displacement norm: stop if $\|\Delta u_k\|_\infty < \text{tol}_{\Delta u}$ (e.g. $10^{-4} \times r_{\text{fiber}}$).
   - Stagnation / plateau detection: stop if relative residual reduction over $M=3$ iterations is below $\epsilon_{\text{progress}} = 2\%$ and residual is already below $10^{-3}$.

3. **Adaptive Load Stepping:**
   With beam elements providing genuine flexural rigidity ($EI$), load increment bisection upon line search failure can now robustly traverse tight contact bifurcations without truss singularity.
