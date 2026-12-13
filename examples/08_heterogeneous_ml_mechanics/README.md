# Example 08: Heterogeneous Materials, Machine-Learned Mechanics, & Learned Bases

This example demonstrates **`femx`'s heterogeneous material, machine-learned constitutive/initializer, and Petrov–Galerkin learned-basis infrastructure** across three self-contained benchmarks in a single reproducible script ([`run.py`](run.py)):

1. **Functionally Graded Composite Plate (`fx.HeterogeneousPhysics` + `fx.halpin_tsai_orthotropic` + `fx.evaluate_spatial_field`):** Maps spatially varying carbon/epoxy fiber volume fraction $v_f(\mathbf{x})$ and curvilinear fiber steering angle $\theta(\mathbf{x})$ smoothly onto quadrature points, evaluates heterogeneous material derived fields (`material_E_x`, `material_angle_deg`, `von_mises`), and verifies end-to-end reverse-mode AD sensitivities via `Problem.differentiable_solve()` against central finite differences.
2. **Machine-Learned Constitutive Models & Solver Initializers (`fx.MLConstitutiveModel`, `fx.init_strain_energy_mlp`, `fx.MockMLConstitutiveModel`, `fx.MLSolverInitializer`, `fx.MockMLSolverInitializer`):** Compares finite-strain compressible Neo-Hookean hyperelasticity against `MockMLConstitutiveModel` (exact reproduction to machine precision) and an invariant-based Input-Convex Neural Network (ICNN) strain-energy MLP guaranteeing exact zero stress at $\mathbf{F} = \mathbf{I}$, while accelerating Newton–Raphson convergence via both physics-informed `MLSolverInitializer.train_step(..., objective="energy")` and `MockMLSolverInitializer.from_linear_surrogate(...)`.
3. **Learned Trial Bases & Petrov–Galerkin Enrichment (`fx.MockLearnedBasis`, `fx.BubbleMLPBasis`, `fx.HierarchicalTestBasis`, `fx.validate_learned_basis`):** Demonstrates exact $P_2$ solution recovery on a coarse $P_1$ mesh via local Schur static condensation (`condense_interior=True`) and end-to-end basis weight training through `Problem.differentiable_solve(wrt="basis")`.

---

## 1. Halpin–Tsai Steered-Fiber Functionally Graded Plate

![Halpin-Tsai Functionally Graded Plate](figures/halpin_tsai_fgm_plate.png)

- **Constituents:** Carbon fiber ($E_f = 230\ \mathrm{GPa}$, $\nu_f = 0.20$) in epoxy matrix ($E_m = 3.8\ \mathrm{GPa}$, $\nu_m = 0.36$).
- **Derived Quantities:** `HeterogeneousPhysics` automatically registers `material_<key>` `DerivedQuantitySpec` entries alongside base `stress`, `strain`, and `von_mises`, enabling direct `FieldOutput` projection and VTU export.
- **Reverse-Mode AD Verification:** Differentiating structural compliance $J(\mathbf{p}) = \mathbf{f}_{\mathrm{ext}}^\top \mathbf{u}(\mathbf{p})$ wrt `(vf_min, vf_span, theta_0, theta_amp)` matches central finite differences to $\mathcal{O}(10^{-9})$ relative error.

---

## 2. ML Constitutive Potentials & Solver Initializers

![ML Constitutive Models and Solver Initializers](figures/ml_constitutive_and_initializer.png)

- **`MockMLConstitutiveModel.from_hyperelastic`:** Reproduces standard `Hyperelasticity` displacement and Cauchy stress to $< 10^{-12}$ relative error through the `MLConstitutiveModel` potential pipeline.
- **`init_strain_energy_mlp`:** Uses shifted second-order right Cauchy–Green invariants with reference-value subtraction so $W(\mathbf{I}) = 0$ and $\|\mathbf{P}(\mathbf{I})\| < 10^{-14}$ for all network weights.
- **Nonlinear Iteration Speedup:** Both the trained coordinate-conditioned `MLSolverInitializer.mlp` and `MockMLSolverInitializer.from_linear_surrogate` (delegated 100% to `jetsci` via `Problem.solve`) reduce finite-strain Newton–Raphson iteration counts while converging to the identical nonlinear equilibrium.

---

## 3. Learned Trial Bases & Differentiable Petrov–Galerkin Spaces

![Learned Basis and Petrov-Galerkin Training](figures/learned_basis_petrov_galerkin.png)

- **`MockLearnedBasis.quadratic_bubble`:** Passes `validate_learned_basis` ($C^2$ raw-network Hessian guard, partition of unity) and reproduces the exact $P_2$ (`degree=2`) $L^2$ error on a coarse $P_1$ mesh via batched element-local Schur static condensation (`solve_batched_direct` from `jetsci.jax_linear`).
- **`BubbleMLPBasis` + `HierarchicalTestBasis`:** Optimizes interior neural bubble weights directly through `Problem.differentiable_solve(wrt="basis")`.

---

## 4. Running the Script

```bash
# CPU
JAX_PLATFORMS=cpu MPLBACKEND=Agg /home/ballarmk/dev/femx-improved/.venv/bin/python \
  examples/08_heterogeneous_ml_mechanics/run.py

# CUDA GPU (shared-GPU VRAM hygiene)
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 MPLBACKEND=Agg \
  /home/ballarmk/dev/femx-improved/.venv/bin/python examples/08_heterogeneous_ml_mechanics/run.py
```
