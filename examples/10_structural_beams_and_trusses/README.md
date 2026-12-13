# Example 10: 1D-in-3D Structural Mechanics — Corotational Beams & Nonlinear Trusses

This example demonstrates **`femx`'s general embedded 1D-in-3D structural mechanics (`femx.physics.beam` and `femx.physics.truss`)** ([`run.py`](run.py)):

1. **Large-Rotation 3D Variational Corotational Beam Elastica (`fx.Beam3DPhysics`, `fx.BeamSection`, `fx.BeamDof`):** Bends a 3D circular cantilever beam through a $150^\circ$ ($5\pi/6\ \mathrm{rad}$) roll-up arc under pure end moment $M_z$, deriving internal nodal forces/moments directly from a scalar corotational strain energy $\Pi_e(\mathbf{u}_e, \mathbf{x}_e)$ via `jax.grad` so element tangents remain strictly symmetric ($\mathbf{K}_e = \mathbf{K}_e^\top$) at arbitrarily large rotations.
2. **Geometrically Nonlinear 3D Pre-Tensioned Truss Cable Net & Snap-Through Arch (`fx.TrussPhysics`, `Problem.update_bcs`):** Compares Green–Lagrange finite-strain 3D cable networks with low vs high initial `pre_strain` demonstrating geometric tension stiffening $N/L_{\mathrm{cur}}(\mathbf{I} - \mathbf{e}_{\mathrm{cur}}\otimes\mathbf{e}_{\mathrm{cur}})$, and steps a 3D shallow Von Mises arch through snap-through via `Problem.update_bcs(...)` ($O(1)$ XLA compilation) matching Crisfield's analytical cubic equilibrium curve to machine precision.

*(Note: Textile filament generators, hexagonal tow packing, VTMS `.fib`/`.fab` I/O, and GPU spatial-hash filament contact live in the companion `texmechx` package layered on top of `femx`.)*

---

## 1. 3D Corotational Cantilever Elastica Roll-Up ($150^\circ$)

![Corotational Cantilever Elastica Roll-Up](figures/corotational_elastica_rollup.png)

- Manifold-aware `ElementGeometry` ($P = 1 < D = 3$) and `uses_element_kernel = True` allow 6-DOF/node 3D beams to plug directly into `FunctionSpace`, `Problem.solve_load_steps`, and `Solution.compute_derived("bending_moment_z")`.
- With 24 corotational 2-node beam elements, the $150^\circ$ curled tip trajectory matches the exact analytical Euler elastica circle ($x_{\mathrm{tip}} = \frac{L}{\theta}\sin\theta$, $y_{\mathrm{tip}} = \frac{L}{\theta}(1 - \cos\theta)$) to $< 0.2\%$ relative error.

---

## 2. Nonlinear 3D Pre-Tensioned Truss Network & Arch Snap-Through

![Nonlinear Truss Cable Net and Snap-Through](figures/nonlinear_truss_network.png)

- **`TrussPhysics`:** Supports `"linear"`, `"engineering"`, `"green_lagrange"`, and `"logarithmic"` axial strain measures in 1D/2D/3D with exact analytical geometric stiffness and `axial_force`, `axial_strain`, `axial_stress`, and `strain_energy` derived outputs.
- **`Problem.update_bcs(...)`:** Updates Dirichlet/Neumann boundary schedules in-place across multi-step paths while keeping the compiled nonlinear Newton–Krylov XLA kernel cached ($O(1)$ compilation).

---

## 3. Running the Script

```bash
# CPU
JAX_PLATFORMS=cpu MPLBACKEND=Agg /home/ballarmk/dev/femx-improved/.venv/bin/python \
  examples/10_structural_beams_and_trusses/run.py

# CUDA GPU (shared-GPU VRAM hygiene)
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 MPLBACKEND=Agg \
  /home/ballarmk/dev/femx-improved/.venv/bin/python examples/10_structural_beams_and_trusses/run.py
```
