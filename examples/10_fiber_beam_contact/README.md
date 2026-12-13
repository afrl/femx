# Example 10: 3D Fiber Mechanics — Corotational Beams, Nonlinear Trusses, & Spatial-Hash Contact

This example demonstrates **`femx`'s embedded 1D-in-3D structural fiber mechanics and pure-JAX GPU/CPU spatial-hash contact architecture** ([`run.py`](run.py)):

1. **Large-Rotation 3D Variational Corotational Beam Elastica (`fx.Beam3DPhysics`, `fx.BeamSection`, `fx.BeamDof`):** Bends a 3D circular cantilever fiber through a $150^\circ$ ($4\pi/3\ \mathrm{rad}$) roll-up arc under pure end moment $M_z$, deriving internal nodal forces/moments directly from a scalar corotational strain energy $\Pi_e(\mathbf{u}_e, \mathbf{x}_e)$ via `jax.grad` so element tangents remain strictly symmetric ($\mathbf{K}_e = \mathbf{K}_e^\top$) at arbitrarily large rotations.
2. **Geometrically Nonlinear 3D Pre-Tensioned Truss Cable Net (`fx.TrussPhysics`):** Compares Green–Lagrange finite-strain cable networks with low vs high initial `pre_strain`, demonstrating geometric tension stiffening $N/L_{\mathrm{cur}}(\mathbf{I} - \mathbf{e}_{\mathrm{cur}}\otimes\mathbf{e}_{\mathrm{cur}})$ and element-kernel derived quantities (`axial_force`, `axial_strain`, `axial_stress`).
3. **3D Crossed-Tow Compaction & Hex-Packed Bundle Spatial-Hash Contact (`fx.create_crossed_fibers`, `fx.hex_pack`, `fx.jax_hash_contact_batch`, `fx.solve_fiber_contact_bvp`):** Verifies 100% pair-set agreement of the 14-cell forward-stencil `jax_hash_contact_batch` search against exact brute-force search on a 19-fiber hexagonal close-packed tow, then solves multi-step transverse compaction of two $75^\circ$ crossed 4-fiber ribbons with smooth gap-parameterized penalty contact.

---

## 1. 3D Corotational Cantilever Elastica Roll-Up ($150^\circ$)

![Corotational Cantilever Elastica Roll-Up](figures/corotational_elastica_rollup.png)

- Manifold-aware `ElementGeometry` ($P = 1 < D = 3$) and `uses_element_kernel = True` allow 6-DOF/node 3D beams to plug directly into `FunctionSpace`, `Problem.solve_load_steps`, and `Solution.compute_derived("bending_moment_z")`.
- With 24 corotational 2-node beam elements, the $150^\circ$ curled tip trajectory matches the exact analytical Euler elastica circle ($x_{\mathrm{tip}} = \frac{L}{\theta}\sin\theta$, $y_{\mathrm{tip}} = \frac{L}{\theta}(1 - \cos\theta)$) to $< 0.2\%$ relative error.

---

## 2. Nonlinear Truss Stiffening & 3D Crossed-Tow Spatial-Hash Contact

![Crossed-Tow Compaction and Nonlinear Truss Net](figures/crossed_tow_and_truss_contact.png)

- **`jax_hash_contact_batch`:** Pure-JAX uniform-grid spatial hash with 14-cell forward neighbor stencil, `adjacency_block` self-fiber exclusion, and `jax.lax.scan` batched candidate compaction — zero external contact libraries required.
- **`solve_fiber_contact_bvp`:** Refreshes spatial-hash contact candidates between load steps (calling `prob.rebuild_sparsity()` when active pair connectivity updates) and enforces smooth gap-parameterized penalty contact preventing inter-tow penetration.

---

## 3. Running the Script

```bash
# CPU
JAX_PLATFORMS=cpu MPLBACKEND=Agg /home/ballarmk/dev/femx-improved/.venv/bin/python \
  examples/10_fiber_beam_contact/run.py

# CUDA GPU (shared-GPU VRAM hygiene)
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 MPLBACKEND=Agg \
  /home/ballarmk/dev/femx-improved/.venv/bin/python examples/10_fiber_beam_contact/run.py
```
