# Example 13 — Bulk Mixed-Element Grids & Top-Level JAX JIT Compilation

Demonstrates `femx`'s restored bulk mixed-grid support with same-shape `ElementBatch` compilation (`Mesh.from_blocks`, `CellBlock`, `FacetBlock`, `rectangle_mixed_tri_quad`, `box_mixed_tet_hex`, lossless multi-block `write_vtu`/`read_mesh`) and end-to-end top-level `jax.jit` compilation across `Problem.solve()`, `Problem.solve_load_steps()` (`jax.lax.scan`), dynamic traced geometry/BCs, sparse `ConstraintReductionPlan`, and Symbolic-Numeric JIT AMG (`AMGSymbolicHierarchy` in `jetsci`).

## Highlights

1. **2D (`Q2 Quad + P2 Tri`) & 3D (`Hex8 + Tet4`) Mixed Grids + Lossless VTU I/O:**
   - Constructs a quadratic 2D mixed bi-material mesh (`20 Q2 + 40 P2`, `378` DOFs), round-trips it losslessly through `write_vtu` / `read_mesh` preserving all cell blocks, connectivity, and integer `cell_tags`, and solves a bi-material plane-strain laminate via `RegionPhysics` + top-level JIT AMG (`max |u_x - u_exact| = 6.283e-13`, exact `6.000000x` $\sigma_{yy}$ stress jump across the Quad/Tri interface).
   - Solves a quadratic 2D mixed cantilever (`450` DOFs, JIT AMG in `50` CG iters, tip $u_y = -0.66738$) and a 3D mixed `Hex8 + Tet4` mesh (`48 Hex8 + 288 Tet4`, `525` DOFs; 3D linear patch test $L^2$ error `8.051e-16`, cantilever tip $u_z = -0.16237$).
2. **Direct Top-Level `jax.jit(Problem.solve)` with Dynamic Geometry & BCs + End-to-End AD:**
   - Wraps `prob.solve(cfg, vertices=..., dirichlet_values=..., neumann_values=...)` directly in `@jax.jit` on a mixed `Quad + Tri` cantilever and sweeps 3 tapered/stretched geometries and traction loads with **`traces = 1`** (zero XLA retracing), matching fresh static reference `Problem` solves to `1.451e-13`.
   - Computes reverse-mode `jax.grad` directly through `@jax.jit(prob.solve)` with respect to geometric `taper`, `length_scale`, and `tip_traction_y`, matching central finite differences to `8.50e-11`–`6.98e-08`.
3. **Single-Trace `Problem.solve_load_steps()` (JIT AMG) & Sparse JIT Constrained RVE:**
   - Solves an 8-step finite-strain compressible Neo-Hookean continuation on a mixed `Quad + Tri` mesh inside a single compiled `jax.lax.scan` XLA executable (`traces = 1`, steady 8-step GPU scan `111.7 ms`, relative error vs direct reference `7.34e-17`) using end-to-end Symbolic-Numeric JIT AMG.
   - Solves a mixed-grid `PeriodicBC` + `MultiPointConstraint` RVE under top-level `@jax.jit` via pure-JAX sparse `ConstraintReductionPlan` + JIT AMG (`traces = 1`, periodic error `0.00e+00`, MPC error `0.00e+00`, zero CPU SciPy round-trips).

## Verified Summary Table

| Experiment | Mesh / Batches | Metric | Verified Result |
| :--- | :--- | :--- | :--- |
| **Part 1A** — 2D Mixed `Q2+P2` VTU round-trip & laminate | `20 Q2 + 40 P2` (`378` DOFs) | $\max |u_x - u_{\text{exact}}|$, $\sigma_{yy}$ jump | `6.283e-13`, `6.000000x` (exact `6.0`) |
| **Part 1B** — 2D Mixed `Q2+P2` cantilever (JIT AMG) | `Q2 + P2` (`450` DOFs) | AMG CG iters, tip $u_y$ | `50` iters, `-0.66738` |
| **Part 1C** — 3D Mixed `Hex8+Tet4` patch & bending | `48 Hex8 + 288 Tet4` (`525` DOFs) | Patch $L^2$ error, tip $u_z$ | `8.051e-16`, `-0.16237` |
| **Part 2** — Dynamic geometry + BC sweep under `@jax.jit` | 2D Mixed `Q1+P1` (`3` configs) | XLA traces, max err vs static | `traces = 1`, `1.451e-13` |
| **Part 2** — Shape & BC `jax.grad` through `@jax.jit(prob.solve)` | `(taper, length_scale, tip_ty)` | Max AD vs FD rel. error | `6.98e-08` |
| **Part 3A** — 8-step Neo-Hookean `solve_load_steps` (JIT AMG) | 2D Mixed `Q1+P1` (`182` DOFs) | Traces, steady scan time, err | `traces = 1`, `111.7 ms`, `7.34e-17` |
| **Part 3B** — Sparse JIT `PeriodicBC + MPC` RVE (JIT AMG) | 2D Mixed `Q1+P1` (`121` DOFs) | Traces, periodic & MPC error | `traces = 1`, `0.00e+00`, `0.00e+00` |

## Figures

| 2D (`Q2+P2`) & 3D (`Hex8+Tet4`) Mixed-Grid Fields & Batching | Top-Level JIT Dynamic Sweep, Shape AD, Load-Step Scan, & Constrained RVE |
| :---: | :---: |
| ![Mixed-Grid 2D and 3D Fields](figures/mixed_grid_2d_3d_fields.png) | ![Top-Level JIT Workflows](figures/top_level_jit_workflows.png) |

## Running

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 MPLBACKEND=Agg \
  .venv/bin/python examples/13_mixed_grids_and_top_level_jit/run.py
```
