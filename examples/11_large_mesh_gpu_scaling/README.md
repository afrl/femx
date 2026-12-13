# Example 11: Isolated-Process Large-Mesh Single-GPU Scaling Suite

This benchmark suite demonstrates **`femx`'s large-mesh `float64` GPU scaling** on a single 6,144 MiB NVIDIA RTX A3000 Laptop GPU across three distinct multi-physics problem classes:

1. **[`scale_3d_heterogeneous_composite.py`](scale_3d_heterogeneous_composite.py):** 3D Halpin–Tsai functionally graded steered-fiber orthotropic `Hex8` elasticity comparing assembled `operator="csr"` ELLPACK Block-Jacobi PCG (up to $40^3$, `206,763` DOFs) against memory-lean `operator="matrix_free"` Block-Jacobi PCG (up to $64^3$, **`823,875` `float64` DOFs**).
2. **[`scale_nonlinear_ml_initialized_hyperelastic.py`](scale_nonlinear_ml_initialized_hyperelastic.py):** 3D finite-strain `MockMLConstitutiveModel` (compressible Neo-Hookean strain-energy potential differentiated via `jax.grad` and matrix-free `jax.jvp`) comparing zero initialization against `MockMLSolverInitializer.from_linear_surrogate` up to $36^3$ (`151,959` DOFs).
3. **[`scale_fiber_network_contact.py`](scale_fiber_network_contact.py):** 3D hexagonally close-packed wavy multi-tow `Beam3DPhysics` (6-DOF/node variational corotational beams) coupled with pure-JAX `jax_hash_contact_batch` broad+narrow spatial hashing and `JaxHashContactContribution` smooth gap-parameterized penalty contact up to **721 fibers / `177,366` DOFs** (`249,744` candidate pairs, `84,264` active contact pairs).

---

## 1. Isolated-Subprocess GPU Memory Protocol

`run_scaling.py` spawns every benchmark and mesh resolution sequentially in a **fresh isolated Python subprocess** (`subprocess.run([sys.executable, ...], check=True)`) with:
- `XLA_PYTHON_CLIENT_PREALLOCATE=false`
- `XLA_PYTHON_CLIENT_MEM_FRACTION=0.92` (explicitly overriding any inherited `0.45` test-suite cap)

This ensures each large-mesh case has full access to device VRAM without accumulating XLA compilation caches across mesh sizes, and guarantees 100% GPU VRAM release upon subprocess exit before the next case launches.

![Large-Mesh GPU Scaling Summary](figures/scaling_summary.png)

---

## 2. Measured Single-GPU Scaling Results (NVIDIA RTX A3000, 6,144 MiB VRAM, `float64`)

All figures below are recorded directly in [`scaling_results.json`](scaling_results.json) (steady-state `jax.block_until_ready` wall times after warm-up compilation).

### Benchmark 1 — 3D Halpin–Tsai Functionally Graded Composite (`Hex8`, `float64`)

| Operator | Mesh | Elements | Nodes | DOFs | PCG Iters | Steady-State Solve [s] | Setup + JIT [s] | Peak JAX VRAM [MiB] | Host RSS [MiB] |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `csr` | $16^3$ | 4,096 | 4,913 | 14,739 | 157 | 0.1347 | 3.95 | 170.51 | 1,157.52 |
| `csr` | $28^3$ | 21,952 | 24,389 | 73,167 | 282 | 0.9493 | 5.89 | 821.03 | 1,447.10 |
| `csr` | $40^3$ | 64,000 | 68,921 | 206,763 | 409 | 3.7228 | 12.42 | 2,340.49 | 1,795.24 |
| `matrix_free` | $20^3$ | 8,000 | 9,261 | 27,783 | 198 | 0.7131 | 3.61 | 154.45 | 922.41 |
| `matrix_free` | $36^3$ | 46,656 | 50,653 | 151,959 | 367 | 7.4365 | 10.30 | 663.03 | 999.69 |
| `matrix_free` | $52^3$ | 140,608 | 148,877 | 446,631 | 535 | 32.5550 | 35.37 | 1,759.95 | 1,120.55 |
| `matrix_free` | $64^3$ | 262,144 | 274,625 | **823,875** | 663 | 74.6686 | 77.75 | **3,209.14** | 1,290.89 |

*Key takeaway*: Assembled `operator="csr"` delivers $2.5\times$–$4\times$ faster per-iteration matvec throughput up to $\sim 207\text{k}$ DOFs (`2.29 GiB` VRAM at $40^3$), while `operator="matrix_free"` paired with `assemble_nodal_diagonal_blocks` scales **$4\times$ larger (`823,875` `float64` DOFs) inside just `3.13 GiB` peak JAX VRAM**.

---

### Benchmark 2 — 3D Finite-Strain `MLConstitutiveModel` + `MockMLSolverInitializer`

| Mesh | Elements | DOFs | Zero-Init Newton Iters | ML-Init Newton Iters | Iter Reduction | Zero-Init Time [s] | ML-Init Total Time [s] | Peak JAX VRAM [MiB] | Host RSS [MiB] |
| :---: | ---: | ---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| $12^3$ | 1,728 | 6,591 | 5 | 4 | 20.0% | 0.7404 | 0.6539 | 133.55 | 904.53 |
| $20^3$ | 8,000 | 27,783 | 6 | 4 | **33.3%** | 7.6869 | 5.8043 | 339.94 | 945.64 |
| $28^3$ | 21,952 | 73,167 | 6 | 4 | **33.3%** | 32.3281 | 24.1512 | 936.70 | 998.54 |
| $36^3$ | 46,656 | **151,959** | 6 | 4 | **33.3%** | 86.4376 | **64.7282** | **1,979.54** | 1,072.14 |

*Key takeaway*: At `151,959` DOFs ($36^3$), initializing the finite-strain `MLConstitutiveModel` Newton–PCG solve via the linear-PDE surrogate cuts Newton iterations by **33.3%** (`6 -> 4`) and reduces total end-to-end wall-clock solve time (including surrogate solve!) by **25.1%** (`86.44 s -> 64.73 s`), converging to the identical equilibrium ($\|\mathbf{u}_{\mathrm{ML}} - \mathbf{u}_{\mathrm{zero}}\|/\|\mathbf{u}_{\mathrm{zero}}\| < 10^{-10}$).

---

### Benchmark 3 — 3D Hex-Packed Multi-Tow `Beam3DPhysics` + `jax_hash_contact_batch`

| Tow Configuration | Beam Elements | Nodes | DOFs | `jax_hash` Search [ms] | Candidate Pairs | Active Contact Pairs | Newton Iters | Coupled Solve [s] | Peak JAX VRAM [MiB] |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| 37 fibers $\times$ 28 elems | 1,036 | 1,073 | 6,438 | 10.02 | 7,650 | 2,610 | 6 | 0.6233 | 657.92 |
| 127 fibers $\times$ 32 elems | 4,064 | 4,191 | 25,146 | 10.31 | 33,174 | 11,286 | 5 | 2.6669 | 513.38 |
| 367 fibers $\times$ 36 elems | 13,212 | 13,579 | 81,474 | 18.55 | 112,488 | 38,184 | 6 | 15.4711 | 956.23 |
| 721 fibers $\times$ 40 elems | 28,840 | 29,561 | **177,366** | **21.67** | **249,744** | **84,264** | 6 | 53.6636 | **2,361.72** |

*Key takeaway*: Pure-JAX GPU spatial hashing (`jax_hash_contact_batch`) evaluates `29,561` 3D beam nodes across 721 wavy fibers and compacts `249,744` candidate pairs in **21.67 ms**, while the coupled corotational beam + smooth gap-penalty contact Newton–PCG solve converges in **6 Newton iterations** inside `2.31 GiB` VRAM.

---

## 3. Running the Scaling Suite

```bash
# Full 15-subprocess GPU scaling benchmark suite (default)
MPLBACKEND=Agg /home/ballarmk/dev/femx-improved/.venv/bin/python \
  examples/11_large_mesh_gpu_scaling/run_scaling.py

# Fast smoke check (--quick) for CI or CPU verification
MPLBACKEND=Agg /home/ballarmk/dev/femx-improved/.venv/bin/python \
  examples/11_large_mesh_gpu_scaling/run_scaling.py --quick
```
