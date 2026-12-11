# `femx` Examples Gallery

A curated suite of seven self-contained, quantitatively verified multi-physics finite element demonstrations powered by `femx` (`0.2.0`) and `jetsci` (`float64`, CPU and CUDA GPU). Every example includes a problem schematic, publication-quality solution and derived-field figures, analytical or finite-difference verification, and a reproducible single-file script.

---

## 1. Overview Table

| # | Example | Physics & Formulation | Mesh & Elements | Solver & Preconditioner | Featured Derived Quantities | Key Verified Benchmark Result |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **01** | [Timoshenko Cantilever Beam](01_cantilever_2d/README.md) ([`run.py`](01_cantilever_2d/run.py)) | 2D Isotropic Linear Elasticity (Plane Stress) | $48 \times 12$ structured `Q2` quads (576 cells, 4,850 DOFs) + 3-mesh convergence study | `SolverConfig(method="auto")` (CG + AMG/precond, `rtol=1e-12`) | `stress` ($\sigma_{xx}, \sigma_{yy}, \tau_{xy}$), `von_mises`, `strain` ($\varepsilon_{xx}, \varepsilon_{yy}, \gamma_{xy}$) | Tip $u_y = -13.349996\ \mathrm{mm}$ vs exact $-13.350\ \mathrm{mm}$ (rel. err $2.93\times 10^{-7}$); exact Q2 rates $O(h^3)$ disp. (`3.08/3.03`) & $O(h^2)$ stress (`2.00/2.00`) |
| **02** | [Plate with Circular Hole (Isotropic vs Orthotropic)](02_plate_hole_orthotropic/README.md) ([`run.py`](02_plate_hole_orthotropic/run.py)) | 2D Plane-Stress Isotropic vs Orthotropic Composite (`LinearElasticity.orthotropic`) | Mapped, radially graded curved `Q2` quarter-plate ($W=H=24a$, 1,440 cells, 11,826 DOFs, $\det J > 0$) | `SolverConfig(method="auto")` (CG + precond, `rtol=1e-11`) | `stress`, `von_mises`, `strain`, rim hoop $\sigma_{\theta\theta}(a,\theta)$ | Iso $K_t = 3.014$ (Kirsch $3.000$, $+0.47\%$); Carbon/Epoxy $K_t^{\mathrm{ortho}} = 7.010$ (Lekhnitskii $6.906$, $+1.50\%$); $2.33\times$ anisotropy jump |
| **03** | [3D Cantilever Beam (Bending + Torsion)](03_cantilever_3d/README.md) ([`run.py`](03_cantilever_3d/run.py)) | 3D Isotropic Linear Elasticity (`formulation="3d"`) | $30 \times 8 \times 8$ `Hex8` (`box_hex`, 1,920 cells, 7,533 DOFs) | CG + Chebyshev (`rtol=1e-10`, 139 iters) | `stress` ($\sigma_{xx}, \tau_{xy}, \tau_{xz}$), `von_mises`, `strain` (anticlastic $\varepsilon_{yy}, \varepsilon_{zz}$), `strain_energy_density` | Tip $u_y = -1.14155\ \mathrm{mm}$, twist $\theta_x = 0.004802\ \mathrm{rad}$ ($-1.49\%$ vs Saint-Venant warping restraint), anticlastic $-\varepsilon_{zz}/\varepsilon_{xx} = 0.3332$ ($\nu=0.33$) |
| **04** | [Neo-Hookean Cook's Membrane](04_hyperelastic_cook/README.md) ([`run.py`](04_hyperelastic_cook/run.py)) | 2D Finite-Strain Compressible Neo-Hookean Hyperelasticity (Plane Strain) | Mapped $16 \times 16$ tapered `Q2` quads (256 cells, 2,178 DOFs) | Newton–Raphson + Armijo backtracking (CG + Chebyshev, 13 Newton iters) | `cauchy_stress` ($\boldsymbol{\sigma}, \sigma_{\mathrm{vM}}$), `green_lagrange_strain` ($\mathbf{E}$), `deformation_gradient` ($J = \det\mathbf{F}$) | Tip $u_y = +10.768\ \mathrm{mm}$ ($22.4\%$ span, $-25.74\%$ stiffening vs linear $+14.500\ \mathrm{mm}$); $J \in [0.8373, 1.0446] > 0$; reaction balance err $5.85\times 10^{-13}$ |
| **05** | [Anisotropic & Nonlinear Heat Diffusion](05_heat_anisotropic/README.md) ([`run.py`](05_heat_anisotropic/run.py)) | 2D Rotated Orthotropic $\mathbf{K}(\theta)$ & Temperature-Dependent $k(T)$ Heat Conduction | $24 \times 24$ structured `Q2` quads (576 cells, 2,401 DOFs) | Linear CSR solve (Part A) & Newton–Raphson (Part B, 4 iters) | `temperature_gradient`, `heat_flux` ($\mathbf{q} = -\mathbf{K}\nabla T$), `heat_flux_magnitude`, misalignment $\angle(-\nabla T, \mathbf{q})$ | Anisotropic misalignment max $54.90^\circ$ (exact bound $54.903^\circ$) vs iso $4.39\times 10^{-15\,\circ}$; 1D Kirchhoff $L^2(T)$ err $5.74\times 10^{-4\,^\circ}\mathrm{C}$; weak energy err $2.39\times 10^{-15}$ |
| **06** | [Custom `PhysicsModel` + End-to-End AD](06_custom_physics_ad/README.md) ([`run.py`](06_custom_physics_ad/run.py)) | Custom `ScreenedPoisson(PhysicsModel)` + Reverse-Mode AD Optimization | $28 \times 28$ `Q1` quads (784 cells, 841 DOFs) | CSR Jacobi-PCG via `Problem.differentiable_solve()` + `jax.grad` | Custom `diffusive_flux`, `reaction_rate`, `flux_magnitude`, exact $\partial J/\partial \kappa_e$ | Reverse-mode AD vs central FD (16 elems): max rel. err $1.385\times 10^{-8}$; 15-step PGD reduces tracking objective $J$ by **99.54%** ($219.5\times$, $\bar{u}_{\mathrm{obs}}: 0.273 \to 0.646$) |
| **07** | [Composite Plate with Elastoplastic Inclusion](07_composite_elastoplastic_inclusion/README.md) ([`run.py`](07_composite_elastoplastic_inclusion/run.py)) | Multi-Region `RegionPhysics` (`LinearElasticity` matrix + Hill 1948 `OrthotropicPlasticity` inclusion, $\theta=30^\circ$) | Conforming 5-block O-grid `Q1` quarter-plate (352 cells, 774 DOFs) | Direct CSR Newton–Raphson (14 load/unload steps, $\le 5$ iters/step) + `differentiable_solve()` AD | Discontinuous `stress` (`by_region=True`, `element_nodal_values`), `von_mises`, `equivalent_plastic_strain`, residual stress | Continuous $\sigma_{xx}$ ($192.1$ vs $192.8\ \mathrm{MPa}$) & $4.1\times$ $\sigma_{yy}$ jump ($-25.1$ vs $-102.1\ \mathrm{MPa}$); residual $\sigma_{\mathrm{vM}}^{\mathrm{res}} = 118.6\ \mathrm{MPa}$; AD vs FD max rel. err $2.83\times 10^{-9}$ |

---

## 2. Visual Showcase

### 01 — 2D Timoshenko Cantilever Beam under Parabolic Tip Shear
Validates 2D plane-stress `Q2` elements against the exact Timoshenko/Airy stress-function solution, cleanly resolving both bending stresses ($\sigma_{xx} = \pm 240\ \mathrm{MPa}$) and parabolic transverse shear ($\tau_{xy} = -15\ \mathrm{MPa}$, contributing $+4.30\%$ shear deflection over Euler–Bernoulli). See [01_cantilever_2d/README.md](01_cantilever_2d/README.md) and [`run.py`](01_cantilever_2d/run.py).

| Problem Schematic | Cauchy Stress & Von Mises Fields |
| :---: | :---: |
| ![01 Schematic](01_cantilever_2d/figures/problem_schematic.png) | ![01 Stress Components](01_cantilever_2d/figures/stress_components.png) |

---

### 02 — Infinite Plate with a Circular Hole: Isotropic vs Orthotropic Composite
Demonstrates custom curved isoparametric `Q2` meshing with radial grading toward a circular cutout ($\max |r - a| = 1.11\times 10^{-16}$) and compares isotropic aluminum ($K_t = 3.014$, Kirsch $3.000$) against unidirectional carbon/epoxy ($K_t^{\mathrm{ortho}} = 7.010$, Lekhnitskii $6.906$), highlighting the $2.33\times$ concentration amplification and elongated fiber-axis shear-lag zone. See [02_plate_hole_orthotropic/README.md](02_plate_hole_orthotropic/README.md) and [`run.py`](02_plate_hole_orthotropic/run.py).

| Problem Schematic & Graded Q2 Mesh | Isotropic vs Orthotropic Stress Concentration |
| :---: | :---: |
| ![02 Schematic](02_plate_hole_orthotropic/figures/problem_schematic.png) | ![02 Orthotropic Comparison](02_plate_hole_orthotropic/figures/orthotropic_comparison.png) |

---

### 03 — 3D Cantilever Beam under Combined Bending & Torsional Shear (Hex8)
Solves full 3D linear elasticity on a structured `Hex8` beam subjected to combined vertical shear and end torque, capturing asymmetric shear superposition ($\tau_{xy}$), Saint-Venant torsional shear ($\tau_{xz}$) with root warping restraint, and 3D Poisson anticlastic saddle curvature ($-\varepsilon_{zz}/\varepsilon_{xx} = 0.333 \approx \nu$). See [03_cantilever_3d/README.md](03_cantilever_3d/README.md) and [`run.py`](03_cantilever_3d/run.py).

| Problem Schematic | Deformed 3D Surface Colored by Von Mises Stress |
| :---: | :---: |
| ![03 Schematic](03_cantilever_3d/figures/problem_schematic.png) | ![03 Deformed 3D Von Mises](03_cantilever_3d/figures/deformed_3d_von_mises.png) |

---

### 04 — 2D Finite-Strain Hyperelasticity: Neo-Hookean Cook's Membrane
Solves a large-deformation tapered membrane under plane strain using compressible Neo-Hookean hyperelasticity and damped Newton–Raphson with Armijo backtracking, contrasting $22.4\%$ finite-strain deflection ($-25.74\%$ geometric stiffening and physical edge-length preservation under $+22.5^\circ$ rotation) against small-strain linear elasticity. See [04_hyperelastic_cook/README.md](04_hyperelastic_cook/README.md) and [`run.py`](04_hyperelastic_cook/run.py).

| Problem Schematic | Neo-Hookean vs Linear Elasticity Deformed Shapes |
| :---: | :---: |
| ![04 Schematic](04_hyperelastic_cook/figures/problem_schematic.png) | ![04 Deformed vs Linear](04_hyperelastic_cook/figures/deformed_vs_linear.png) |

---

### 05 — 2D Anisotropic & Temperature-Dependent Heat Diffusion
Illustrates rotated orthotropic thermal conduction ($k_\parallel/k_\perp = 10$, $\theta = 35^\circ$) where Fourier heat flux $\mathbf{q} = -\mathbf{K}\nabla T$ diverges from $-\nabla T$ up to the exact theoretical bound $54.90^\circ$, alongside nonlinear temperature-dependent conduction $k(T) = k_0(1 + \beta T)$ solved in 4 Newton iterations and verified via Kirchhoff transformation. See [05_heat_anisotropic/README.md](05_heat_anisotropic/README.md) and [`run.py`](05_heat_anisotropic/run.py).

| Problem Schematic | Temperature & Heat Flux Streamlines (Iso vs Aniso) |
| :---: | :---: |
| ![05 Schematic](05_heat_anisotropic/figures/problem_schematic.png) | ![05 Temperature and Flux Streamlines](05_heat_anisotropic/figures/temperature_and_flux_streamlines.png) |

---

### 06 — Custom `PhysicsModel` (Screened Poisson) + End-to-End Automatic Differentiation
Subclasses `femx.PhysicsModel` to define a spatially heterogeneous reaction-diffusion PDE with custom `DerivedQuantitySpec` outputs, differentiates a quadrature-integrated tracking objective through `Problem.differentiable_solve()` in a single reverse-mode pass (matching central FD to $1.385\times 10^{-8}$), and optimizes all 784 element diffusivities to cut objective error by 99.54%. See [06_custom_physics_ad/README.md](06_custom_physics_ad/README.md) and [`run.py`](06_custom_physics_ad/run.py).

| Problem Schematic & AD Pipeline | Optimization History & Initial vs Optimized Design |
| :---: | :---: |
| ![06 Schematic](06_custom_physics_ad/figures/problem_schematic.png) | ![06 AD Optimization History](06_custom_physics_ad/figures/ad_optimization_history.png) |

---

### 07 — Heterogeneous Composite Plate with an Elastoplastic Orthotropic Inclusion
Composes isotropic `LinearElasticity` (matrix) and rotated Hill 1948 `OrthotropicPlasticity` ($\theta=30^\circ$, inclusion) via `fx.RegionPhysics` on a conforming O-grid mesh with named boundary tags, contrasting global smeared stress against exact discontinuous subdomain projections ($4.1\times$ $\sigma_{yy}$ interface jump), capturing locked-in residual stresses after unloading ($\sigma_{\mathrm{vM}}^{\mathrm{res}} = 118.6\ \mathrm{MPa}$), and verifying cross-region reverse-mode AD sensitivities to $2.83\times 10^{-9}$. See [07_composite_elastoplastic_inclusion/README.md](07_composite_elastoplastic_inclusion/README.md) and [`run.py`](07_composite_elastoplastic_inclusion/run.py).

| Problem Schematic & Tagged O-Grid Mesh | Global Smeared vs Exact Discontinuous Interface Stress |
| :---: | :---: |
| ![07 Schematic](07_composite_elastoplastic_inclusion/figures/problem_schematic.png) | ![07 Discontinuous Stress](07_composite_elastoplastic_inclusion/figures/discontinuous_stress_comparison.png) |

---

## 3. Running the Examples (CPU & CUDA GPU)

All commands below are run from the repository root using the project virtual environment (`.venv/bin/python`) with headless Matplotlib (`MPLBACKEND=Agg`).

### CPU Execution (Zero GPU Contention)
```bash
JAX_PLATFORMS=cpu MPLBACKEND=Agg .venv/bin/python examples/01_cantilever_2d/run.py
JAX_PLATFORMS=cpu MPLBACKEND=Agg .venv/bin/python examples/02_plate_hole_orthotropic/run.py
JAX_PLATFORMS=cpu MPLBACKEND=Agg .venv/bin/python examples/03_cantilever_3d/run.py
JAX_PLATFORMS=cpu MPLBACKEND=Agg .venv/bin/python examples/04_hyperelastic_cook/run.py
JAX_PLATFORMS=cpu MPLBACKEND=Agg .venv/bin/python examples/05_heat_anisotropic/run.py
JAX_PLATFORMS=cpu MPLBACKEND=Agg .venv/bin/python examples/06_custom_physics_ad/run.py
JAX_PLATFORMS=cpu MPLBACKEND=Agg .venv/bin/python examples/07_composite_elastoplastic_inclusion/run.py
```

### CUDA GPU Execution (Shared-GPU VRAM Hygiene)
Disable JAX's default 75% VRAM preallocation and cap the memory fraction when running on a shared GPU (run scripts sequentially rather than in parallel on a single GPU):

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 MPLBACKEND=Agg \
  .venv/bin/python examples/01_cantilever_2d/run.py
```

### Verified Execution Timings & Peak VRAM
All six scripts execute cleanly end-to-end (solve + verification + all 4 figures at `dpi=200`) on both CPU and CUDA GPU:

| Example | CPU Wall Time | CUDA Wall Time (incl. JIT) | Peak GPU VRAM |
| :--- | :---: | :---: | :---: |
| `01_cantilever_2d` | 12.2 s | 21.9 s | 2,320 MiB |
| `02_plate_hole_orthotropic` | 16.8 s | 19.0 s | 2,320 MiB |
| `03_cantilever_3d` | 8.3 s | 10.7 s | 2,114 MiB |
| `04_hyperelastic_cook` | 23.3 s | 9.5 s | 2,327 MiB |
| `05_heat_anisotropic` | 16.4 s | 21.4 s | 2,272 MiB |
| `06_custom_physics_ad` | 7.7 s | 25.0 s | 2,308 MiB |
| `07_composite_elastoplastic_inclusion` | 17.1 s | 31.5 s | < 2,400 MiB |
