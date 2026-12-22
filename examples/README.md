# `femx` Examples Gallery

A curated suite of seventeen self-contained, quantitatively verified multi-physics, adaptive-$hp$, XFEM, distributed-SPMD, and composite-micromechanics finite element gallery demonstrations plus an isolated-process single-GPU scaling benchmark suite (`11_single_gpu_scaling`, spanning small-to-moderate 3D meshes up to `823,875` `float64` DOFs on a 6 GiB laptop GPU) powered by `femx` (`0.2.0`) and `jetsci` (`float64`, CPU and CUDA GPU). *(Mesh-scale convention: `< 1M` DOFs are small-to-moderate scale; **large** meshes are on the order of tens of millions of DOFs.)* Every gallery example includes publication-quality solution and derived-field figures, analytical or multi-rank parity verification, and a reproducible single-file script. For cross-feature compatibility and mathematical foundations, see [`docs/FEATURES_AND_LIMITATIONS.md`](../docs/FEATURES_AND_LIMITATIONS.md).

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
| **08** | [Heterogeneous Materials, ML Mechanics, & Learned Bases](08_heterogeneous_ml_mechanics/README.md) ([`run.py`](08_heterogeneous_ml_mechanics/run.py)) | Halpin–Tsai steered FGM (`HeterogeneousPhysics`), `MLConstitutiveModel` (ICNN & `MockML`), `MLSolverInitializer`, & Petrov–Galerkin `MockLearnedBasis` / `BubbleMLPBasis` | $16 \times 8$ & $12 \times 4$ `Q1` quads + 1D condensed/PG spaces | PCG, Newton–Raphson + `MockMLSolverInitializer` / `MLSolverInitializer`, & `differentiable_solve(wrt="basis")` | `material_E_x`, `material_angle_deg`, `von_mises`, `strain_energy_density` | FGM AD vs FD err $1.47\times 10^{-9}$; `MockML` vs `Hyperelasticity` err $2.44\times 10^{-15}$; Newton iters `24 -> 12 (MLP) -> 4 (Surrogate)`; condensed `MockLearnedBasis` matches exact $P_2$ to $1.66\times 10^{-16}$ |
| **09** | [Composite Plasticity, Damage, & Cohesive Delamination](09_composite_damage_cohesive/README.md) ([`run.py`](09_composite_damage_cohesive/run.py)) | `ChennieMatrixDamage` (event-resolved AD), `SunChenCompositePlasticity`, `CompositeContinuumDamage`, & `CohesiveInterface` (`Bilinear`, `Exponential`, `Trapezoidal`, `MockML`) | Off-axis waisted `Q1` coupon + split bi-material & DCB meshes (`insert_cohesive_interface`) | `jax.lax.scan` AD rollout + `Problem.solve_load_steps` coupled bulk/cohesive Newton | `damage`, `matrix_damage`, `shear_damage`, `equivalent_plastic_strain`, cohesive `delta_local` & `traction_local` | Chennie event-resolved AD vs FD err $1.11\times 10^{-8}$ (vs `1.00` unsmoothed); `MockML` vs `Exponential` TSL err $3.61\times 10^{-17}$; exact Bilinear $G_{Ic} = 0.4000\ \mathrm{N/mm}$ |
| **10** | [1D-in-3D Structural Beams & Trusses](10_structural_beams_and_trusses/README.md) ([`run.py`](10_structural_beams_and_trusses/run.py)) | 3D Variational Corotational `Beam3DPhysics`, Green–Lagrange `TrussPhysics`, & `Problem.update_bcs` | 24-elem 3D cantilever, 3D crossed cable net, & 3D shallow Von Mises arch | Undamped/damped Newton–Raphson + $O(1)$-compiled `Problem.update_bcs` schedule | `bending_moment_z`, `axial_force`, `axial_strain`, `strain_energy` | $150^\circ$ elastica roll-up tip pos err $< 0.2\%$; pre-strain cable stiffening; exact Crisfield arch snap-through ($< 10^{-11}$ rel. err) |
| **11** | [Isolated-Process Single-GPU Scaling](11_single_gpu_scaling/README.md) ([`run_scaling.py`](11_single_gpu_scaling/run_scaling.py)) | 3D Halpin–Tsai `Hex8` Composite (CSR vs Matrix-Free) & 3D ML-Initialized Finite-Strain Hyperelasticity | Moderate-scale 3D up to $64^3$ `Hex8` (`823,875` DOFs) & $36^3$ ML hyperelasticity (`151,959` DOFs) | Isolated subprocesses (`--mem-fraction` / env VRAM cap), Block-Jacobi PCG & Matrix-Free Newton–PCG | Throughput, Krylov/Newton iterations, `jax_peak_vram_mib`, `nvidia_smi_used_mib`, `host_rss_mib` | `64^3` `Hex8` (`823,875` DOFs) in `3,209 MiB` VRAM (`74.7s`); `36^3` ML-init Newton `6 -> 4` iters (`86.4s -> 64.7s`) |
| **12** | [Differentiable & Machine-Learned Quadrature](12_ml_learned_quadrature/README.md) ([`run.py`](12_ml_learned_quadrature/run.py)) | `MockLearnedQuadrature`, `ParameterizedQuadrature`, & per-element `AdaptiveMLPQuadrature` with exact centroid projection (`HeterogeneousPhysics` + `LinearElasticity` patch test) | $6 \times 6$ `Q1` quads with localized high-$k$ inclusion | Direct CSR + `Problem.differentiable_solve(wrt="quadrature")` + Adam | Learned `(xi_q, w_q)` reference/physical maps, nodal error vs 16-pt Gauss | `MockLearnedQuadrature` vs Gauss err $8.88\times 10^{-16}$; AD vs FD err $4.45\times 10^{-8}$; Q1 patch test $3.32\times 10^{-18}$; `AdaptiveMLPQuadrature` beats 2×2 Gauss by `2.52x` (`1.04e-09` vs `2.63e-09`) at 4 pts/cell |
| **13** | [Bulk Mixed Grids & Top-Level JAX JIT](13_mixed_grids_and_top_level_jit/README.md) ([`run.py`](13_mixed_grids_and_top_level_jit/run.py)) | Multi-block `Mesh` (`CellBlock`/`FacetBlock`, lossless VTU I/O), `RegionPhysics`, dynamic `vertices`/BCs under `@jax.jit(Problem.solve)`, `solve_load_steps` `lax.scan`, sparse `PeriodicBC`+MPC, & JIT AMG | 2D mixed `Q2+P2` & `Q1+P1` (`QUAD+TRI`), 3D mixed `Hex8+Tet4` (`FunctionSpace.batches`) | Top-level `@jax.jit` CG + Symbolic-Numeric `amg` & `block_jacobi` | `stress` ($\sigma_{yy}$ jump), `von_mises`, shape/BC `jax.grad` | Exact `6.000000x` $\sigma_{yy}$ jump (`6.28e-13`); 3D mixed patch err `8.05e-16`; dynamic sweep `traces=1` (`1.45e-13`); shape/BC AD err $\le 6.98\times 10^{-8}$; 8-step Neo-Hookean JIT AMG scan `111.7 ms` (`7.34e-17`) |
| **14** | [Non-Conforming $hp$-AMR & Bound-Preserving State Projection](14_hp_amr_and_state_projection/README.md) ([`run.py`](14_hp_amr_and_state_projection/run.py)) | Hill 1948 `OrthotropicPlasticity`, `AdaptiveMesh` ($h$-refine, $p$-enrich, sibling $h$-coarsening), `kelly_error_estimator`, `zz_error_estimator`, `estimate_hp_smoothness`, `transfer_state`, & 2-rank `DistributedAdaptiveProblem` | Perforated Ti-6Al-4V aerospace quarter-lug (`Q1`/`Q2` non-conforming $hp$ forest with hanging MPCs) | Direct CSR Newton–Raphson & 2-rank `GMRES + RAS` (`InProcessCommGroup`) | `von_mises`, `equivalent_plastic_strain`, Kelly/ZZ/$hp$-smoothness indicators | Strict $0 \le \tilde{\bar{\varepsilon}}^p \le \bar{\varepsilon}^p_{\max}$ & $|\operatorname{tr}(\boldsymbol{\varepsilon}^p)| < 10^{-15}$; 2-rank state projection diff $< 10^{-12}$ & nonlinear equilibrium parity $< 10^{-8}$ |
| **15** | [Unfitted XFEM Interfaces, Incremental Reuse, & Subdomain AD](15_xfem_interfaces_and_incremental_reuse/README.md) ([`run.py`](15_xfem_interfaces_and_incremental_reuse/run.py)) | `SphereLevelSet` / `AnalyticalLevelSet` (`RidgeEnrichment` + `BimaterialPhysics`), `NitscheInterfaceContribution`, `CrackLevelSet` (`Heaviside` + `CrackTipBranchEnrichment`), `IncrementalProblem`, & 2-rank `from_subdomain` AD | Unfitted Cartesian `Q1` grids (`8x8`..`10x6`) & negotiated 2-rank subdomains | Direct CSR, Block-Jacobi PCG, & 2-rank `GMRES + RAS` + `differentiable_solve(gather=True)` | `von_mises`, `ReuseStats.cache_hit_ratio`, SPMD $\partial\mathcal{J}/\partial(E,\nu)$ | Mode-I LEFM `23.4x` $L^2$ error drop; `95.0%` (`57/60`) incremental element reuse (`7.30e-15` 2-rank err); `from_subdomain` AD parity `1.56e-13` |
| **16** | [Evolving Cohesive XFEM Cracks in 2D & 3D](16_evolving_cohesive_xfem_cracks/README.md) ([`run.py`](16_evolving_cohesive_xfem_cracks/run.py)) | `EvolvingCrack2D` & `EvolvingCrack3D`, `CohesiveHeavisideEnrichment`, `XFEMCohesiveContribution(BilinearCohesiveLaw)`, `EvolvingCohesiveCrackProblem`, & 2-rank `DistributedEvolvingCohesiveCrackProblem` | 2D edge-notched / mixed-mode coupons & 3D edge-cracked `Hex8` block | Damped Newton–Raphson + 2-rank distributed Krylov/Schwarz | `von_mises`, `CrackFrontMetrics`, cohesive opening & damage, active $|\Gamma_c|$ | Strict stationarity below $\delta_{\mathrm{crit}}$, multi-element 2D coplanar/kinking & 3D front propagation above $\delta_{\mathrm{crit}}$, 2-rank cross-rank parity $\le 10^{-7}$ |
| **17** | [PMC Microscale Discrete Cohesive XFEM & Raghava Plasticity](17_pmc_microscale_discrete_damage_plasticity/README.md) ([`run.py`](17_pmc_microscale_discrete_damage_plasticity/run.py)) | Carbon/epoxy RVE (`LinearElasticity` fiber + `TsaiWuPlasticity.polymer_raghava` matrix via `RegionPhysics`) + `EvolvingCrack2D` & `BilinearCohesiveLaw` + `transfer_xfem_state` | `[0, 10 um]^2` single-fiber O-grid RVE ($R_f=3.78\,\mu\mathrm{m}$, $V_f \approx 0.44$) | Damped Newton–Raphson (`GMRES + block_jacobi`) across multi-step transverse strain | Homogenized $\bar{\sigma}_{xx}$, `stress`, `equivalent_plastic_strain`, cohesive jump `[[u_x]]`, energy budget | Reaction vs homogenized $\bar{\sigma}_{xx}$ err $< 10^{-8}$; discrete multi-element crack growth + wake stress relief; projected $\bar{\varepsilon}^p \ge 0$ |
| **18** | [PMC Microscale Continuum vs. Discrete Head-to-Head Comparison](18_pmc_microscale_continuum_vs_discrete_comparison/README.md) ([`run.py`](18_pmc_microscale_continuum_vs_discrete_comparison/run.py)) | Matched carbon/epoxy RVE with crack-band-calibrated `ChennieMatrixDamage` ($g_f = G_c / h_b$) compared quantitatively against Example 17's discrete cohesive XFEM model | Matched `[0, 10 um]^2` single-fiber O-grid RVE ($R_f=3.78\,\mu\mathrm{m}$, $V_f \approx 0.44$) | Damped Newton–Raphson continuation ($\bar{\varepsilon}_{xx} \in [0, 3\%]$) | Homogenized $\bar{\sigma}_{xx}(\bar{\varepsilon}_{xx})$, `damage`, energy partition ($\Psi_e, \mathcal{D}_p, \mathcal{D}_{\mathrm{frac}}$), equatorial $u_x(x)$ | Initial transverse modulus $\bar{E}_T$ match `< 0.5%`; quantitative comparison of peak strength, post-peak softening, sharp jump vs smeared band width $h_b$, and DOF/solver cost |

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

### 08 — Heterogeneous Materials, Machine-Learned Mechanics, & Learned Bases
Maps curvilinear steered carbon/epoxy fibers via `halpin_tsai_orthotropic` and `HeterogeneousPhysics` (reverse-mode AD vs central FD error $1.47\times 10^{-9}$), compares `MockMLConstitutiveModel` ($2.44\times 10^{-15}$ error) and zero-reference-stress ICNN `init_strain_energy_mlp` while cutting finite-strain Newton iterations from `24` down to `12` (`MLSolverInitializer`) and `4` (`MockMLSolverInitializer`), and recovers exact $P_2$ accuracy ($1.66\times 10^{-16}$ match) on a coarse $P_1$ mesh via statically condensed `MockLearnedBasis`. See [08_heterogeneous_ml_mechanics/README.md](08_heterogeneous_ml_mechanics/README.md) and [`run.py`](08_heterogeneous_ml_mechanics/run.py).

| Halpin–Tsai Steered-Fiber Composite Plate | ML Constitutive Models & Solver Initializers |
| :---: | :---: |
| ![08 Halpin-Tsai FGM](08_heterogeneous_ml_mechanics/figures/halpin_tsai_fgm_plate.png) | ![08 ML Constitutive & Initializer](08_heterogeneous_ml_mechanics/figures/ml_constitutive_and_initializer.png) |

---

### 09 — Composite Plasticity, Continuum Damage, & Cohesive Zone Delamination
Demonstrates `ChennieMatrixDamage` quadratic crossing-time event resolution (restoring multi-step `jax.lax.scan` AD accuracy to $1.11\times 10^{-8}$ where unsmoothed onset switching yields zero sensitivity), compares $35^\circ$ off-axis `SunChenCompositePlasticity` and Hashin/MLT `CompositeContinuumDamage`, and benchmarks `BilinearCohesiveLaw` ($G_{Ic} = 0.4000\ \mathrm{N/mm}$), `ExponentialCohesiveLaw`, `TrapezoidalCohesiveLaw`, and `MockMLTractionSeparationLaw` ($3.61\times 10^{-17}$ match) alongside DCB delamination. See [09_composite_damage_cohesive/README.md](09_composite_damage_cohesive/README.md) and [`run.py`](09_composite_damage_cohesive/run.py).

| Chennie Event-Resolved Continuum Damage AD | Cohesive Zone Delamination & DCB Peeling |
| :---: | :---: |
| ![09 Chennie AD](09_composite_damage_cohesive/figures/chennie_event_resolved_ad.png) | ![09 Cohesive Delamination](09_composite_damage_cohesive/figures/cohesive_zone_delamination.png) |

---

### 10 — 1D-in-3D Structural Mechanics: Corotational Beams & Nonlinear Trusses
Bends a 3D variational corotational cantilever beam (`Beam3DPhysics`) into a $150^\circ$ circular elastica arc ($< 0.2\%$ tip position error), demonstrates pre-strain geometric stiffening in a 3D Green–Lagrange `TrussPhysics` cable net, and steps a 3D shallow Von Mises arch through snap-through via `Problem.update_bcs(...)` matching Crisfield's analytical cubic equilibrium curve to $< 10^{-11}$. See [10_structural_beams_and_trusses/README.md](10_structural_beams_and_trusses/README.md) and [`run.py`](10_structural_beams_and_trusses/run.py).

| $150^\circ$ Corotational Cantilever Elastica | 3D Nonlinear Truss Cable Net & Arch Snap-Through |
| :---: | :---: |
| ![10 Elastica](10_structural_beams_and_trusses/figures/corotational_elastica_rollup.png) | ![10 Nonlinear Truss](10_structural_beams_and_trusses/figures/nonlinear_truss_network.png) |

---

### 11 — Isolated-Process Single-GPU Scaling Suite (Small-to-Moderate 3D Meshes on 6 GiB VRAM)
Executes sequential isolated-subprocess scaling benchmarks (releasing 100% of GPU VRAM between runs and honoring `XLA_PYTHON_CLIENT_MEM_FRACTION` / `--mem-fraction`) across moderate-scale 3D Halpin–Tsai `Hex8` elasticity (`operator="csr"` up to $40^3$ / `206,763` DOFs vs memory-lean `operator="matrix_free"` up to $64^3$ / `823,875` DOFs at `3,209 MiB` VRAM on a 6 GiB laptop GPU) and 3D ML-initialized finite-strain hyperelasticity up to $36^3$ (`151,959` DOFs, `6 -> 4` Newton iterations). Note that `< 1M` DOFs represents small-to-moderate mesh scale (whereas **large** meshes in `femx` refer to tens of millions of DOFs on datacenter GPUs). See [11_single_gpu_scaling/README.md](11_single_gpu_scaling/README.md) and [`run_scaling.py`](11_single_gpu_scaling/run_scaling.py).

![11 Single-GPU Scaling Summary](11_single_gpu_scaling/figures/scaling_summary.png)

---

### 12 — Differentiable & Machine-Learned Quadrature (Mock-Up, Shared, & Element-Adaptive)
Wraps known Gauss–Legendre rules in `MockLearnedQuadrature` (`max |u_mock - u_gauss| = 8.88e-16`, AD vs FD `4.45e-08`), trains a shared 4-point `ParameterizedQuadrature` (`303.1x` MSE reduction), and trains a feature-conditioned per-element `AdaptiveMLPQuadrature` with exact convex centroid projection (Q1 constant-strain patch test `3.32e-18`, outperforming 2×2 Gauss by `2.52x` at the same 4 pts/cell budget). See [12_ml_learned_quadrature/README.md](12_ml_learned_quadrature/README.md) and [`run.py`](12_ml_learned_quadrature/run.py).

| Training Convergence & Shared Reference Rule | Per-Element Adaptive MLP Points & Reference Field |
| :---: | :---: |
| ![12 Shared & Training Convergence](12_ml_learned_quadrature/figures/shared_and_training_convergence.png) | ![12 Adaptive MLP Quadrature](12_ml_learned_quadrature/figures/adaptive_mlp_quadrature.png) |

---

### 13 — Bulk Mixed-Element Grids & End-to-End Top-Level JAX JIT Compilation
Demonstrates bulk 2D (`Q2 Quad + P2 Tri`) and 3D (`Hex8 + Tet4`) mixed-element meshes with same-shape `ElementBatch` compilation and lossless multi-block VTU round-trip (exact `6.000000x` bi-material $\sigma_{yy}$ jump to `6.28e-13`; 3D mixed patch $L^2$ error `8.05e-16`), direct `@jax.jit(Problem.solve)` over dynamic traced `vertices`, `dirichlet_values`, and `neumann_values` (`traces=1`, shape/BC reverse-mode AD error $\le 6.98\times 10^{-8}$), single-trace `jax.lax.scan` `Problem.solve_load_steps()` for 8-step finite-strain Neo-Hookean continuation with Symbolic-Numeric JIT AMG (`111.7 ms` steady GPU scan), and pure-JAX sparse `PeriodicBC + MultiPointConstraint` constrained RVE solves. See [13_mixed_grids_and_top_level_jit/README.md](13_mixed_grids_and_top_level_jit/README.md) and [`run.py`](13_mixed_grids_and_top_level_jit/run.py).

| 2D (`Q2+P2`) & 3D (`Hex8+Tet4`) Mixed-Grid Fields & Batching | Top-Level JIT Dynamic Sweep, Shape AD, Load-Step Scan, & Constrained RVE |
| :---: | :---: |
| ![13 Mixed-Grid 2D and 3D Fields](13_mixed_grids_and_top_level_jit/figures/mixed_grid_2d_3d_fields.png) | ![13 Top-Level JIT Workflows](13_mixed_grids_and_top_level_jit/figures/top_level_jit_workflows.png) |

---

### 14 — Non-Conforming $hp$-AMR, Error Estimators, & Bound-Preserving State Projection
Adapts a perforated Ti-6Al-4V aerospace attachment lug modeled with Hill 1948 `OrthotropicPlasticity` across $h$-refinement, $p$-enrichment ($Q_1 \to Q_2$), and sibling $h$-coarsening cycles driven by `kelly_error_estimator`, `zz_error_estimator`, and Legendre `estimate_hp_smoothness`. Enforces hanging-node continuity ($\mathbf{u} = \mathbf{C}\mathbf{u}_r + \mathbf{g}$), guarantees $0 \le \tilde{\bar{\varepsilon}}^p \le \bar{\varepsilon}^p_{\max}$ and $\operatorname{tr}(\boldsymbol{\varepsilon}^p) = 0$ via `transfer_state`, and verifies `< 10^{-12}` state-projection and `< 10^{-8}` nonlinear equilibrium parity against 2-rank `DistributedAdaptiveProblem`. See [14_hp_amr_and_state_projection/README.md](14_hp_amr_and_state_projection/README.md) and [`run.py`](14_hp_amr_and_state_projection/run.py).

| Kelly / ZZ Estimators & Non-Conforming $hp$-Lug Meshes | Bound-Preserving Plastic Strain Projection & 2-Rank Parity |
| :---: | :---: |
| ![14 hp-AMR Lug Meshes](14_hp_amr_and_state_projection/figures/hp_amr_lug_meshes_and_estimators.png) | ![14 State Projection & Parity](14_hp_amr_and_state_projection/figures/state_projection_bounds_and_distributed_parity.png) |

---

### 15 — Unfitted XFEM Interfaces, Stationary LEFM Fracture, Incremental Reuse, & Subdomain AD
Benchmarks Moës `RidgeEnrichment` + `BimaterialPhysics` (`SphereLevelSet` and curved `AnalyticalLevelSet`), `NitscheInterfaceContribution`, and stationary Mode-I Westergaard `CrackTipBranchEnrichment` (`23.4x` $L^2$ error reduction), demonstrates `95.0%` uncut element & preconditioner reuse across localized XFEM updates (`IncrementalProblem` & `DistributedIncrementalProblem`), and verifies pre-decomposed 2-rank `negotiate_subdomain_mesh` + `DistributedProblem.from_subdomain` (`GMRES + RAS`) forward and `differentiable_solve(gather=True)` `jax.grad` sensitivities to `1.56e-13`. See [15_xfem_interfaces_and_incremental_reuse/README.md](15_xfem_interfaces_and_incremental_reuse/README.md) and [`run.py`](15_xfem_interfaces_and_incremental_reuse/run.py).

| Unfitted Rosette Inclusion, Mode-I LEFM Crack, & Accuracy | Incremental Reuse Telemetry & 2-Rank Subdomain AD Parity |
| :---: | :---: |
| ![15 XFEM Benchmarks](15_xfem_interfaces_and_incremental_reuse/figures/xfem_interfaces_and_lefm_benchmarks.png) | ![15 Incremental & Subdomain AD](15_xfem_interfaces_and_incremental_reuse/figures/incremental_reuse_and_distributed_subdomain_ad.png) |

---

### 16 — Evolving Cohesive XFEM Cracks in 2D & 3D (Single-Process & Distributed Parity)
Propagates unfitted cohesive cracks in 2D (`EvolvingCrack2D`, both coplanar Mode-I and mixed-mode max-hoop-stress kinking) and 3D (`EvolvingCrack3D`) using `CohesiveHeavisideEnrichment` ($\psi(\mathbf{x}_I) < 0$ zero-tip-jump closure) and `XFEMCohesiveContribution(BilinearCohesiveLaw)`, verifying strict stationarity below $\delta_{\mathrm{crit}}$, cohesive history retention on pre-existing faces, virgin initialization on newly extended segments, and 2-rank `DistributedEvolvingCohesiveCrackProblem` cross-rank parity. See [16_evolving_cohesive_xfem_cracks/README.md](16_evolving_cohesive_xfem_cracks/README.md) and [`run.py`](16_evolving_cohesive_xfem_cracks/run.py).

| 2D Cohesive Crack Propagation, Kinking, & 2-Rank Parity | 3D Planar Cohesive Crack-Front Evolution |
| :---: | :---: |
| ![16 2D Cohesive XFEM](16_evolving_cohesive_xfem_cracks/figures/cohesive_xfem_2d_propagation_and_parity.png) | ![16 3D Cohesive XFEM](16_evolving_cohesive_xfem_cracks/figures/cohesive_xfem_3d_front_evolution.png) |

---

### 17 — PMC Microscale Discrete Cohesive XFEM Damage & Raghava Matrix Plasticity
Simulates transverse tensile failure of a `[0, 10 um]^2` unidirectional carbon/epoxy single-fiber RVE ($R_f = 3.78\,\mu\mathrm{m}$, $V_f \approx 0.44$, stiffness contrast $E_f / E_m \approx 65.7$) coupling elastic carbon fiber (`LinearElasticity`) with pressure-sensitive Raghava epoxy plasticity (`TsaiWuPlasticity.polymer_raghava`) via `RegionPhysics` and a propagating discrete matrix micro-crack (`EvolvingCrack2D` + `BilinearCohesiveLaw`, $G_{Ic} = 5.0\,\mathrm{J/m^2}$) with `transfer_xfem_state` plastic history projection. See [17_pmc_microscale_discrete_damage_plasticity/README.md](17_pmc_microscale_discrete_damage_plasticity/README.md) and [`run.py`](17_pmc_microscale_discrete_damage_plasticity/run.py).

| PMC RVE Schematic, Homogenized $\bar{\sigma}_{xx}$, & Crack Growth | Post-Peak Wake Stress Relief, Projected $\bar{\varepsilon}^p$, & Energy Partition |
| :---: | :---: |
| ![17 PMC Discrete Curve](17_pmc_microscale_discrete_damage_plasticity/figures/pmc_discrete_rve_schematic_and_curve.png) | ![17 PMC Discrete Fields](17_pmc_microscale_discrete_damage_plasticity/figures/pmc_discrete_fields_and_energies.png) |

---

### 18 — PMC Microscale Continuum Damage-Plasticity vs. Discrete Cohesive XFEM Comparison
Performs a self-contained head-to-head comparison on the exact matched carbon/epoxy RVE between Bažant crack-band-calibrated `ChennieMatrixDamage` ($g_f = G_c / h_b$) and Example 17's discrete cohesive XFEM + Raghava plasticity model—verifying `< 0.5%` agreement in initial homogenized transverse modulus $\bar{E}_T$ while contrasting peak transverse strength, post-peak softening, sharp displacement jump `[[u_x]]` vs. finite-width continuum damage band $d(\mathbf{x})$, energy budgets, and solver cost. See [18_pmc_microscale_continuum_vs_discrete_comparison/README.md](18_pmc_microscale_continuum_vs_discrete_comparison/README.md) and [`run.py`](18_pmc_microscale_continuum_vs_discrete_comparison/run.py).

| Direct Quantitative Discrete vs. Continuum Comparison | Continuum Damage Band, Deformed RVE, & Equatorial Stress |
| :---: | :---: |
| ![18 PMC Head-to-Head Comparison](18_pmc_microscale_continuum_vs_discrete_comparison/figures/pmc_discrete_vs_continuum_comparison.png) | ![18 PMC Continuum Fields](18_pmc_microscale_continuum_vs_discrete_comparison/figures/pmc_continuum_damage_plasticity_fields.png) |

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
JAX_PLATFORMS=cpu MPLBACKEND=Agg .venv/bin/python examples/08_heterogeneous_ml_mechanics/run.py
JAX_PLATFORMS=cpu MPLBACKEND=Agg .venv/bin/python examples/09_composite_damage_cohesive/run.py
JAX_PLATFORMS=cpu MPLBACKEND=Agg .venv/bin/python examples/10_structural_beams_and_trusses/run.py
JAX_PLATFORMS=cpu MPLBACKEND=Agg .venv/bin/python examples/11_single_gpu_scaling/run_scaling.py --quick
JAX_PLATFORMS=cpu MPLBACKEND=Agg .venv/bin/python examples/12_ml_learned_quadrature/run.py
JAX_PLATFORMS=cpu MPLBACKEND=Agg .venv/bin/python examples/13_mixed_grids_and_top_level_jit/run.py
JAX_PLATFORMS=cpu MPLBACKEND=Agg .venv/bin/python examples/14_hp_amr_and_state_projection/run.py
JAX_PLATFORMS=cpu MPLBACKEND=Agg .venv/bin/python examples/15_xfem_interfaces_and_incremental_reuse/run.py
JAX_PLATFORMS=cpu MPLBACKEND=Agg .venv/bin/python examples/16_evolving_cohesive_xfem_cracks/run.py
JAX_PLATFORMS=cpu MPLBACKEND=Agg .venv/bin/python examples/17_pmc_microscale_discrete_damage_plasticity/run.py
JAX_PLATFORMS=cpu MPLBACKEND=Agg .venv/bin/python examples/18_pmc_microscale_continuum_vs_discrete_comparison/run.py
```

### CUDA GPU Execution (Shared-GPU VRAM Hygiene)
Disable JAX's default 75% VRAM preallocation and cap the memory fraction when running on a shared GPU (run scripts sequentially rather than in parallel on a single GPU):

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 MPLBACKEND=Agg \
  .venv/bin/python examples/01_cantilever_2d/run.py
```

### Verified Execution Timings & Peak VRAM
All gallery scripts execute cleanly end-to-end (solve + verification + publication-grade figures at `dpi >= 200`) on both CPU (`JAX_PLATFORMS=cpu`) and CUDA GPU:

| Example | CPU Wall Time | CUDA Wall Time (incl. cold PTX JIT) | Peak GPU VRAM |
| :--- | :---: | :---: | :---: |
| `01_cantilever_2d` | 12.2 s | 21.9 s | 2,320 MiB |
| `02_plate_hole_orthotropic` | 16.8 s | 19.0 s | 2,320 MiB |
| `03_cantilever_3d` | 8.3 s | 10.7 s | 2,114 MiB |
| `04_hyperelastic_cook` | 23.3 s | 9.5 s | 2,327 MiB |
| `05_heat_anisotropic` | 16.4 s | 21.4 s | 2,272 MiB |
| `06_custom_physics_ad` | 7.7 s | 25.0 s | 2,308 MiB |
| `07_composite_elastoplastic_inclusion` | 17.1 s | 31.5 s | < 2,400 MiB |
| `08_heterogeneous_ml_mechanics` | — | 60.0 s | <= 45% VRAM cap |
| `09_composite_damage_cohesive` | — | 88.7 s | <= 45% VRAM cap |
| `10_structural_beams_and_trusses` | — | < 10 s | <= 45% VRAM cap |
| `14_hp_amr_and_state_projection` | ~52 s | ~238 s | <= 20% VRAM cap |
| `15_xfem_interfaces_and_incremental_reuse` | ~38 s | ~162–258 s | <= 20% VRAM cap |
| `16_evolving_cohesive_xfem_cracks` | — | ~210 s | <= 20% VRAM cap |
| `17_pmc_microscale_discrete_damage_plasticity` | ~58 s | ~170 s | <= 20% VRAM cap |
| `18_pmc_microscale_continuum_vs_discrete_comparison` | ~16 s | 23.3 s | <= 20% VRAM cap |
