# 0004: 3D Euler–Bernoulli Beam Formulation and Heterogeneous Contact Coupling

## Context
The original `fe_jax` fiber mechanics pipeline modeled textile yarns and digital chains exclusively using 3D truss elements (3 translational DOFs per node). While trusses capture pure axial tension and compression, they have zero transverse bending stiffness ($EI_y = EI_z = 0$) and zero torsional rigidity ($GJ = 0$).

In textile forming, compaction, and rigid mold tooling (such as the `19Tow` compaction and `AngleInterlock` 3D weaving benchmarks), fibers undergo severe localized bending, cross-fiber wrapping, and out-of-plane jamming. Under a pure truss formulation:
1. Fibers lack physical bending resistance, resulting in unphysical localized kinks and zero-energy transverse modes.
2. Solver convergence requires heavy artificial damping (`damp_Newton_diag`) or high prestrain to avoid singular tangent stiffness matrices.
3. Realistic yarn cross-sectional flattening and inter-tow nesting cannot be modeled with correct energetic bending trade-offs.

Implementing 3D beam elements introduced major architectural questions: element kinematics, degree of freedom representation, formulation frame (Updated Lagrangian vs. Total Lagrangian), constitutive evaluation (Gauss quadrature vs. analytical stiffness matrix), end-to-end JIT compilation compatibility in JAX, and coupling with existing 3-DOF contact element generators.

---

## Decisions

### 1. Kinematics and Degrees of Freedom (6 DOFs per Node)
We adopt a 2-node 3D Euler–Bernoulli beam element with 6 DOFs per node in the global Cartesian frame:
$$\mathbf{u}_i = \begin{bmatrix} u_{xi} & u_{yi} & u_{zi} & \theta_{xi} & \theta_{yi} & \theta_{zi} \end{bmatrix}^T$$
- **Global Nodal Rotations:** Rather than attempting $C^1$ Hermite shape functions on global coordinate vectors $U$ (which Basix and standard FE mesh tabulations do not supply standard quadrature rules for, and which complicates inter-element boundary conditions), we treat rotations as independent nodal DOFs $(\theta_x, \theta_y, \theta_z)$.
- **Local Co-rotational Frame:** Each element tracks a local triad $(\mathbf{t}_1, \mathbf{t}_2, \mathbf{t}_3)$ representing element orientation. Rigid body translations and rotations are separated from natural deformational displacements:
  - Axial elongation: $\Delta L = L_{\text{cur}} - L_{\text{ref}}$
  - Torsional twist: $\Delta \theta_t = \theta_{t2} - \theta_{t1}$
  - Bending rotations: relative transverse end rotations evaluated against the chord triad.

### 2. Updated Lagrangian Kinematics
We choose an **Updated Lagrangian** formulation over Total Lagrangian:
- The reference configuration updates incrementally at converged equilibrium states.
- Axial strain is accumulated incrementally without drift:
  $$\epsilon_a^{n+1} = \epsilon_a^n + \frac{\Delta L}{L_n}$$
  This avoids the geometric distortion and artificial membrane locking observed in Total Lagrangian formulations undergoing large rigid rotations (e.g. cantilever roll-up $> 90^\circ$).

### 3. Dual Constitutive Pathways: Quadrature vs. Stiffness
We provide both a Gauss quadrature approach and an analytical stiffness approach:
1. **Gauss Quadrature (Default):** Evaluates local curvatures and axial strain at Gauss points across the element interval and computes internal virtual work via numerical integration. This design was chosen as the default because it directly generalizes to nonlinear moment-curvature relationships, nonlinear cross-section constitutive laws, and plasticity.
2. **Analytical Stiffness Matrix:** Evaluates the exact $12 \times 12$ linear elastic local beam stiffness matrix ($EA, EI_y, EI_z, GJ$) transformed to the global frame. This serves as an exact numerical benchmark for verification against the quadrature approach in the linear elastic limit.

### 4. Heterogeneous Element Batching & Contact Coupling
Coupled fiber-fiber and fiber-mold contact generates 2-node contact spring elements that operate strictly on 3 translational DOFs ($U=3$) with 7 material parameters, whereas structural beam elements operate on 6 DOFs ($U=6$) with 6 material parameters $[E, G, A, I_y, I_z, J]$ and 14 internal state variables:
1. **Deformed Point Extraction:** Contact search backends (Warp, Newton Warp, JAX Hash, JZTree, CuPyX) extract spatial coordinates via:
   $$\mathbf{x}_{\text{deformed}} = \mathbf{x}_{\text{ref}} + \mathbf{u}.\text{reshape}((-1, n_{\text{dofs\_per\_basis}}))[:, :3]$$
   This prevents stride mismatches when $n_{\text{dofs\_per\_basis}} = 6$.
2. **Batch Parameter Shape Dispatch:** In `src/fe_jax/linear_elasticity.py`, `linear_beam_residual` and `linear_beam_stiffness_residual` detect contact batches via `material_params.shape[-1] != 6`. Contact batches are automatically delegated to `linear_truss_residual(u_nd[:, :3], ...)`, and the resulting residual forces are zero-padded in the rotational DOFs to maintain uniform shape `(E, 2, 6)`.
3. **Zero Host-Side Callbacks:** All transformations remain pure JAX functions without host-device synchronization or runtime Python branching inside JIT kernels, preserving full XLA GPU acceleration.

### 5. Boundary Condition Specifications for Rigid Molds
For rigid tooling (e.g. the compaction pin in `19Tow`), prescribing only translational displacements $(u_x, u_y, u_z)$ leaves rigid-body torsional and bending rotational modes unconstrained. In `19Tow_beam.py`:
- Cylinder pin nodes explicitly prescribe rotational DOFs $(\theta_x, \theta_y, \theta_z) = 0.0$ (`components 3, 4, 5`), preventing unphysical spinning of the tool.
- Fiber bundle ends remain pinned at translations via `pin_fiber_ends`, naturally modeling simply supported / ball-joint fiber ends in bending.

---

## Consequences & Verification

- **Analytical Verification (Bhamidipati et al. 2024):**
  Benchmarked against Case Study 1 from *Bhamidipati, Whitcomb, & Ballard (2024), "Nonlinear Beam based Digital Chain Modeling for 3D-woven Textiles"*, AIAA SciTech 2024-1188:
  - Cantilever beam under applied end moment $M_z = 70.0\,\text{N}\cdot\text{mm}$.
  - The beam undergoes large rotations subtending a $137^\circ$ arc.
  - Final tip deflection error vs. the exact analytical nonlinear elastica circular arc is $< 0.4\%$, with zero membrane locking.
- **Benchmark Compatibility:**
  The formulation runs identically across interactive single-fiber benchmarks (`LargeLoad_Bending.py`) and coupled multi-fiber contact compaction benchmarks (`19Tow_beam.py`, `AngleInterlock_beam.py`), executing fully on GPU with active contact generation.
