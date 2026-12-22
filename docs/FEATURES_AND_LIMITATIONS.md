# `femx` Features, Mathematical Formulations, Engineering Guide, & Combination Limitations

`femx` is a GPU-accelerated, differentiable multi-physics Finite Element Analysis (FEA) library written from first principles in Python and JAX (`float64` precision by default), delegating all linear solvers, nonlinear solvers, preconditioners, and CUDA-aware MPI/PETSc communication to [`jetsci`](https://github.com/AFRL-RY/jetsci).

This document serves two complementary audiences simultaneously:
1. **Applied Mathematicians & Computational Mechanicians** seeking exact variational weak forms, trial/test Sobolev and Partition-of-Unity (PU) spaces, non-conforming $hp$ constraint prolongation, bound-preserving quadrature-state projection theory, Implicit Function Theorem (IFT) adjoint limits, conditioning guards, and ellipticity/convergence behavior.
2. **Mechanical, Materials, & Aerospace Engineers** seeking physical constitutive capabilities, realistic parameter scaling, cohesive process-zone and crack-band mesh sizing rules, discrete XFEM vs. continuum damage-plasticity trade-offs for polymer matrix composites (PMCs), 2D plane-state compatibility, nonlinear continuation tuning, and an honest **Feature-Combination Compatibility Matrix**.

Related architectural and theoretical references:
- [`docs/theory.md`](theory.md) — Core indexing conventions, element assembly contractions, constraint reduction, and derived-quantity projections.
- [`docs/ARCHITECTURE_AND_ASSESSMENT.md`](ARCHITECTURE_AND_ASSESSMENT.md) — System architecture, strict `jetsci` solver boundary, memory-lean matrix-free operators, and single-GPU scaling benchmarks.
- [`docs/DISTRIBUTED_DOMAIN_DECOMPOSITION.md`](DISTRIBUTED_DOMAIN_DECOMPOSITION.md) — Multi-rank SPMD domain decomposition, collective `@jax.jit` lockstep, distributed $hp$-AMR/XFEM, and SPMD automatic differentiation.

---

## 1. Dual-Lens Foundations: Variational Mathematics & Physical Mechanics

### 1.1 Mathematical Formulation & Numerical Intuition (Applied Mathematics Lens)

#### 1.1.1 Parameterized History-Dependent Variational Weak Form
Let $\Omega \subset \mathbb{R}^D$ ($D \in \{1, 2, 3\}$) be a bounded Lipschitz domain (or an embedded $P$-dimensional manifold with $1 \le P \le D$) partitioned into an active mesh $\mathcal{T}_h$ of elements $K \in \mathcal{T}_h$, with Dirichlet boundary $\Gamma_D$, Neumann boundary $\Gamma_N$, optional internal material/jump interface $\Gamma_I$, and optional cohesive fracture surface $\Gamma_c$.

Given model/geometric parameters $\boldsymbol{\theta}$ and committed quadrature-point internal state variables $\mathbf{s}_{\text{old}}$ (such as plastic strain tensors, isotropic hardening accumulators, continuum damage thresholds, or cohesive separation maxima), `femx` seeks a trial state $\mathbf{u}_h \in \mathcal{V}_{h, g_D}$ such that for all admissible test functions $\mathbf{v}_h \in \mathcal{W}_{h, 0}$:

$$
\mathcal{R}(\mathbf{u}_h; \boldsymbol{\theta}, \mathbf{s}_{\text{old}})[\mathbf{v}_h]
\;=\;
\mathcal{R}_{\text{bulk}}(\mathbf{u}_h; \boldsymbol{\theta}, \mathbf{s}_{\text{old}})[\mathbf{v}_h]
+ \mathcal{R}_{\Gamma_I}(\mathbf{u}_h; \boldsymbol{\theta})[\mathbf{v}_h]
+ \mathcal{R}_{\Gamma_c}(\mathbf{u}_h; \boldsymbol{\theta}, \mathbf{s}_{\text{coh,old}})[\mathbf{v}_h]
- \mathcal{F}_{\text{ext}}(\boldsymbol{\theta})[\mathbf{v}_h]
\;=\; 0.
$$

Each bulk `PhysicsModel` defines the local quadrature constitutive map $(\mathbf{r}_u, \mathbf{r}_{\nabla u}, \mathbf{s}_{\text{new}}) = \text{constitutive\_update}(\mathbf{u}_q, \nabla\mathbf{u}_q, \mathbf{x}_q, \mathbf{s}_{\text{old}}, \boldsymbol{\theta})$ (reducing to stateless `residual_integrand` when `is_stateful == False`), yielding:

$$
\mathcal{R}_{\text{bulk}}(\mathbf{u}_h; \boldsymbol{\theta}, \mathbf{s}_{\text{old}})[\mathbf{v}_h]
= \sum_{K \in \mathcal{T}_h} \int_K \Big( \nabla \mathbf{v}_h : \mathbf{r}_{\nabla u}(\mathbf{u}_h, \nabla\mathbf{u}_h, \mathbf{x}; \mathbf{s}_{\text{old}}, \boldsymbol{\theta}) + \mathbf{v}_h \cdot \mathbf{r}_u(\mathbf{u}_h, \nabla\mathbf{u}_h, \mathbf{x}; \mathbf{s}_{\text{old}}, \boldsymbol{\theta}) \Big)\, d\Omega,
$$

$$
\mathcal{F}_{\text{ext}}(\boldsymbol{\theta})[\mathbf{v}_h]
= \sum_{K \in \mathcal{T}_h} \int_K \mathbf{v}_h \cdot \mathbf{b}(\mathbf{x}; \boldsymbol{\theta})\, d\Omega
+ \sum_{F \subset \Gamma_N} \int_F \mathbf{v}_h \cdot \bar{\mathbf{t}}(\mathbf{x}; \boldsymbol{\theta})\, d\Gamma.
$$

Standard Bubnov–Galerkin discretizations set $\mathcal{W}_h = \mathcal{V}_h$. When machine-learned or enriched `TrialBasis` spaces (`BubbleMLPBasis`, `PartitionOfUnityMLPBasis`, `CustomTrialBasis`) are paired with `HierarchicalTestBasis` on `FunctionSpace`, $\mathcal{W}_h \neq \mathcal{V}_h$ forms a Petrov–Galerkin system; when `condense_interior=True`, interior bubble DOFs $\mathbf{u}_I$ are eliminated element-by-element via exact batched Schur static condensation ($\mathbf{K}_{\text{cond}} = \mathbf{K}_{BB} - \mathbf{K}_{BI}\mathbf{K}_{II}^{-1}\mathbf{K}_{IB}$ using `jetsci.jax_linear.solve_batched_direct`) prior to global CSR scatter.

#### 1.1.2 Broken $hp$ Spaces & Hanging-Node Constraint Prolongation
On non-conforming $h$-refined, $p$-heterogeneous, or hybrid (`TRIANGLE+QUAD`, `TETRAHEDRON+HEXAHEDRON`) meshes (`AdaptiveMesh`, `Mesh.with_cell_degrees`), element-wise polynomial spaces ($p_K \ge 1$ using Gauss–Lobatto tensor-product nodes on intervals/quads/hexes and warp-and-blend / Proriol–Koornwinder–Dubiner modal conditioning on simplices) initially define a broken space:

$$
\mathcal{V}_h^{\text{broken}} = \prod_{K \in \mathcal{T}_h} \big[\mathcal{P}_{p_K}(\hat{K}) \circ F_K^{-1}\big]^U \not\subset [H^1(\Omega)]^U.
$$

To recover exact $C^0(\bar{\Omega}) \subset H^1(\Omega)$ conformity across hanging vertices, split edges, split 3D faces (including conforming 3D `HEXAHEDRON` quad faces shared with two `TETRAHEDRON` triangle faces), and adjacent elements of unequal degree $(p_1 \neq p_2)$, `build_hp_constraints` (`src/femx/fem/hanging.py`) enforces:
1. **Minimum-Degree Rule with Sub-Entity Dominance**: On every root edge $E$ and 3D root face $F$, the effective trace degree is $p_{\text{eff}}(E) = \min_{K' \supset E'} p_{K'}$ over all incident cells and refined descendant sub-entities $E' \subset E$.
2. **Hierarchical Bubble Restriction ($p_c > p_{\text{eff}}$)**: If a coarse master entity has polynomial degree $p_c > p_{\text{eff}}$, its hierarchical modal trace components of degree $> p_{\text{eff}}$ are constrained to zero via complete-pivoting RREF elimination of interior entity nodes.
3. **Exact Isoparametric Master-to-Slave Interpolation**: Every slave node $\mathbf{x}_s$ on a refined child edge/face is inverted into the root master entity's reference domain $\boldsymbol{\xi}_s = F_{\text{master}}^{-1}(\mathbf{x}_s)$ and constrained to $u_s = \sum_{m} \varphi_m^{(p_c)}(\boldsymbol{\xi}_s)\, u_m$.

Combined with user `PeriodicBC` and `MultiPointConstraint` declarations, chained slave dependencies ($u_s = \sum_m c_{sm} u_m + g_s$) are resolved via Gaussian substitution in `float64` into the affine prolongation map:

$$
\mathbf{u} = \mathbf{C}\,\mathbf{u}_r + \mathbf{g}
\quad\Longleftrightarrow\quad
\mathbf{C}^\top \mathcal{R}(\mathbf{C}\,\mathbf{u}_r + \mathbf{g}; \boldsymbol{\theta}, \mathbf{s}_{\text{old}}) = \mathbf{0},
\qquad
\mathbf{K}_r = \mathbf{C}^\top \mathbf{K}\,\mathbf{C},
$$

(denoted $\mathbf{u} = \mathbf{T}\hat{\mathbf{u}} + \mathbf{g}$ in `ConstraintSystem` / `ConstraintReductionPlan` / `DistributedConstraintPlan`). Static `int32` gather/scatter index maps execute $\mathbf{C}^\top \mathbf{K} \mathbf{C}$ 100% on GPU inside `@jax.jit` and `jax.grad` with zero host SciPy transfers.

#### 1.1.3 Shifted Partition-of-Unity XFEM Spaces & Conditioning Guards
Given one or more signed-distance level sets $\phi(\mathbf{x})$ (and crack-front signed distance $\psi(\mathbf{x})$ with open crack $\Gamma_c = \{\mathbf{x} \in \Omega : \phi(\mathbf{x}) = 0,\; \psi(\mathbf{x}) \le 0\}$), `XFEMSpace` augments the standard nodal basis $\{N_I(\mathbf{x})\}$ on selected nodes $\mathcal{I}_{\text{enr}}$ with Kronecker-shifted Partition-of-Unity (PU) modes:

$$
\mathbf{u}_h(\mathbf{x})
= \sum_{I \in \mathcal{I}_{\text{std}}} N_I(\mathbf{x})\,\mathbf{u}_I
+ \sum_{k=1}^{n_{\text{enr}}} \sum_{I \in \mathcal{I}_k} \sum_{m=0}^{M_k - 1} N_I(\mathbf{x})\Big(\Psi_{k,m}(\mathbf{x}) - \Psi_{k,m}(\mathbf{x}_I)\Big)\,\mathbf{a}_{I,k,m}.
$$

Kronecker shifting guarantees $\mathbf{u}_h(\mathbf{x}_J) = \mathbf{u}_J$ at every mesh node $\mathbf{x}_J$ and localizes enrichment support strictly to cut/tip patches:
- **Strong Discontinuity (`HeavisideEnrichment`)**: $\Psi_H(\mathbf{x}) - \Psi_H(\mathbf{x}_I) = \frac{1}{2}\big(H(\phi(\mathbf{x})) - H(\phi(\mathbf{x}_I))\big)$ where $H(z) = +1$ for $z \ge 0$ and $-1$ for $z < 0$. Because $\llbracket \Psi_H \rrbracket_{\Gamma} = \frac{1}{2}(1 - (-1)) = +1$, the enriched nodal vector $\mathbf{a}_I$ directly equals the physical displacement jump $\llbracket \mathbf{u}_h \rrbracket(\mathbf{x}_I)$ on $\Gamma$.
- **Cohesive Crack-Front Closure (`CohesiveHeavisideEnrichment`)**: Following Moës & Belytschko (2002), candidate nodes in `CUT` and `TIP` elements are enriched **if and only if** $\psi(\mathbf{x}_I) < -\text{snap\_tol}\cdot h_I$. All nodes on or ahead of the crack front ($\psi(\mathbf{x}_I) \ge -\text{snap\_tol}\cdot h_I$) remain unenriched, enforcing exact $C^0$ continuity ahead of the front and smooth cohesive closure $\llbracket \mathbf{u}_h \rrbracket \to \mathbf{0}$ as $\psi \to 0^-$ without singular tip branch functions.
- **Weak Bimaterial Kink (`RidgeEnrichment`)**: Default `mode="moes"` constructs the Moës modified abs-enrichment from degree-1 corner Lagrange functions $\varphi_a^{(1)}(\boldsymbol{\xi}) \ge 0$:
  $$\chi_e(\boldsymbol{\xi}) = \sum_{a=0}^{N_V - 1} |\phi(\mathbf{x}_{e,a})|\,\varphi_a^{(1)}(\boldsymbol{\xi}) - \left|\sum_{a=0}^{N_V - 1} \phi(\mathbf{x}_{e,a})\,\varphi_a^{(1)}(\boldsymbol{\xi})\right|,$$
  subtracting its degree-$p$ nodal interpolant for $p \ge 2$ so the enrichment vanishes identically on **all** uncut elements (zero blending-element pollution!). `mode="abs"` implements Fries's (2008) ramp-cutoff $|\phi(\mathbf{x})| - |\phi(\mathbf{x}_I)|$ for curved interfaces.
- **Asymptotic LEFM Tip Branch (`CrackTipBranchEnrichment`)**: Enriches crack-tip elements with the 4-mode Westergaard basis $\{F_m(r,\theta)\}_{m=0}^3 = \big\{\sqrt{r}\sin\frac{\theta}{2},\; \sqrt{r}\cos\frac{\theta}{2},\; \sqrt{r}\sin\frac{\theta}{2}\sin\theta,\; \sqrt{r}\cos\frac{\theta}{2}\sin\theta\big\}$ in local tip polar coordinates $(r, \theta) = \big(\sqrt{\psi^2 + \phi^2},\; \operatorname{atan2}(\phi, \psi)\big)$, capturing $O(r^{-1/2})$ linear-elastic stress singularities.

**Two-Stage Sliver & Linear-Dependence Conditioning Guards (`support_tol`)**: Unfitted cuts passing arbitrarily close to a vertex ($|\phi(\mathbf{x}_I)| \ll h_I$) produce nearly linearly dependent shape functions and $O(\epsilon^{-2})$ stiffness condition numbers. `XFEMSpace` eliminates ill-conditioned candidate DOFs at construction via two orthogonal checks controlled by `enrichment.support_tol` (default $10^{-9}$):
1. *Sub-volume fraction guard* (for `HeavisideEnrichment` and `RidgeEnrichment`): retains node $I$ only if $\frac{\min(\mu_I^-, \mu_I^+)}{\mu_I^- + \mu_I^+} \ge \tau_{\text{sup}}$ across $\operatorname{star}(I)$, where $\mu_I^\pm = \sum_{K \ni I} |K^\pm|$.
2. *Orthogonalized $H^1 + L^2$ Gram Schur ratio*: across $\operatorname{star}(I)$, computes $g_{ss} = \|N_I\|_{H^1(\operatorname{star}(I))}^2$, $g_{ee} = \|\Phi_{I,m}^{\text{enr}}\|_{H^1(\operatorname{star}(I))}^2$, and $g_{es} = \langle N_I, \Phi_{I,m}^{\text{enr}} \rangle_{H^1(\operatorname{star}(I))}$, retaining mode $(I, m)$ only if the normalized Schur complement satisfies
   $$\rho_{I,m} = \frac{g_{ee} - g_{es}^2 / g_{ss}}{g_{ss}} \ge \tau_{\text{sup}}.$$
Surviving cut/enriched elements are grouped by exact `(cell_type, degree, is_cut, n_assembled_dofs)` signature into homogeneous `XFEMBatch`es with **zero dummy DOF padding**, integrated over recursive simplex sub-triangulations (`build_cut_quadrature`, clipped sequentially against $\phi = 0$ and $\psi = 0$).

#### 1.1.4 Annavarapu–Hansbo Nitsche & Cohesive Interface Virtual Work
- **Unfitted Bimaterial & Jump Interfaces (`InterfaceJumpContribution`, `NitscheInterfaceContribution`)**: Enforcing $\llbracket \mathbf{u} \rrbracket = \mathbf{g}_J$ and $\llbracket \boldsymbol{\sigma}\mathbf{n} \rrbracket = \mathbf{t}_\Gamma$ across $\Gamma_I$ with naive arithmetic flux averages $\frac{1}{2}(\boldsymbol{\sigma}^- + \boldsymbol{\sigma}^+)\mathbf{n}$ blows up when $|K^-| \ll |K|$ or $E^+ \gg E^-$. `femx` implements Annavarapu–Hansbo volume-and-stiffness weighting:
  $$w_s = \frac{|K^s|}{c_s}, \qquad \kappa_s = \frac{w_s}{w_- + w_+}, \qquad \bar{c} = \frac{|K^-| + |K^+|}{w_- + w_+}, \qquad \gamma_h = \gamma\,\bar{c}\,p^2 \max\!\left(\frac{|\Gamma_I \cap K|}{|K|},\; |K|^{-1/D}\right),$$
  where $c_s = \max_{q} \|\mathbf{n}_q^\top \mathbb{C}_s \mathbf{n}_q\|_\infty$ ($s \in \{-, +\}$), yielding the symmetric, sliver-safe, high-contrast-safe Nitsche form:
  $$\mathcal{R}_{\Gamma_I}(\mathbf{u}_h)[\mathbf{v}_h] = \int_{\Gamma_I} \llbracket \mathbf{v}_h \rrbracket \cdot \Big(\langle \boldsymbol{\sigma}(\mathbf{u}_h)\mathbf{n} \rangle_\kappa + \gamma_h (\llbracket \mathbf{u}_h \rrbracket - \mathbf{g}_J)\Big)\, d\Gamma + \int_{\Gamma_I} \langle \boldsymbol{\sigma}(\mathbf{v}_h)\mathbf{n} \rangle_\kappa \cdot (\llbracket \mathbf{u}_h \rrbracket - \mathbf{g}_J)\, d\Gamma + \int_{\Gamma_I} \langle \mathbf{v}_h \rangle_{1-\kappa} \cdot \mathbf{t}_\Gamma\, d\Gamma.$$
- **Cohesive Fracture Virtual Work (`CohesiveInterface` & `XFEMCohesiveContribution`)**: Across fitted (`CohesiveInterface`) or unfitted (`XFEMCohesiveContribution`) fracture surfaces $\Gamma_c$ with unit normal $\hat{\mathbf{n}}$ pointing from $\Omega^-$ to $\Omega^+$ and local orthonormal triad $\mathbf{R}(\mathbf{x}) \in SO(D)$ ($\mathbf{R} = [\hat{\mathbf{n}}; \hat{\mathbf{t}}]$ in 2D, $\mathbf{R} = [\hat{\mathbf{n}}; \hat{\mathbf{t}}_1; \hat{\mathbf{t}}_2]$ in 3D), the local separation vector is $\boldsymbol{\delta}_{\text{loc}} = \mathbf{R}\,\llbracket \mathbf{u}_h \rrbracket = (\delta_n, \boldsymbol{\delta}_t)^\top$, where $\llbracket \mathbf{u}_h \rrbracket = \mathbf{u}_h^+ - \mathbf{u}_h^- = \sum_a (\Phi_a^+ - \Phi_a^-)\mathbf{u}_{e,a}$. A `TractionSeparationLaw` maps $(\boldsymbol{\delta}_{\text{loc}}, \mathbf{s}_{\text{coh,old}}) \mapsto (\mathbf{t}_{\text{loc}}, \mathbf{s}_{\text{coh,new}})$, global traction is $\mathbf{t}(\llbracket \mathbf{u}_h \rrbracket, \mathbf{s}_{\text{coh}}) = \mathbf{R}^\top \mathbf{t}_{\text{loc}}$, and the internal cohesive virtual work is:
  $$\mathcal{R}_{\Gamma_c}(\mathbf{u}_h; \boldsymbol{\theta}, \mathbf{s}_{\text{coh,old}})[\delta\mathbf{u}_h] = \int_{\Gamma_c} \llbracket \delta\mathbf{u}_h \rrbracket \cdot \mathbf{t}\big(\llbracket \mathbf{u}_h \rrbracket, \mathbf{s}_{\text{coh,old}}; \boldsymbol{\theta}\big)\, d\Gamma.$$
  Its exact algorithmic element tangent contracts the $D \times D$ rotated local tangent $\mathbf{D}_{\text{glob}} = \mathbf{R}^\top \frac{\partial \mathbf{t}_{\text{loc}}}{\partial \boldsymbol{\delta}_{\text{loc}}} \mathbf{R}$ in a single vectorized operation:
  $$(\mathbf{K}_{\text{coh}, e})_{a i, b k} = \sum_{q=1}^{Q_{\text{if}}} \Delta\Phi_{e,q,a}\, (\mathbf{D}_{\text{glob}, e, q})_{ik}\, \Delta\Phi_{e,q,b}\, \mathrm{dsW}_{e,q}, \qquad \Delta\Phi_{e,q,a} = \Phi_{e,q,a}^+ - \Phi_{e,q,a}^-.$$

#### 1.1.5 Bound-Preserving Quadrature-State Projection Theory (`transfer_state`, `transfer_xfem_state`, `transfer_distributed_state`)
When an adaptive mesh undergoes $h$-refinement, $p$-refinement/$p$-coarsening, $h$-coarsening, or XFEM subcell re-triangulation, quadrature-point internal states $\mathbf{s}_{\text{old}}$ live on source Gauss/cut-subcell points $\{(\mathbf{x}_q^{\text{src}}, w_q^{\text{src}})\}_{q=1}^{Q_{\text{act}}}$ ($w_q^{\text{src}} = \mathrm{JxW}_q^{\text{src}} > 0$) rather than mesh nodes.

**Why Naive Polynomial Gauss-to-Gauss Extrapolation Fails**: Fitting a degree-$p$ polynomial through interior Gauss–Legendre points and evaluating at refined child Gauss points or $p$-elevated Gauss points near element corners is an *extrapolation* operator ($\|\mathcal{I}_p\|_{\infty} > 1$). Across sharp elastic-plastic fronts or localized damage bands, unconstrained extrapolation produces Gibbs/Runge overshoots and undershoots:
- Damage variables overshoot $d > 1$ (causing negative elastic stiffness $(1 - d)\mathbb{C}_0 \prec 0$ and immediate Newton divergence) or undershoot $d < 0$;
- Equivalent plastic strain undershoots $\bar{\varepsilon}^p < 0$ (producing `NaN` fractional power-law slopes in Sun–Chen / Ramberg–Osgood hardening) or overshoots $\bar{\varepsilon}^p_{\max}$ (spurious yielding in elastic zones);
- Multi-component algebraic invariants (e.g., $\operatorname{tr}(\boldsymbol{\varepsilon}^p) = 0$ in Hill plasticity, $\varepsilon^p_{11,\text{mat}} = 0$ in unidirectional `SunChenCompositePlasticity`, or unlatched zero sentinels $\tau_0 = 0, \sigma_{vM,0} = 0$ in `ChennieMatrixDamage`) are violated.

`femx` resolves all three failure modes via a **three-stage bound- and invariant-preserving projection operator**:

1. **Condition-Guarded Weighted $L^2(\hat{K})$ Polynomial Reconstruction**:
   Source quadrature points are mapped into the parent/target reference element $\boldsymbol{\xi}_q^{\text{src}} = F_{\text{ref}}^{-1}(\mathbf{x}_q^{\text{src}}) \in \hat{K}$ (restricting strictly to active points with `valid_mask == True` and $w_q^{\text{src}} > 0$, and isolating $\Omega^-$ from $\Omega^+$ via `side_sign` on cut XFEM cells so discontinuous states never smear across $\Gamma$). On polynomial basis $\boldsymbol{\Phi}(\boldsymbol{\xi}) \in \mathbb{R}^{Q_{\text{act}} \times N_b(p_{\text{rec}})}$ ($p_{\text{rec}} = \min(p_{\text{src}}, p_{\text{dst}})$ for $p$-transfer, $p_{\text{rec}} = p_{\text{src}}$ for $h$-transfer), the weighted Gram matrix $\mathbf{G} = \boldsymbol{\Phi}^\top \operatorname{diag}(\mathbf{w}^{\text{src}}) \boldsymbol{\Phi}$ is checked for sample sufficiency $Q_{\text{act}} \ge N_b(p_{\text{rec}})$ and reciprocal singular-value conditioning $\sigma_{\min}(\mathbf{G})/\sigma_{\max}(\mathbf{G}) \ge 10^{-10}$, cascading $p_{\text{rec}} \to 1 \to 0$ on sparsely populated cut subcells until well-conditioned ($p_{\text{rec}} = 0$ is the unconditionally stable volume-weighted mean):
   $$\mathbf{s}_{\text{poly}}(\boldsymbol{\xi}_{q'}^{\text{dst}}) = \boldsymbol{\Phi}(\boldsymbol{\xi}_{q'}^{\text{dst}})\,\mathbf{G}^+ \boldsymbol{\Phi}(\boldsymbol{\xi}^{\text{src}})^\top (\mathbf{w}^{\text{src}} \odot \mathbf{s}^{\text{src}}).$$
2. **Barth–Jespersen / Zhang–Shu Convex Mean-Preserving Limiter (`bound_preserving=True`)**:
   For each scalar state component $m$, define the exact volume-weighted source cell mean and extrema:
   $$\bar{s}_m = \frac{\sum_{q=1}^{Q_{\text{act}}} w_q^{\text{src}} s_{q,m}^{\text{src}}}{\sum_{q=1}^{Q_{\text{act}}} w_q^{\text{src}}}, \qquad s_{m,\min} = \min_{1 \le q \le Q_{\text{act}}} s_{q,m}^{\text{src}}, \qquad s_{m,\max} = \max_{1 \le q \le Q_{\text{act}}} s_{q,m}^{\text{src}}.$$
   With target deviations $\Delta_{q', m} = s_{\text{poly}, q', m} - \bar{s}_m$, compute the maximal convex slope factor $\theta_m \in [0, 1]$ keeping every active target quadrature point inside $[s_{m,\min}, s_{m,\max}]$:
   $$\theta_m = \min_{q' \in \mathcal{Q}_{\text{act}}^{\text{dst}}} \begin{cases} \min\!\left(1,\; \dfrac{s_{m,\max} - \bar{s}_m}{\Delta_{q', m}}\right) & \Delta_{q', m} > 10^{-15}(|s_{m,\max}| + 1), \\[6pt] \min\!\left(1,\; \dfrac{s_{m,\min} - \bar{s}_m}{\Delta_{q', m}}\right) & \Delta_{q', m} < -10^{-15}(|s_{m,\min}| + 1), \\[6pt] 1 & \text{otherwise,} \end{cases}$$
   and evaluate $\tilde{s}_{q', m} = \operatorname{clip}(\bar{s}_m + \theta_m \Delta_{q', m},\; s_{m,\min},\; s_{m,\max})$.

   **Three Proven Numerical Properties**:
   - *Polynomial Exactness*: If $s^{\text{src}}$ is constant, $\Delta_{q',m} = 0$ and $\tilde{s}_{q',m} = \bar{s}_m$ to machine precision. If $s^{\text{src}}$ is affine/linear ($p_{\text{rec}} \ge 1$) and target Gauss points lie within the convex hull of source Gauss points, $s_{\text{poly}, q', m} \in [s_{m,\min}, s_{m,\max}]$, so $\theta_m = 1$ and linear fields are reproduced **without clipping distortion**.
   - *Strict Discrete Local Maximum Principle*: By construction of $\theta_m \in [0, 1]$ and convex combination around $\bar{s}_m \in [s_{m,\min}, s_{m,\max}]$, $s_{m,\min} \le \tilde{s}_{q',m} \le s_{m,\max}$ holds pointwise at every active target quadrature point (hence $d \in [0, d_{\max}]$, $\bar{\varepsilon}^p \ge 0$, $\kappa \ge \kappa_0$).
   - *Exact Affine Cell Integral Conservation*: Because $1 \in \mathcal{P}_{p_{\text{rec}}}(\hat{K})$, the weighted $L^2$ orthogonality condition $\langle 1,\; s_{\text{poly}} - s^{\text{src}} \rangle_{w^{\text{src}}} = 0$ implies $\int_K s_{\text{poly}}\, d\Omega = \int_K s^{\text{src}}\, d\Omega = |K|\,\bar{s}_m$ on affine elements (and across sibling child partitions $\bigcup_c K_c = K_{\text{parent}}$). Consequently, $\sum_{q'} w_{q'}^{\text{dst}} \Delta_{q', m} = 0$, and scaling $\Delta_{q', m}$ by any constant $\theta_m \in [0, 1]$ preserves the exact cell integral:
     $$\sum_{q'} w_{q'}^{\text{dst}} \tilde{s}_{q', m} = \bar{s}_m \sum_{q'} w_{q'}^{\text{dst}} + \theta_m \underbrace{\sum_{q'} w_{q'}^{\text{dst}} \Delta_{q', m}}_{=\,0} = \sum_{q=1}^{Q_{\text{act}}} w_q^{\text{src}} s_{q,m}^{\text{src}}.$$
3. **Constitutive Invariant Sanitization (`physics.sanitize_projected_state` & `law.sanitize_projected_state`)**:
   Enforces cross-component nonlinear invariants after component-wise projection (e.g., deviatoric trace removal $\operatorname{tr}(\boldsymbol{\varepsilon}^p) = 0$ in `OrthotropicPlasticity`, zero fiber-axis plastic strain $\varepsilon^p_{11,\text{mat}} = 0$ in `SunChenCompositePlasticity`, monotonic $\kappa$–$d$ consistency in `IsotropicContinuumDamage`/`CompositeContinuumDamage`/`BilinearCohesiveLaw`, and unlatched zero-sentinel protection for `tau0 == 0` / `vM0 == 0` plus consistent `stress_curr` reconstruction in `ChennieMatrixDamage`). Unchanged cells (`delta.unchanged_map`) bypass reconstruction via direct array copy, incurring **zero numerical diffusion**.

#### 1.1.6 Non-Smoothness, Implicit Differentiation Limits, & Loss of Ellipticity
1. **Implicit Function Theorem (IFT) Adjoints & Topology-Change Non-Differentiability**:
   Within any fixed mesh and fixed XFEM enrichment/cut topology, `Problem.differentiable_solve`, `Problem.differentiable_step`, and `DistributedProblem.differentiable_solve` differentiate converged roots $\mathcal{R}(\mathbf{u}^*(\boldsymbol{\theta}); \boldsymbol{\theta}) = \mathbf{0}$ via `jetsci`'s `@jax.custom_jvp` + `jax.lax.custom_linear_solve`:
   $$\left(\frac{\partial \mathcal{R}}{\partial \mathbf{u}}\right)\!(\mathbf{u}^*, \boldsymbol{\theta})\,\frac{d\mathbf{u}^*}{d\boldsymbol{\theta}} = -\frac{\partial \mathcal{R}}{\partial \boldsymbol{\theta}}(\mathbf{u}^*, \boldsymbol{\theta}), \qquad \left(\frac{\partial \mathcal{R}}{\partial \mathbf{u}}\right)^{\!\top}\!\boldsymbol{\lambda} = -\left(\frac{\partial \mathcal{J}}{\partial \mathbf{u}}\right)^{\!\top}.$$
   Even intra-step elastic-to-inelastic onset kink non-smoothness in `jax.lax.scan` rollouts can be made $C^1$-differentiable via quadratic crossing-time root resolution (`ChennieMatrixDamage(event_resolved=True)`).
   **Why AD Stops Across AMR / Evolving XFEM Steps**: Discrete AMR marking (`eta_e >= tau_r`), hanging-node constraint graph rebuilds, and discrete XFEM crack-extension / element-cut status flips (`UNCUT -> TIP -> CUT`) change the dimension of $\mathcal{V}_h$, the integer CSR sparsity pattern, and the simplex clipping combinatorics discontinuously. Because piecewise-constant integer topology maps have zero derivative almost everywhere and Dirac jumps at threshold crossings, `jax.grad` cannot differentiate *across* an `adapt(...)` or `crack.advance(...)` call; sensitivities must be evaluated on fixed-topology stages (or via shape/level-set sensitivity formulas at fixed cut combinatorics).
2. **Strain-Softening Loss of Ellipticity & Linear Solver Selection**:
   In local rate-independent continuum damage or softening plasticity without length-scale regularization, once the acoustic tensor $\mathbf{Q}(\mathbf{n}) = \mathbf{n} \cdot \mathbb{C}_{\text{alg}} \cdot \mathbf{n}$ loses positive definiteness ($\det \mathbf{Q}(\mathbf{n}) \le 0$), the incremental equilibrium PDE loses ellipticity: strain localizes into a single element row of width $h_e$, dissipated energy scales as $O(h_e) \to 0$ under mesh refinement, and the global tangent $\mathbf{K}_T$ becomes **indefinite** (and **non-symmetric** for scalar/orthotropic continuum damage, non-associative `TsaiWuPlasticity(associative=False)`, and mixed-mode cohesive laws). Conjugate Gradient (`"cg"`) and SPD Smoothed-Aggregation AMG (`"amg"`) require $\mathbf{K}_T = \mathbf{K}_T^\top \succ 0$ and will diverge or break down on indefinite/non-symmetric tangents; always route softening and non-associated solves to right-preconditioned restarted `"gmres"` (with `"block_jacobi"` or `"ras"` in distributed mode, or `"direct"` on small/moderate single-process problems), which `femx` selects automatically whenever `effective_is_symmetric == False`.

---

### 1.2 Physical Constitutive Regimes & Aerospace/Composite Engineering Guide (Engineering Lens)

#### 1.2.1 Consistent Physical Units & Aerospace Material Scales
`femx` is unit-system agnostic (no hardcoded physical constants), requiring only dimensional consistency across length, force, stress, and fracture energy:

| Regime | Length | Force | Stress / Modulus | Fracture Energy $G_c$ | Typical Carbon/Epoxy Values |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Macroscale Structural / Coupon** | $\text{mm}$ | $\text{N}$ | $\text{MPa}$ ($\text{N/mm}^2$) | $\text{N/mm}$ ($= \text{kJ/m}^2$) | Ply $E_1 \approx 140{,}000\,\text{MPa}$, $E_2 \approx 9{,}500\,\text{MPa}$, $G_{12} \approx 5{,}200\,\text{MPa}$, $G_{Ic} \approx 0.25\text{–}0.40\,\text{N/mm}$ |
| **Microscale Fiber–Matrix RVE** | $\mu\text{m}$ | $\mu\text{N}$ | $\text{MPa}$ ($\mu\text{N}/\mu\text{m}^2$) | $\text{MPa}\cdot\mu\text{m}$ ($= \text{J/m}^2$) | Carbon fiber $D_f \approx 7\,\mu\text{m}$, $E_f \approx 230{,}000\,\text{MPa}$, $\nu_f \approx 0.22$; Epoxy $E_m \approx 3{,}500\,\text{MPa}$, $\nu_m \approx 0.35$, $\sigma_{yt} \approx 65\,\text{MPa}$, $\sigma_{yc} \approx 95\,\text{MPa}$ ($E_f / E_m \approx 65.7$) |
| **SI Structural / Thermal** | $\text{m}$ | $\text{N}$ | $\text{Pa}$ ($\text{N/m}^2$) | $\text{J/m}^2$ ($\text{N/m}$) | Thermal conductivity $k$ in $\text{W/(m}\cdot\text{K)}$, heat source $Q$ in $\text{W/m}^3$ |

#### 1.2.2 Physical Failure Mechanisms & Built-In Constitutive Models
1. **Reversible Elasticity, Hyperelasticity, & Thermal Fields**:
   - `LinearElasticity`: Isotropic (1D, 2D plane strain/stress, 3D) and rotated orthotropic (`LinearElasticity.orthotropic`, 2D plane stress and 3D 9-constant).
   - `Hyperelasticity`: Finite-strain compressible Neo-Hookean and St. Venant–Kirchhoff elasticity ($\mathbf{F} = \mathbf{I} + \nabla\mathbf{u}$, exact closed-form $J = \det\mathbf{F} > 0$ guards rejecting inverted elements during Armijo line search).
   - `HeatDiffusion` & Thermo-Mechanical Coupling: Steady-state isotropic, rotated orthotropic $\mathbf{K}(\theta)$, spatially varying, and nonlinear temperature-dependent $k(T)$ conduction. One-way or staggered thermo-mechanics solves `HeatDiffusion` for $T(\mathbf{x})$ and supplies thermal expansion pre-strain/body loads or temperature-dependent moduli via `HeterogeneousPhysics`; fully monolithic thermo-elasticity can be implemented directly by subclassing `PhysicsModel` with $U = D + 1$ components $(\mathbf{u}, T)$.
   - **1D-in-3D Structural Frame & Cable/Truss Networks**: `Beam3DPhysics` (6-DOF/node 3D Euler–Bernoulli and shear-deformable Timoshenko linear beams, Bhamidipati frozen-frame cubic Hermite beams, and variational geodesic corotational beams accurate beyond $150^\circ\text{–}240^\circ$ elastica roll-up) and `TrussPhysics` (1D/2D/3D axial bars/cables with linear, engineering, Green–Lagrange, and logarithmic strain measures plus pre-strain stiffening).
2. **Metallic, Polymer, & Unidirectional Composite Plasticity**:
   - `OrthotropicPlasticity`: Hill (1948) quadratic anisotropic yield with linear + Voce isotropic hardening; plastically incompressible ($\operatorname{tr}(\boldsymbol{\varepsilon}^p) = 0$). Ideal for rolled Al/Ti sheet/plate and homogenized orthotropic inclusions.
   - `SunChenCompositePlasticity`: Sun & Chen (1989) / Weeks & Sun (1998) one-parameter unidirectional PMC plasticity. Enforces **strictly elastic fiber direction** ($\dot{\varepsilon}^p_{11,\text{mat}} = 0$) while matrix-dominated transverse tension/compression and longitudinal/transverse shear flow plastically with linear, Voce, or power-law hardening. Ideal for off-axis unidirectional composite plies prior to fracture.
   - `TsaiWuPlasticity` & `TsaiWuPlasticity.polymer_raghava`: Captures **hydrostatic pressure sensitivity and tension–compression strength asymmetry** ($\sigma_{yc} > \sigma_{yt}$ in glassy epoxies due to free-volume dilatation resistance, and $Y_c \gg Y_t$ in composite plies). Supports both associative flow (`associative=True`, symmetric tangent) and non-dilatant plastic potential flow (`associative=False`, non-symmetric tangent preventing unrealistic volumetric plastic expansion under compression).
3. **Continuum Damage Softening vs. Discrete Cohesive Zone Fracture**:
   - `IsotropicContinuumDamage`: Simo–Ju energy-norm scalar stiffness degradation $(1 - d)\mathbb{C}_0$ with linear or exponential softening and Duvaut–Lions viscosity.
   - `CompositeContinuumDamage`: 4-mode Hashin / Matzenmiller–Lubliner–Taylor (MLT) intralaminar composite ply damage tracking separate fiber tension ($d_{1t}$), fiber compression/kinking ($d_{1c}$), matrix transverse cracking ($d_{2t}$), and matrix crushing ($d_{2c}$) modes regularized by mode fracture energies $(G_{f,1t}, G_{f,1c}, G_{f,2t}, G_{f,2c})$ and element characteristic length $l_{\text{char}}$.
   - `ChennieMatrixDamage`: Coupled Raghava pressure-sensitive epoxy damage + Ramberg–Osgood plasticity + Duvaut–Lions viscous regularization with quadratic crossing-time event resolution (`event_resolved=True`). Ideal for microscale thermoset polymer matrices undergoing simultaneous shear yielding and cavitation/cracking.
   - `BilinearCohesiveLaw` (Camanho–Dávila / Benzeggagh–Kenane mixed-mode $G_c = G_{Ic} + (G_{IIc} - G_{Ic}) B^{\eta_{\text{BK}}}$), `ExponentialCohesiveLaw` (Xu–Needleman / Ortiz–Pandolfi), `TrapezoidalCohesiveLaw` (Tvergaard–Hutchinson ductile adhesive plateau), and `MLTractionSeparationLaw`: Couple either to pre-split conforming interfaces (`CohesiveInterface` via `insert_cohesive_interface`) for known ply delamination planes or to unfitted evolving level-set cracks (`XFEMCohesiveContribution` + `EvolvingCohesiveCrackProblem`) for arbitrary trans-matrix / arbitrary-path fracture.

#### 1.2.3 Cohesive Process Zone Length $l_{\text{cz}}$, Penalty Stiffness, & Bažant Crack-Band Sizing Rules
To obtain mesh-objective fracture predictions without spurious snap-back or Newton divergence, engineers must size elements relative to the material's intrinsic fracture length scale:

1. **Cohesive Process Zone Length & Mesh Sizing (`CohesiveInterface` & `XFEMCohesiveContribution`)**:
   Near a cohesive crack tip, nonlinear softening spreads over the Hillerborg / Dugdale–Barenblatt cohesive process zone length:
   $$l_{\text{cz}} = M_{\text{cz}}\,\frac{E'\, G_c}{\sigma_{\max}^2}, \qquad E' = \begin{cases} \dfrac{E}{1 - \nu^2} & \text{(plane strain / 3D Mode I)}, \\[6pt] E & \text{(plane stress)}, \end{cases}$$
   where $M_{\text{cz}} \in [0.31, 0.88]$ ($M_{\text{cz}} = \frac{\pi}{8} \approx 0.39$ for Dugdale, $\approx 0.5\text{–}0.88$ for bilinear laws).
   - **Mesh Resolution Rule**: Choose local element size near the crack path such that **$h_e \lesssim l_{\text{cz}} / 3$** (at minimum $h_e \le l_{\text{cz}} / 2$, placing $3\text{–}5$ elements inside the active softening zone). If $h_e \gg l_{\text{cz}}$, an entire element releases more elastic energy than $G_c h_e$ instantaneously, causing physical elastic snap-back and Newton line-search stagnation. (When structural meshes are coarser than $l_{\text{cz}}/3$, Turon's engineering strength-reduction technique lowers $\sigma_{\max}$ at fixed $G_c$ to enlarge $l_{\text{cz}}$ while preserving propagation energy release rate $G_c$.)
   - **Cohesive Penalty Stiffness $K_n$ (for `BilinearCohesiveLaw`)**: Choose $K_n \approx \alpha_K E' / h_e$ with $\alpha_K \in [10, 50]$ so artificial pre-crack interface compliance ($h_e / E' \gg 1/K_n$) adds $< 2\text{–}5\%$ compliance error without introducing $O(10^{12})$ ill-conditioning, while ensuring $\delta_f = 2 G_{Ic} / \sigma_{\max} > \delta_0 = \sigma_{\max} / K_n$.
2. **Bažant Crack-Band Regularization for Continuum Damage**:
   To dissipate the exact physical fracture energy $G_c$ (energy per unit crack area) when continuum softening localizes into a band of width $l_{\text{char}} \approx h_e$, set volumetric fracture energy density $g_f = \int_0^\infty \sigma\, d\varepsilon = G_c / l_{\text{char}}$:
   - `CompositeContinuumDamage`: Built-in! Pass `l_char=h_e` and physical ply fracture energies `G_f1t, G_f1c, G_f2t, G_f2c`.
   - `IsotropicContinuumDamage(..., softening="linear")`: Set $\kappa_0 = \sigma_0 / \sqrt{E}$ and $\kappa_f = 2 G_c / (\sigma_0 \, h_e)$ (requiring $h_e < 2 E G_c / \sigma_0^2$ to prevent local snap-back).
   - `ChennieMatrixDamage`: With uniaxial onset threshold $\tau_0 = \varepsilon_t \sqrt{C_{11}}$ ($\sigma_0 = C_{11}\varepsilon_t$) and damage law $d(\tau) = 1 - \frac{\tau_0}{\tau}(1 - A) - A e^{-B(\tau - \tau_0)}$, integrating $g_f = G_c / h_e$ yields the analytical exponential softening calibration for $B$:
     $$\frac{G_c}{h_e} = \frac{\sigma_0 \varepsilon_t}{2}\!\left(1 + \text{tail}\right) \implies \text{for } A \approx 1:\quad \frac{G_c}{h_e} = \frac{\sigma_0 \varepsilon_t}{2} + A\!\left(\frac{\sigma_0}{B\sqrt{C_{11}}} + \frac{1}{B^2}\right).$$

#### 1.2.4 Practitioner Selection Guide: Discrete Cohesive XFEM vs. Continuum Damage-Plasticity in PMCs

| Engineering Criterion | Discrete Cohesive XFEM + Bulk Plasticity (`EvolvingCohesiveCrackProblem` + `TsaiWuPlasticity` / `OrthotropicPlasticity`) | Continuum Crack-Band Damage-Plasticity (`ChennieMatrixDamage` / `CompositeContinuumDamage`) |
| :--- | :--- | :--- |
| **Kinematics & Crack Representation** | Sharp displacement jump $\llbracket \mathbf{u} \rrbracket$ across explicit $\phi = 0$ crack surface; bulk wakes unload elastically while plastic strain remains locked in. | Continuous displacement field $\mathbf{u} \in C^0$; crack is smeared into high-strain band $d(\mathbf{x}) \to d_{\max}$ over $1\text{–}3\,h_e$. |
| **Stress Redistribution & Delamination Coupling** | **High fidelity**: captures local crack-tip stress concentration, complete traction-free unloading behind fully damaged cohesive wake, and sharp stress transfer onto adjacent fibers/plies. | **Smeared**: residual stiffness $(1 - d_{\max})\mathbb{C}_0$ and finite band width smooth out local tip stress peaks onto neighboring interfaces. |
| **Nucleation Without Pre-Existing Flaw** | Requires an initial resolved crack seed ($\ge 1$ enriched node & interface quadrature point; see Section 3.7). | **Automatic nucleation** anywhere in $\Omega$ where stress/strain exceeds initiation criterion (multiple distributed microcracks form naturally). |
| **Topology & Algorithmic Complexity** | Dynamic DOF insertion + cut-subcell re-triangulation + `transfer_xfem_state` / `transfer_xfem_cohesive_state` at crack advance steps. | Fixed mesh topology & fixed CSR sparsity throughout `Problem.solve_load_steps` (`jax.lax.scan`, single XLA compilation!). |
| **Recommended Aerospace Use Case** | Microscale RVE transverse matrix cracking & fiber–matrix debond coalescence; discrete ply splits driving delamination; component-level dominant crack growth. | Distributed matrix microcracking, progressive ply degradation across multi-directional laminates, fast parametric RVE homogenization, & end-to-end `jax.grad` inverse design. |

#### 1.2.5 2D Plane-State Compatibility Table (`"plane_strain"` vs. `"plane_stress"`)
When combining multiple constitutive models in 2D (`dim=2`) inside `RegionPhysics` (e.g., fiber + matrix RVE or metal + composite joint) or `BimaterialPhysics`, **all regions should model the same physical out-of-plane constraint** ($\varepsilon_{zz} = 0$ plane strain for thick blocks / transverse fiber–matrix cross-sections, or $\sigma_{zz} = 0$ plane stress for thin plies/skins):

| `PhysicsModel` Class (`dim=2`) | `"plane_strain"` ($\varepsilon_{zz}=0$) | `"plane_stress"` ($\sigma_{zz}=0$) | `"3d"` ($D=3$) | Notes for Multi-Region Pairing |
| :--- | :---: | :---: | :---: | :--- |
| `LinearElasticity(E, nu, dim=..., formulation=...)` | Yes *(2D default)* | Yes | Yes | Pairs cleanly with **any** 2D plane-strain or plane-stress model. |
| `LinearElasticity.orthotropic(dim=..., ...)` | No *(use `dim=3`)* | Yes *(only)* | Yes | Thin orthotropic ply elasticity; pair with plane-stress models in 2D. |
| `Hyperelasticity(E, nu, dim=..., model=...)` | Yes *(only)* | No *(use `dim=3`)* | Yes | Finite-strain $\det\mathbf{F}$ formulated on $\mathbf{F}_{2\times 2}$ with $F_{33}=1$. |
| `OrthotropicPlasticity` (Hill 1948) | Yes *(only)* | No *(use `dim=3`)* | Yes | Tracks full 6-component Kelvin $\boldsymbol{\varepsilon}^p$ with $\varepsilon_{33}=0$ in 2D. |
| `SunChenCompositePlasticity` | No *(use `dim=3`)* | Yes *(only)* | Yes | Unidirectional ply model ($\sigma_{33}=\tau_{23}=\tau_{13}=0$ in 2D). |
| `TsaiWuPlasticity` / `.polymer_raghava(...)` | Yes | Yes *(2D default; `"plane_strain"` default on `.polymer_raghava`)* | Yes | Supports **both** 2D plane states; ideal for plane-strain PMC matrix RVEs! |
| `ChennieMatrixDamage` | Yes *(2D default)* | Yes | Yes | Supports **both** 2D plane states; matches `TsaiWuPlasticity` in plane-strain RVEs. |
| `IsotropicContinuumDamage` | Yes *(2D default)* | Yes | Yes | Supports **both** 2D plane states. |
| `CompositeContinuumDamage` | No *(use `dim=3`)* | Yes *(only)* | Yes | Intralaminar thin-ply Hashin/MLT formulation in 2D; full 3D in `dim=3`. |

#### 1.2.6 Nonlinear Continuation & Solver Selection Quick Guide
- **Displacement Control vs. Load Control**: Always drive softening continuum damage and cohesive crack propagation with **prescribed displacement increments** (`DirichletBC`, `load_scales` or `Problem.update_bcs`) rather than dead-load `NeumannBC` tractions whenever global load–displacement curves exhibit a peak load ($dP/du \le 0$). Under pure load control, no equilibrium state exists above $P_{\max}$ and Newton–Raphson will diverge (arc-length Riks continuation is not implemented).
- **Viscous Regularization for Severe Snap-Back**: Setting a small physical/numerical Duvaut–Lions viscosity (`eta_visc` in `BilinearCohesiveLaw` / `CompositeContinuumDamage` / `IsotropicContinuumDamage`, or `mu_visc` in `ChennieMatrixDamage`) with $\tau_{\text{visc}} = \eta_{\text{visc}} / \Delta t \ll T_{\text{load}}$ keeps the algorithmic tangent positive definite through rapid local micro-instabilities while recovering the rate-independent envelope as $\eta_{\text{visc}}/\Delta t \to 0$.
- **Solver & Preconditioner Choice**:
  - *Symmetric positive-definite (SPD) problems* (`LinearElasticity`, `HeatDiffusion` with constant/spatial $k$, `Hyperelasticity` below buckling, `OrthotropicPlasticity`, `SunChenCompositePlasticity`, associative `TsaiWuPlasticity`): `method="cg"` with `preconditioner="amg"` or `"block_jacobi"` (single-process) and `preconditioner="ras"` or `"block_jacobi"` (`femx.distributed`).
  - *Non-symmetric or softening tangents* (`BilinearCohesiveLaw`, `ExponentialCohesiveLaw`, `TrapezoidalCohesiveLaw`, `XFEMCohesiveContribution`, `CohesiveInterface`, `IsotropicContinuumDamage`, `CompositeContinuumDamage`, `TsaiWuPlasticity(associative=False)`, nonlinear `HeatDiffusion(callable)`): `method="gmres"` with `line_search=True` and `preconditioner="block_jacobi"` (or `"ras"` in `femx.distributed`, or `"direct"` for small/moderate single-process meshes).

---

## 2. Complete Phase 1 & Phase 2 Capability Inventory

### 2.1 Reference Elements, Arbitrary-Degree $hp$ Bases, & Learned Spaces (`femx.reference`)
- **Topologies & Arbitrary Polynomial Degree ($p \ge 1$)**: `CellType.INTERVAL` (1D), `CellType.TRIANGLE` & `CellType.QUAD` (2D), `CellType.TETRAHEDRON` & `CellType.HEXAHEDRON` (3D) via `get_reference_element(cell_type, degree)` and positive-weight Gauss–Legendre / Duffy–Jacobi quadrature `make_quadrature(cell_type, degree)`.
- **Learned Trial & Petrov–Galerkin Test Spaces**: `TrialBasis`, `LagrangeBasis`, `BubbleMLPBasis`, `PartitionOfUnityMLPBasis`, `CustomTrialBasis`, `MockLearnedBasis`, `HierarchicalTestBasis`, and $C^2$ Hessian auditor `validate_learned_basis`.
- **Differentiable & Machine-Learned Quadrature**: `LearnedQuadrature`, `MockLearnedQuadrature`, `ParameterizedQuadrature`, `AdaptiveMLPQuadrature` (with exact convex centroid projection `project_centroid_exact` preserving constant-strain patch tests), `CustomLearnedQuadrature`, and `validate_learned_quadrature`.

### 2.2 Multi-Block Meshes, Mixed Grids, & Conforming/Non-Conforming $hp$-Constraints (`femx.mesh`, `femx.fem`)
- **Multi-Block & Mixed-Element Meshes**: `Mesh`, `CellBlock`, `FacetBlock`, structured & mixed generators (`unit_interval`, `rectangle_tri`, `rectangle_quad`, `rectangle_mixed_tri_quad`, `box_tet`, `box_hex`, `box_mixed_tet_hex`), `Mesh.refine()`, `Mesh.to_quadratic()`, `Mesh.with_cell_degrees(degrees)`, and lossless multi-block Gmsh/Exodus/VTU I/O (`read_mesh`, `write_vtu`).
- **Manifold-Aware Batched Spaces & Constraints**: `FunctionSpace` (volumetric $P=D$ and embedded curve/surface manifolds $P < D$, automatic `ElementBatch` compilation), `DirichletBC`, `NeumannBC`, `PeriodicBC`, `MultiPointConstraint`, pure-JAX GPU `ConstraintReductionPlan`, and automatic arbitrary-degree non-conforming hanging-node/edge/face continuity `build_hp_constraints` (`enforce_hanging_constraints=True` default).

### 2.3 Adaptive Mesh Refinement & Coarsening (`femx.amr`)
- **Forest-of-Trees Hierarchy (`AdaptiveMesh`)**: Supports 1D, 2D (`TRIANGLE`, `QUAD`, mixed `TRI+QUAD`), and 3D (`TETRAHEDRON` with shortest-octahedron-diagonal Bey splitting, `HEXAHEDRON`, mixed `TET+HEX`) local $h$-refinement, $p$-enrichment/$p$-coarsening (`min_degree`..`max_degree`), sibling $h$-coarsening (`coarsen_mode="all_siblings" | "majority" | "any_sibling"`), 2:1 face/edge refinement balance (`balance=True`), persistent `cell_tags`, and macro boundary facet preservation, returning `AdaptationResult` (`AdaptationDelta`).
- **Physics-Agnostic Error Estimators & $hp$-Smoothness**:
  - `kelly_error_estimator(sol)`: Element interior divergence residual + normal constitutive flux jump across conforming, mixed-$p$, and non-conforming hanging facets (post-commit-safe on stateful plasticity/damage models).
  - `zz_error_estimator(sol)`: Zienkiewicz–Zhu continuous recovered-flux estimator (`consistent_l2` with hanging-node continuity enforcement).
  - `estimate_hp_smoothness(sol)`: Combined Legendre/PKD modal decay + inter-element gradient jump smoothness indicator $\alpha_K \in [0, 1]$ steering smooth elements ($\alpha_K \ge \text{smooth\_threshold}$) toward $p$-enrichment and singular elements toward $h$-refinement.
- **Marking & Primary-Field Transfer**: `mark_elements` and `mark_hp_elements` (`strategy="dorfler" | "fixed_fraction" | "threshold"` with sibling-family coarsening promotion), plus exact polynomial-preserving primary solution transfer `transfer_solution`.

### 2.4 Bound-Preserving Internal State / History Projections (`femx.amr`, `femx.xfem`, `femx.distributed`) — *Phase 2 (R1)*
- **Single-Process State Transfer**:
  - `transfer_state(state_old, old_space, new_space, physics, delta=None, *, params=None, bound_preserving=True)`
  - `transfer_xfem_state(state_old, old_space, new_space, physics, *, delta=None, params=None, bound_preserving=True)`
- **Distributed SPMD State Transfer**:
  - `transfer_distributed_state(state_old, old_space, new_space, physics, delta=None, *, params=None, bound_preserving=True)`
- **Capabilities**: Supports 2D & 3D, $h$-refinement, $p$-refinement/$p$-coarsening, $h$-coarsening, uncut $\leftrightarrow$ cut XFEM subcell updates, side-aware $\Omega^- / \Omega^+$ isolation across cracks and `BimaterialPhysics`, tag-resolved `RegionPhysics` across changing meshes, Barth–Jespersen/Zhang–Shu convex bound preservation, and `PhysicsModel.sanitize_projected_state` / `TractionSeparationLaw.sanitize_projected_state` across all built-in stateful constitutive and cohesive laws. Automatically threaded through `IncrementalProblem`, `DistributedAdaptiveProblem`, and `DistributedIncrementalProblem`.

### 2.5 Extended Finite Element Method (`femx.xfem`) & Evolving Cohesive Cracks — *Phase 1 + Phase 2 (R2)*
- **Level-Set Geometries**: `HyperplaneLevelSet`, `SphereLevelSet`, `AnalyticalLevelSet`, stationary `CrackLevelSet`, and **Phase 2 immutable evolving cracks**:
  - `EvolvingCrack2D(vertices, *, is_open_start=True)`: Piecewise-linear kinking/coplanar polyline crack in 2D with kink-bisector signed distance $\phi(\mathbf{x})$, arc-length front coordinate $\psi(\mathbf{x})$, single (`is_open_start=True`) or double (`is_open_start=False`) active tips, and `crack.advance(delta_a, direction=...)`.
  - `EvolvingCrack3D(...)` & `EvolvingCrack3D.penny_shaped(...)`: 3D planar cohesive cracks supporting through-thickness open `"polyline"` fronts (with non-uniform 3D front bowing/tunneling) and embedded `"closed_polygon"` / penny-shaped fronts, with `crack.advance(delta_a)`.
- **Enrichments & Unfitted Spaces**: `HeavisideEnrichment`, `CohesiveHeavisideEnrichment` (Moës–Belytschko front closure $\psi(\mathbf{x}_I) < -\text{snap\_tol}\cdot h_I$), `RidgeEnrichment` (`"moes"` & `"abs"`), `CrackTipBranchEnrichment`, `CustomEnrichment`, `XFEMSpace`, and `XFEMProblem`.
- **Unfitted Interface & Cohesive Contributions**: `BimaterialPhysics`, `InterfaceJumpContribution` (Hansbo Nitsche jump + crack traction), `NitscheInterfaceContribution` (unfitted Dirichlet BC), and **Phase 2 stateful `XFEMCohesiveContribution`** + `transfer_xfem_cohesive_state` (retaining committed cohesive damage on pre-existing crack faces while initializing newly extended crack surfaces to virgin undamaged state).
- **Turnkey Evolving Cohesive Crack Orchestrators**:
  - `CrackPropagationConfig`, `CrackFrontMetrics`, `CrackStepResult`, `evaluate_crack_front_metrics`
  - Single-process `EvolvingCohesiveCrackProblem` and multi-rank `DistributedEvolvingCohesiveCrackProblem` (`step(...)` and `solve_load_steps(...)`), holding the crack strictly stationary while crack-front opening $\delta_{\text{front}} < \delta_{\text{crit}}$ and extending + re-equilibrating the cohesive surface across elements when $\delta_{\text{front}} \ge \delta_{\text{crit}}$ (`direction_mode="coplanar"` or `"max_hoop_stress"` non-local Gaussian-weighted principal tensile kinking in 2D; per-station smoothed front advance in 3D).

### 2.6 Constitutive Physics, Cohesive Zones, & Machine-Learned Mechanics (`femx.physics`, `femx.cohesive`, `femx.ml`)
- **Continuum, Composite, & Structural Physics**: `LinearElasticity`, `Hyperelasticity`, `HeatDiffusion`, `OrthotropicPlasticity`, `SunChenCompositePlasticity`, `TsaiWuPlasticity`, `IsotropicContinuumDamage`, `CompositeContinuumDamage`, `ChennieMatrixDamage`, `HeterogeneousPhysics` (`evaluate_spatial_field`, `simp_penalized_modulus`, `halpin_tsai_orthotropic`), `RegionPhysics`, `TrussPhysics`, and `Beam3DPhysics`.
- **Fitted Cohesive Interfaces**: `CohesiveInterface`, `insert_cohesive_interface`, `BilinearCohesiveLaw`, `ExponentialCohesiveLaw`, `TrapezoidalCohesiveLaw`, `MLTractionSeparationLaw`, `MockMLTractionSeparationLaw`.
- **ML Constitutive Models & Solver Initializers**: `MLConstitutiveModel` (ICNN strain-energy `init_strain_energy_mlp`, direct stress map, or recurrent stateful PyTree), `MockMLConstitutiveModel`, `SolverInitializer`, `MLSolverInitializer`, `MockMLSolverInitializer`.

### 2.7 Changing-DoF Incremental Reuse & Top-Level JAX JIT/AD (`femx.fem`, `femx.problem`)
- **`Problem` (`src/femx/problem.py`)**: Top-level `@jax.jit`-traceable `solve(...)`, `jax.lax.scan`-compiled `solve_load_steps(...)`, dynamic traced `vertices` / `dirichlet_values` / `neumann_values`, Symbolic-Numeric JIT AMG, and IFT `differentiable_solve(...)` / `differentiable_step(...)`.
- **`IncrementalProblem` (`src/femx/fem/incremental.py`)**: Reuses unchanged element geometries, element stiffness matrices, volumetric body loads, incremental CSR plans (`jetsci.jax_linear.IncrementalCSRPlan`), and Jacobi/Block-Jacobi preconditioner blocks across localized AMR (`adapt`) and XFEM (`enrich`, `update_enrichment`, `enrich_elements`) updates, reporting exact telemetry in `ReuseStats` while automatically projecting stateful bulk and cohesive histories.

### 2.8 Multi-Rank Distributed GPU Domain Decomposition (`femx.distributed`)
- **Partitioning & Subdomain Negotiation**: `decompose_mesh` (`"graph"`, `"inertial"`, `"rcb"`, `"greedy"`), `partition_cells`, `subdomains_from_cell_partition`, `SubdomainMesh.from_predecomposed`, `negotiate_subdomain_mesh`, `exterior_boundary_facet_blocks`, `exterior_boundary_vertices`, `match_periodic_boundaries_distributed`.
- **Distributed Spaces, Solvers, Adaptivity, & XFEM**: `DistributedFunctionSpace`, `DistributedConstraintPlan`, `DistributedProblem` (`backend="jax"` CG/GMRES + Jacobi/Block-Jacobi/Additive Schwarz/RAS, and `backend="petsc"` `PETSc.KSP`/`PETSc.SNES`, single-trace `@jax.jit` + SPMD `jax.grad`/`jax.jacfwd`), `DistributedXFEMSpace`, `DistributedXFEMProblem`, `DistributedAdaptiveProblem`, `DistributedIncrementalProblem`, `DistributedEvolvingCohesiveCrackProblem`, distributed Kelly/ZZ/$hp$-smoothness estimators, `transfer_distributed_solution`, `transfer_distributed_state`, and `transfer_distributed_xfem_cohesive_state`.

---

## 3. Feature-Combination Compatibility Matrix & Explicit Limitations

### 3.1 Master Feature-Combination Matrix

Legend:
- **Supported** — First-class tested combination across 2D & 3D.
- **Restricted** — Supported when specific mathematical, formulation, or solver conditions (documented in Section 3.2) are met.
- **Not Supported** — Incompatible by mathematical structure or discretization design; raises a descriptive error or requires the noted alternative.

| Feature A \ Feature B | Bulk Mixed Grids (`TRI+QUAD`, `TET+HEX`) | Non-Conforming $hp$-AMR (`AdaptiveMesh`) | Unfitted `XFEMSpace` (Static Interfaces/Cracks) | Evolving Cohesive XFEM (`EvolvingCohesiveCrackProblem`) | Stateful Plasticity & Continuum Damage | Fitted `CohesiveInterface` | `PeriodicBC` & User `MultiPointConstraint` | Top-Level `@jax.jit` & `jax.grad` / `jax.jacfwd` | `femx.distributed` Multi-Rank SPMD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arbitrary-$p$ Lagrange Spaces ($p \ge 1$)** | **Supported** | **Supported** (hanging-node MPCs) | **Supported** | **Supported** ($p=1$ recommended for CZM; see §3.2.6) | **Supported** | **Supported** ($p \in \{1, 2\}$) | **Supported** | **Supported** | **Supported** |
| **Non-Conforming $hp$-AMR (`AdaptiveMesh`)** | **Supported** | — | **Supported** (`IncrementalProblem`) | **Restricted** (adapt between steps, not inside `EvolvingCohesiveCrackProblem`; §3.2.7) | **Supported** (`transfer_state`) | **Not Supported** (split-node topology fixed to base mesh) | **Restricted** (macro boundary alignment; §3.2.5) | **Restricted** (AD within fixed mesh only; §3.2.1) | **Supported** (`DistributedAdaptiveProblem`, `DistributedIncrementalProblem`) |
| **Unfitted `XFEMSpace` (`Heaviside`, `Ridge`, `CrackTipBranch`)** | **Supported** (incl. 3D hex-tet face split correction) | **Supported** | — | **Supported** (`CohesiveHeavisideEnrichment`) | **Supported** (`transfer_xfem_state`, `BimaterialPhysics`, `RegionPhysics`) | **Supported** (disjoint bulk interfaces) | **Restricted** (cut cannot cross periodic master/slave pair; §3.2.5) | **Restricted** (fixed cut topology only; §3.2.1) | **Supported** (`DistributedXFEMSpace`, `DistributedXFEMProblem`) |
| **Evolving Cohesive XFEM (`EvolvingCrack2D` / `3D`)** | **Supported** | **Restricted** (manual step loop via `IncrementalProblem`; §3.2.7) | **Supported** | — | **Supported** (coupled bulk plasticity/damage + `transfer_xfem_state`) | **Supported** (separate fitted delamination planes) | **Restricted** (interior cracks only; §3.2.5) | **Not Supported** across crack-advance steps (§3.2.1) | **Supported** (`DistributedEvolvingCohesiveCrackProblem`) |
| **ML Learned Bases (`TrialBasis`, `HierarchicalTestBasis`, `condense_interior`)** | **Supported** | **Not Supported** (§3.2.2) | **Not Supported** (§3.2.2) | **Not Supported** (§3.2.2) | **Supported** (on fixed `FunctionSpace`) | **Supported** (when `condense_interior=False` on shared faces) | **Supported** | **Supported** (`wrt="basis" \| "all"`) | **Supported** (`DistributedFunctionSpace`) |
| **Differentiable `LearnedQuadrature`** | **Supported** | **Not Supported** (§3.2.2) | **Not Supported** (§3.2.2) | **Not Supported** (§3.2.2) | **Supported** (fixed quadrature layout) | **Supported** (bulk elements) | **Supported** | **Supported** (`wrt="quadrature" \| "all"`) | **Supported** (`cell_features` auto-sliced) |
| **1D Structural Physics (`Beam3DPhysics`, `TrussPhysics`)** | N/A (`INTERVAL` meshes) | **Not Supported** (§3.2.3) | **Not Supported** (§3.2.3) | **Not Supported** (§3.2.3) | N/A (elastic / geometric nonlinear) | **Not Supported** (volumetric 2D/3D facet tool) | **Supported** (`MultiPointConstraint`, joints) | **Supported** | **Supported** ($P < D$ manifold support) |
| **Multi-Subdomain `RegionPhysics` / `BimaterialPhysics`** | **Supported** | **Supported** (tag-based rebinding) | **Supported** | **Supported** | **Restricted** (match 2D plane state; §3.2.4) | **Supported** | **Supported** | **Supported** | **Supported** (0-cell rank-safe state PyTrees) |
| **`IncrementalProblem` / `DistributedIncrementalProblem`** | **Supported** | **Supported** | **Supported** | **Supported** (via `rebind_xfem_space` + `project_state_from`) | **Restricted** (reuses geometry + warm `u0` + projected state; tangents recomputed; §3.2.8) | **Supported** (static base contributions) | **Supported** | **Not Supported** (stateful Imperative host driver; use `Problem` for JIT/AD) | **Supported** (`backend="jax"` CSR) |

---

### 3.2 Detailed Explanations & Engineering Workarounds for Feature Limitations

#### 3.2.1 Automatic Differentiation (`jax.jit` / `jax.grad` / `jax.jacfwd`) Across Topology-Changing Steps
- **Supported**: Full forward- and reverse-mode IFT differentiation (`differentiable_solve`, `differentiable_step`, `jax.lax.scan`-compiled `solve_load_steps`) wrt material parameters (`wrt="physics"`), learned basis weights (`wrt="basis"`), learned quadrature parameters (`wrt="quadrature"`), cohesive/interface parameters (`wrt="contributions"`), and dynamic vertex coordinates or BC magnitudes — **within any fixed mesh and fixed XFEM enrichment/cut topology** (both single-process and `femx.distributed`).
- **Limitation**: End-to-end `jax.grad` / `jax.jacfwd` **cannot differentiate across discrete `AdaptiveMesh.adapt(...)` steps or discrete `EvolvingCohesiveCrackProblem.step(...)` crack-advance events**.
- **Mathematical Reason**: Mesh refinement/coarsening and level-set crossing of mesh edges/vertices change global DOF array shapes, CSR column indices, and subcell simplex triangulations via discrete host-side combinatorial operations (`classify_elements`, `build_cut_quadrature`, `AdaptiveMesh.adapt`). Furthermore, even as a mathematical functional, fixed-load response across discrete element-by-element crack advance is piecewise smooth with jump discontinuities at threshold crossings $\delta_{\text{front}} = \delta_{\text{crit}}$.
- **Workaround**: Perform mesh adaptation or crack propagation to establish the target geometry/topology, freeze the `FunctionSpace` or `XFEMSpace`, and invoke `problem.differentiable_solve(...)` or `problem.differentiable_step(...)` on the fixed space.

#### 3.2.2 ML Learned Bases (`TrialBasis` / `HierarchicalTestBasis` / `condense_interior`) & `LearnedQuadrature` with `XFEMSpace` or Dynamic AMR
- **Supported**: All learned bases (`BubbleMLPBasis`, `PartitionOfUnityMLPBasis`, `CustomTrialBasis`, `MockLearnedBasis`), Petrov–Galerkin `HierarchicalTestBasis`, interior Schur condensation (`condense_interior=True`), and `LearnedQuadrature` (`ParameterizedQuadrature`, `AdaptiveMLPQuadrature`) are supported on single-shape and mixed-shape `FunctionSpace`s in both single-process `Problem` and multi-rank `DistributedProblem`.
- **Limitation**: **Not combinable with `XFEMSpace` or dynamic $hp$-AMR (`AdaptiveMesh` / `transfer_solution` / `transfer_state`)**.
- **Technical Reason**: `XFEMSpace` constructs cut-element subcell simplex quadrature (`CutElementQuadrature`) and manages variable per-node Partition-of-Unity enrichment columns (`XFEMBatch` sets `trial_basis=None, test_basis=None, learned_quadrature=None, condense_interior=False`). Similarly, `AdaptiveMesh` solution/state transfer and `build_hp_constraints` assume standard nodal Lagrange polynomial spaces on reference elements rather than black-box neural network bubbles or per-element learned quadrature weights.

#### 3.2.3 1D Structural Frame & Truss Models (`Beam3DPhysics`, `TrussPhysics`) with Volumetric AMR & XFEM
- **Supported**: 1D/2D/3D `TrussPhysics` and 6-DOF/node 3D `Beam3DPhysics` work with `FunctionSpace`, `Problem`, `DistributedProblem`, `DirichletBC`, `NeumannBC.nodal`, `MultiPointConstraint`, `Problem.update_bcs`, `solve_load_steps`, and IFT AD.
- **Limitation**: **Not combinable with volumetric AMR estimators (`kelly_error_estimator`, `zz_error_estimator`, `estimate_hp_smoothness`), `BimaterialPhysics`, or `XFEMSpace` / `EvolvingCohesiveCrackProblem`**.
- **Technical Reason**: Structural models set `uses_element_kernel = True` (evaluating element residuals directly from 2-node chord kinematics and $SO(3)$ rotational triads rather than continuum `grad_u_q` quadrature fluxes). Volumetric flux-jump estimators and level-set subcell simplex clipping target continuum PDEs. Refine structural frame meshes prior to space creation via `Mesh.refine()`.

#### 3.2.4 2D Constitutive Plane-State Mismatches in `RegionPhysics` & `BimaterialPhysics`
- **Limitation**: In `dim=2`, certain specialized anisotropic models enforce a single physical out-of-plane state (`OrthotropicPlasticity` and `Hyperelasticity` require `"plane_strain"`; `SunChenCompositePlasticity`, `CompositeContinuumDamage`, and `LinearElasticity.orthotropic(dim=2)` require `"plane_stress"`).
- **Engineering Guidance**: While `RegionPhysics` and `BimaterialPhysics` only enforce matching `dim` and `n_components` at Python construction, mixing a `"plane_strain"` fiber with a `"plane_stress"` matrix in 2D represents physically inconsistent out-of-plane kinematics ($\varepsilon_{zz}=0$ vs. $\sigma_{zz}=0$). Consult **Table 1.2.5**: for 2D transverse fiber–matrix RVEs (`"plane_strain"`), pair `LinearElasticity(..., formulation="plane_strain")` with `TsaiWuPlasticity(..., formulation="plane_strain")`, `OrthotropicPlasticity`, `ChennieMatrixDamage(..., formulation="plane_strain")`, or `IsotropicContinuumDamage(..., formulation="plane_strain")`. For 3D arbitrary laminate/RVE stress states without plane-state approximations, use `dim=3` (`formulation="3d"`), which **every** constitutive model supports!

#### 3.2.5 `PeriodicBC` Interactions with Cut XFEM Boundaries & Non-Conforming Boundary Refinement
- **Limitation 1 (`PeriodicBC` + `XFEMSpace`)**: `PeriodicBC` pairs standard Lagrange nodal DOFs `(v * U + c)` between master and slave boundary vertices. If an XFEM level set or crack cuts directly across a periodic master/slave boundary edge or face, enriched DOFs (`a_{I,k,m}`) on the cut boundary nodes are **not** automatically paired periodically (and a cohesive crack crossing the periodic boundary of an RVE requires shifted periodic image cracks not generated automatically).
  - *Workaround*: Keep XFEM cracks/inclusions strictly interior to the RVE domain ($\operatorname{dist}(\Gamma, \partial\Omega) > h_e$) when applying `PeriodicBC`, or apply macroscopic kinematic/symmetric roller `DirichletBC`s on boundaries intersected by cracks.
- **Limitation 2 (`PeriodicBC` + Non-Conforming AMR)**: `PeriodicBC.from_matching_boundaries` requires one-to-one matching master and slave boundary vertex coordinates. If local AMR refines one periodic boundary face more finely than its opposite periodic twin, unmatched hanging midpoints on the finer boundary will not find a counterpart vertex on the coarser twin.
  - *Workaround*: Either refine master and slave boundary cells symmetrically or apply `PeriodicBC` on conforming boundary discretizations.

#### 3.2.6 Cohesive Softening, Continuum Localization, High-Order Elements, & Solver Restrictions
1. **Linear & Nonlinear Solver Restrictions Under Softening**:
   - Do **not** use `method="cg"` or `preconditioner="amg"` on cohesive fracture (`CohesiveInterface`, `XFEMCohesiveContribution`), continuum damage (`IsotropicContinuumDamage`, `CompositeContinuumDamage`), or non-associative plasticity (`TsaiWuPlasticity(associative=False)`): their algorithmic tangents are non-symmetric and/or indefinite during softening. Use `method="gmres"` (or `method="direct"` in single-process) with `line_search=True`.
   - Use **displacement control** rather than load control to traverse peak load and post-peak softening; arc-length (Riks/Crisfield) path-following is not implemented in `femx`.
2. **Cohesive Zone Mesh Sizing, Initial Crack Resolution, & Non-Collinearity with Mesh Entities**:
   - Resolve the cohesive process zone with $h_e \lesssim l_{\text{cz}} / 3$ (Section 1.2.3).
   - `EvolvingCohesiveCrackProblem` and `DistributedEvolvingCohesiveCrackProblem` require the initial seed crack to span at least one cut element with $\ge 1$ enriched Heaviside node behind the tip ($\psi(\mathbf{x}_I) < -\text{snap\_tol}\cdot h_I$) and $\ge 1$ active `InterfaceQuadrature` point (`dsW > 0`); sub-element micro-flaws smaller than $h_e$ raise a `ValueError` at initialization (refine the mesh locally around the notch first!).
   - **Unfitted cracks must intersect element interiors rather than lying collinearly along mesh edges or faces**: In unfitted XFEM (`EvolvingCrack2D`, `EvolvingCrack3D`, and `CrackLevelSet` paired with `HeavisideEnrichment` or `CohesiveHeavisideEnrichment`), `classify_elements` snaps grazing nodal level-set values $|\phi(\mathbf{x}_I)| \le \text{snap\_tol}\cdot h_I$ to $\phi(\mathbf{x}_I) = 0$ with generalized Heaviside convention $H(0) = +1$ to prevent zero-volume sliver sub-simplices. Consequently, a crack placed collinearly along a mesh grid line or inter-element face within `snap_tol * h_e` has no strictly opposite-sign vertices across any cell, producing zero interior element cuts (`active_interface_points == 0`, `n_enr_dofs == 0`) and raising `ValueError`. Choose mesh subdivisions so unfitted cracks pass through element interiors (e.g., odd `ny` for a mid-height horizontal crack), or use **`insert_cohesive_interface` + `CohesiveInterface`** when modeling delamination/fracture along pre-meshed inter-element boundaries.
   - While `XFEMSpace` supports arbitrary $p \ge 1$, **linear elements ($p = 1$) are strongly recommended** for cohesive zone fracture and localizing damage: high-order ($p \ge 2$) Lagrange shape functions have oscillatory sign-changing weights that can induce traction oscillations across sharp softening fronts unless high-order subcell quadrature is used.
3. **Unregularized Continuum Damage Mesh Sensitivity**:
   - Without tying softening parameters to $G_c / h_e$ (`l_char = h_e` in `CompositeContinuumDamage`, or crack-band calibration of `kappa_f` / `B` in `IsotropicContinuumDamage` / `ChennieMatrixDamage`), local continuum damage models exhibit spurious mesh-refinement brittleness after loss of ellipticity (nonlocal integral or phase-field gradient damage models are not built in; use crack-band calibration or discrete cohesive XFEM).

#### 3.2.7 Evolving XFEM Crack Topology & AMR Coupling Limits
- **Single-Sheet Crack Topologies Only**:
  - `EvolvingCrack2D` models a single piecewise-linear open or interior crack polyline (with coplanar or mixed-mode kinking at 1 or 2 tips).
  - `EvolvingCrack3D` models a single planar crack ($\phi(\mathbf{x}) = (\mathbf{x} - \mathbf{x}_0)\cdot\hat{\mathbf{n}}$) with an evolving 3D through-thickness `"polyline"` front (allowing non-uniform bowing/tunneling) or embedded `"closed_polygon"` / penny-shaped front.
  - **Crack branching / bifurcation (1 tip splitting into 2 tips), multi-crack intersection / coalescence / T-junctions, frictional self-contact beyond normal penalty resistance $K_p$ under crack-face sliding, and non-planar 3D out-of-plane crack twisting** are not supported.
- **Combining AMR with Evolving Cohesive Cracks**:
  - `EvolvingCohesiveCrackProblem` operates on a fixed background `Mesh` / `FunctionSpace` across its `.step(...)` / `.solve_load_steps(...)` calls. To combine mesh refinement with evolving cohesive XFEM cracks, drive the staggered loop via `IncrementalProblem`: call `ip.adapt(...)` to refine ahead of the crack tip (which projects both bulk state via `transfer_state` and cohesive state via `XFEMCohesiveContribution.project_state_from`) and `ip.update_enrichment(...)` when advancing `crack`.

#### 3.2.8 Distributed Backend (`femx.distributed`) & Incremental Reuse Restrictions
- **Iterative Distributed Solvers Only**: `DistributedSolverConfig` intentionally rejects single-process direct/sparse factorizations (`method="direct"`, `"lu"`, `"spsolve"`, `"pypardiso"`) and single-process-only nonlinear optimizers (`"fire"`, `"lbfgs"`, `"arc_length"`, `"jaxopt"`). Use `method="cg"` (SPD) or `method="gmres"` (general/non-symmetric) with `preconditioner="ras"`, `"as"`, `"block_jacobi"`, or `"jacobi"` on `backend="jax"`, or `PETSc.KSP`/`PETSc.SNES` on `backend="petsc"`.
- **PETSc Backend Restrictions**: `backend="petsc"` supports linear KSP and nonlinear Newton (`SNES`) solves over assembled CSR operators, **not** `nonlinear_method="picard"` (lagged solution-dependent neural bases) and **not** `operator="matrix_free"` with Schwarz preconditioners.
- **Matrix-Free Preconditioners**: Both single-process and distributed `operator="matrix_free"` support `"none"`, `"jacobi"`, and `"block_jacobi"` preconditioners; algebraic `"amg"` and overlapping Schwarz (`"as"`, `"ras"`) require assembled CSR (`operator="csr"`).
- **What `IncrementalProblem` / `DistributedIncrementalProblem` Reuse on Nonlinear/Stateful Models**:
  - For **linear, stateless** PDEs with unchanged parameters, `IncrementalProblem` and `DistributedIncrementalProblem` reuse cached element geometries, element stiffness matrices $\mathbf{K}_e$, body-force vectors $\mathbf{f}_e$, incremental CSR scatter plans (`IncrementalCSRPlan` / `DistributedIncrementalCSRPlan`), and unchanged Jacobi/Block-Jacobi preconditioner inverse blocks (`ReuseStats.cache_hit_ratio` close to $1.0$ for localized updates).
  - For **nonlinear or stateful** PDEs (`Hyperelasticity`, plasticity, continuum damage, cohesive cracks), tangent stiffness $\mathbf{K}_T(\mathbf{u}^{(k)}, \mathbf{s}_{\text{old}})$ depends on the evolving displacement iterate $\mathbf{u}^{(k)}$ at every Newton iteration; therefore, incremental problems reuse unchanged **element geometries**, **projected warm-start displacements $\mathbf{u}_0$**, and **projected quadrature/cohesive states** (`ip.state`, `ip.contrib_states`), while re-evaluating nonlinear element residuals and tangents during Newton–Raphson equilibrium iterations.
