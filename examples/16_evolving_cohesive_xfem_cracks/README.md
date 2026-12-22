# Example 16: Evolving Cohesive XFEM Cracks in 2D & 3D (Single-Process & Distributed)

Discrete cohesive crack initiation, process-zone softening, mixed-mode curved crack kinking,
and multi-rank `femx.distributed` cross-subdomain propagation in aerospace toughened
structural epoxy (`[MPa, mm, N]`).

---

## 1. Engineering & Fracture-Mechanics Motivation

Linear Elastic Fracture Mechanics (LEFM) predicts an unphysical $r^{-1/2}$ stress singularity
at a sharp crack tip and breaks down whenever the fracture process zone (crazing, cavitation,
micro-cracking, or fiber bridging) is comparable to structural or ply dimensions.
**Cohesive-zone XFEM** (Moës & Belytschko, 2002; Wells & Sluys, 2001) replaces the singular
crack tip with a nonlinear traction–separation law $\mathbf{t}(\boldsymbol{\delta}, \boldsymbol{\alpha}_c)$
acting directly across an unfitted level-set discontinuity $\Gamma_c(t)$:

1. **Toughened Aerospace Epoxy Coupon (`[MPa, mm, N]`)**:
   - Bulk elastic properties: $E = 3500\,\text{MPa}$, $\nu = 0.34$ (plane-strain modulus
     $E' = E / (1 - \nu^2) = 3957.5\,\text{MPa}$, uniaxial-strain modulus
     $C_{2222} = \frac{E(1-\nu)}{(1+\nu)(1-2\nu)} = 5413.4\,\text{MPa}$).
   - Mixed-mode bilinear cohesive law (`BilinearCohesiveLaw`): tensile strength
     $\sigma_{\max} = 35.0\,\text{MPa}$, shear strength $\tau_{\max} = 45.0\,\text{MPa}$,
     Mode-I fracture toughness $G_{Ic} = 2.20\,\text{N/mm}$ ($2.20\,\text{kJ/m}^2$),
     Mode-II fracture toughness $G_{IIc} = 3.00\,\text{N/mm}$, and penalty stiffness
     $K_n = K_t = 3.5\times 10^4\,\text{MPa/mm}$.
2. **Hillerborg Cohesive Process-Zone Length Scale & Mesh Sizing**:
   - Damage initiation opening:
     $$\delta_0 = \frac{\sigma_{\max}}{K_n} = 1.00\,\mu\text{m}, \qquad \delta_f = \frac{2 G_{Ic}}{\sigma_{\max}} = 125.7\,\mu\text{m}$$
   - Characteristic Dugdale–Hillerborg process-zone length:
     $$l_{\text{cz}} = \frac{E' G_{Ic}}{\sigma_{\max}^2} = \frac{3957.5 \times 2.20}{35.0^2} = 7.11\,\text{mm}$$
   - With element spacing $h_x = 3.0\,\text{mm} < l_{\text{cz}} / 2$, the softening cohesive
     zone spans multiple cut elements, ensuring smooth Newton–Raphson convergence without
     mesh-induced snap-back.
3. **Rice–Knauss Clamped-Strip Loading**:
   - Prescribing symmetric rigid-grip opening $\mathbf{u} = (0, \pm u_{\text{grip}})$ on the
     top and bottom faces ($y = H$ and $y = 0$, $H = 6.0\,\text{mm}$) yields a closed-form
     steady-state Mode-I energy release rate $G_{\text{strip}} = \frac{2 C_{2222} u_{\text{grip}}^2}{H}$
     and guarantees **unconditional displacement-controlled stability** through peak load and
     post-peak softening as the crack traverses $>75\%$ of the coupon width.

---

## 2. Variational Formulation & Numerical Discretization

### 2.1 Coupled Bulk–Cohesive Weak Form

Given an evolving crack surface $\Gamma_c(t) = \{\mathbf{x} \in \Omega : \phi(\mathbf{x}) = 0,\; \psi(\mathbf{x}) \le 0\}$
represented by signed normal distance $\phi$ and signed front coordinate $\psi$, equilibrium
at load step $n+1$ seeks $\mathbf{u}_h \in \mathcal{V}_h^g(\Gamma_c)$ satisfying

$$\int_{\Omega \setminus \Gamma_c} \boldsymbol{\sigma}(\boldsymbol{\varepsilon}(\mathbf{u}_h)) : \boldsymbol{\varepsilon}(\mathbf{w}_h)\,\mathrm{d}\Omega + \int_{\Gamma_c} \mathbf{t}\!\left(\llbracket \mathbf{u}_h \rrbracket_{\text{loc}}, \boldsymbol{\alpha}_c\right) \cdot \llbracket \mathbf{w}_h \rrbracket_{\text{loc}}\,\mathrm{d}\Gamma = 0 \qquad \forall \mathbf{w}_h \in \mathcal{V}_h^0(\Gamma_c),$$

where $\llbracket \mathbf{u}_h \rrbracket = \mathbf{u}_h^+ - \mathbf{u}_h^-$ is rotated into an
orthonormal local crack frame $\mathbf{R}(\mathbf{x}) \in \mathrm{SO}(d)$ with first row equal to
the unit crack normal $\mathbf{n}_\Gamma = \nabla\phi / \|\nabla\phi\|$. Element cohesive tangent
stiffness matrices are assembled directly from analytical constitutive tangents
$\mathbf{D}_{\text{loc}} = \partial \mathbf{t}_{\text{loc}} / \partial \boldsymbol{\delta}_{\text{loc}}$:

$$\mathbf{K}_e^{\text{coh}} = \int_{\Gamma_c \cap \Omega_e} \mathbf{B}_\Gamma^\top \left(\mathbf{R}^\top \mathbf{D}_{\text{loc}} \mathbf{R}\right) \mathbf{B}_\Gamma\,\mathrm{d}\Gamma.$$

### 2.2 Shifted Heaviside Enrichment & Cohesive Tip Closure

Because cohesive tractions cancel the $r^{-1/2}$ stress singularity, asymptotic Westergaard
branch functions are omitted. Instead, `CohesiveHeavisideEnrichment` applies shifted
Heaviside jump modes strictly to cut-support vertices **behind** the crack front:

$$\mathbf{u}_h(\mathbf{x}) = \sum_{I \in \mathcal{N}} N_I(\mathbf{x})\mathbf{u}_I + \sum_{J \in \mathcal{N}_{\text{coh}}} N_J(\mathbf{x})\frac{H(\phi(\mathbf{x})) - H(\phi(\mathbf{x}_J))}{2}\mathbf{a}_J,$$

$$\mathcal{N}_{\text{coh}} = \left\{ J \in \mathcal{N} : |\Omega_J^+| > \epsilon_s |\Omega_J|,\; |\Omega_J^-| > \epsilon_s |\Omega_J|,\; \psi(\mathbf{x}_J) < -\epsilon_{\text{snap}} h_J \right\}.$$

Leaving vertices at or ahead of the crack front ($\psi(\mathbf{x}_J) \ge -\epsilon_{\text{snap}} h_J$)
unenriched enforces exact kinematic closure $\llbracket \mathbf{u}_h \rrbracket = \mathbf{0}$ at
the cohesive tip while allowing smooth opening across the wake ($\psi < 0$).

### 2.3 Kink-Bisector Level Sets, Non-Local Hoop-Stress Kinking, & History Transfer

- **Kink-Vertex Angle-Bisector Rule (`EvolvingCrack2D`)**: At interior polyline vertices
  $\mathbf{v}_k$ where the crack deflects, the effective normal $\hat{\mathbf{n}}_k \propto \mathbf{n}_{k-1} + \mathbf{n}_k$
  sets $\phi(\mathbf{x}) = \operatorname{sgn}((\mathbf{x} - \mathbf{v}_k)\cdot \hat{\mathbf{n}}_k)\|\mathbf{x} - \mathbf{v}_k\|$,
  eliminating spurious $\phi = 0$ sign flips in the exterior wedge of curved cracks.
- **Wells–Sluys Non-Local Hoop-Stress Kinking (`direction_mode="max_hoop_stress"`)**:
  Ahead-of-tip Cauchy stresses ($\psi > 0$) are smoothed with a Gaussian kernel
  $w_q = \exp(-r_q^2 / (2 l_s^2))\,\text{JxW}_q$ ($l_s = 1.5 h_{\text{front}}$); the crack
  advances orthogonally to the maximum principal tensile stress eigenvector.
- **Bound-Preserving Cohesive State Transfer (`transfer_xfem_cohesive_state`)**:
  When $\delta_{\text{front}} \ge \delta_0$ triggers `.advance(Delta_a)`:
  1. Unchanged cut cells retain their exact historical $(\kappa, d)$ arrays bit-for-bit.
  2. Re-subdivided pre-existing wake segments ($\psi_{\text{old}}(\mathbf{x}_q^{\text{new}}) \le 0$)
     project state via convex inverse-distance weights clamped to donor min/max bounds and
     `law.sanitize_projected_state` ($0 \le d \le d_{\text{upper}}(\kappa)$).
  3. Newly created crack surface ($\psi_{\text{old}}(\mathbf{x}_q^{\text{new}}) > 0$) receives
     virgin undamaged `law.init_state` ($\kappa = 0, d = 0$).
- **Distributed SPMD Collective Lockstep (`DistributedEvolvingCohesiveCrackProblem`)**:
  All ranks evaluate canonical `(global_cell_id, q_idx)`-ordered front openings via collective
  `mpi_allgather`, advance their local `EvolvingCrack2D`/`3D` copies identically, and handle
  zero-cut ranks seamlessly as cracks cross subdomain boundaries.

---

## 3. Running the Example

From the repository root (`/home/ballarmk/dev/femx`):

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.20 MPLBACKEND=Agg \
  /home/ballarmk/dev/femx/.venv/bin/python examples/16_evolving_cohesive_xfem_cracks/run.py
```

Outputs written to `examples/16_evolving_cohesive_xfem_cracks/figures/`:
- `cohesive_xfem_2d_propagation_and_parity.png` (220 DPI 4-panel 2D diagnostic summary)
- `cohesive_xfem_3d_front_evolution.png` (220 DPI 3-panel 3D front & load-response summary)
- `evolving_cohesive_crack_metrics.json` (machine-readable quantitative metrics)

---

## 4. Quantitative Results

### 4.1 Part A.1 — 2D Displacement-Controlled Coplanar Cohesive Crack Growth

| Step | Grip Opening $2u_{\text{grip}}$ [$\mu$m] | Reaction $F_y$ [N/mm] | Pre-Advance $\delta_{\text{front}}/\delta_0$ | Extended? | Crack Length $a$ [mm] | Max Damage $d_{\max}$ | Enriched System DOFs | Newton Iters |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 3.60 | 33.65 | 0.127 | `False` | 3.90 | 0.0000 | 48 | 1 |
| 2 | 6.40 | 59.81 | 0.226 | `False` | 3.90 | 0.0000 | 48 | 1 |
| 3 | 40.00 | 310.90 | 11.447 | `True` | 6.50 | 0.9530 | 52 | 4 |
| 4 | 64.00 | 268.01 | 51.718 | `True` | 9.10 | 0.9895 | 56 | 4 |

- **Sub-threshold stationarity**: Steps 1 and 2 remain below $\delta_0 = 1.00\,\mu\text{m}$
  ($\delta_{\text{front}}/\delta_0 = 0.127$ and $0.226$), keeping $\Delta a = 0$, $d_{\max} = 0$,
  and converging in 1 linear Newton step.
- **Initiation & post-peak softening**: At Step 3 ($2u_{\text{grip}} = 40\,\mu\text{m}$),
  $\delta_{\text{front}} > \delta_0$ triggers cohesive crack extension across the $x = 6.0\,\text{mm}$
  mid-plane ($a = 3.90 \to 6.50\,\text{mm}$) at peak structural reaction $F_y = 310.90\,\text{N/mm}$.
  Step 4 ($64\,\mu\text{m}$) drives a second extension to $a = 9.10\,\text{mm}$ accompanied by
  post-peak structural softening ($F_y = 268.01\,\text{N/mm}$, $d_{\max} = 0.9895$).

### 4.2 Part A.2 — 2-Rank `femx.distributed` Cross-Subdomain Parity & Part A.3 — Mixed-Mode Kinking

- **Cross-rank zero-to-cut transition**: With the domain partitioned at $x = 6.0\,\text{mm}$ on
  `InProcessCommGroup(size=2)`, Rank 1 starts with **0 cut elements** and transitions dynamically
  to **1 cut element** when the crack advances from $3.90\,\text{mm}$ to $6.50\,\text{mm}$.
- **Numerical agreement**: Crack-front signed distance lockstep error across ranks is identically
  $\|\psi_{\text{rank 0}} - \psi_{\text{rank 1}}\|_\infty = 0.0$, and maximum relative global
  displacement error against single-process `EvolvingCohesiveCrackProblem` is
  $\|\mathbf{u}_{\text{dist}} - \mathbf{u}_{\text{sp}}\|_2 / \|\mathbf{u}_{\text{sp}}\|_2 = 7.07\times 10^{-12}$
  ($2.62\times 10^{-15}$ after cross-rank propagation).
- **Mixed-mode curved kinking (`Part A.3`)**: Adding antisymmetric shear grip displacement
  ($u_x = \pm 22\,\mu\text{m}$, $u_y = \pm 32\,\mu\text{m}$) with `direction_mode="max_hoop_stress"`
  deflects the crack by $\theta_1 = -18.23^\circ$ on the first advance and curves smoothly through
  `[[-0.2, 3.12], [3.9, 3.12], [6.180, 2.369], [8.521, 1.842]]` mm.

![2D Cohesive XFEM Propagation, Process Zone, Kinking, and 2-Rank Parity](figures/cohesive_xfem_2d_propagation_and_parity.png)

### 4.3 Part B — 3D Evolving Cohesive XFEM Crack (`EvolvingCrack3D`)

| Step | Grip Opening $2u_z$ [$\mu$m] | 3D Reaction $F_z$ [N] | Pre-Advance $\delta_{\text{front}}/\delta_0$ | Extended? | Mean Front $\bar{a}$ [mm] | Cohesive Area $|\Gamma_c|$ [mm$^2$] | Max Damage $d_{\max}$ | Newton Iters |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 3.60 | 57.59 | 0.108 | `False` | 3.90 | 7.80 | 0.0000 | 1 |
| 2 | 40.00 | 592.25 | 3.206 | `True` | 6.50 | 13.00 | 0.9134 | 6 |
| 3 | 64.00 | 556.71 | 45.907 | `True` | 9.10 | 18.20 | 0.9884 | 4 |

![3D Cohesive XFEM Interface and Advancing Front](figures/cohesive_xfem_3d_front_evolution.png)
