# Example 04: 2D Finite-Strain Hyperelasticity — Neo-Hookean Cook's Membrane

This example solves the classic tapered **Cook's membrane** benchmark under large upward shear loading using **finite-strain compressible Neo-Hookean hyperelasticity** in 2D plane strain on a structured biquadratic (**Q2**) quadrilateral mesh. A direct side-by-side comparison with small-strain `LinearElasticity` under the identical nominal dead load illustrates large-rotation geometry, nonlinear stiffening, and why finite-strain kinematics are essential at deflections exceeding $\sim 20\%$ of the span.

![Cook's membrane problem schematic](figures/problem_schematic.png)

---

## 1. Finite-Strain Kinematics, Constitutive Law & Weak Form

### Kinematics

Let $\mathbf{X} \in \Omega_0$ denote material coordinates in the undeformed reference configuration and $\mathbf{u}(\mathbf{X}) = \mathbf{x}(\mathbf{X}) - \mathbf{X}$ the displacement field. The **deformation gradient**, **local volume ratio (Jacobian)**, and **Green–Lagrange strain tensor** are:

$$\mathbf{F} = \mathbf{I} + \nabla_{\mathbf{X}} \mathbf{u}, \qquad J = \det(\mathbf{F}) > 0, \qquad \mathbf{E} = \frac{1}{2}\left(\mathbf{F}^T\mathbf{F} - \mathbf{I}\right).$$

Under **2D plane strain**, the out-of-plane stretch is constrained to $F_{zz} = 1$ with $F_{iz} = F_{zi} = 0$, so $J_{3\mathrm{D}} = \det(\mathbf{F}_{2\mathrm{D}}) = J$.

### Compressible Neo-Hookean Strain Energy & Stress Measures

`femx.Hyperelasticity(..., model="neo_hookean", formulation="plane_strain")` implements the compressible Neo-Hookean strain-energy density

$$W(\mathbf{F}) = \frac{\mu}{2}\left(\operatorname{tr}(\mathbf{F}^T\mathbf{F}) - d\right) - \mu \ln J + \frac{\lambda}{2}(\ln J)^2,$$

where $d = 2$ and the Lamé parameters are

$$\mu = \frac{E}{2(1 + \nu)}, \qquad \lambda = \frac{E\nu}{(1 + \nu)(1 - 2\nu)}.$$

Differentiating $W(\mathbf{F})$ yields the **first Piola–Kirchhoff stress tensor** $\mathbf{P}$ (force per unit *reference* area):

$$\mathbf{P}(\mathbf{F}) = \frac{\partial W}{\partial \mathbf{F}} = \mu\left(\mathbf{F} - \mathbf{F}^{-T}\right) + \lambda (\ln J)\,\mathbf{F}^{-T}.$$

Pushing forward to the deformed configuration gives the symmetric **Cauchy stress tensor** $\boldsymbol{\sigma}$ (true force per unit *current* area):

$$\boldsymbol{\sigma} = \frac{1}{J}\,\mathbf{P}\mathbf{F}^T = \frac{\mu}{J}\left(\mathbf{F}\mathbf{F}^T - \mathbf{I}\right) + \frac{\lambda \ln J}{J}\,\mathbf{I}.$$

In 2D plane strain ($F_{zz} = 1$, $(F^{-T})_{zz} = 1$), the out-of-plane Cauchy stress is exact:

$$\sigma_{zz} = \frac{1}{J} P_{zz} F_{zz} = \frac{\lambda \ln J}{J},$$

which enters the 3D plane-strain von Mises equivalent stress:

$$\sigma_{\mathrm{vM}} = \sqrt{\frac{1}{2}\Big[(\sigma_{xx} - \sigma_{yy})^2 + (\sigma_{yy} - \sigma_{zz})^2 + (\sigma_{zz} - \sigma_{xx})^2\Big] + 3\tau_{xy}^2}.$$

### Total-Lagrangian Equilibrium & Weak Form

In the reference configuration $\Omega_0$ with zero body force:

$$-\nabla_{\mathbf{X}} \cdot \mathbf{P}(\mathbf{F}(\mathbf{u})) = \mathbf{0} \quad \text{in } \Omega_0,$$

subject to:
- **Clamped left edge ($\Gamma_D = \{X = 0\}$):** $\mathbf{u} = \mathbf{0}$,
- **Upward nominal dead-load shear traction ($\Gamma_N = \{X = 48\}$):** $\mathbf{P}\mathbf{N} = \mathbf{t}_0 = (0,\,t_y)^T$,
- **Traction-free top and bottom edges:** $\mathbf{P}\mathbf{N} = \mathbf{0}$.

The nonlinear variational residual is: find $\mathbf{u} \in \mathcal{V}_0 = \{\mathbf{v} \in [H^1(\Omega_0)]^2 : \mathbf{v}|_{\Gamma_D} = \mathbf{0}\}$ such that

$$R(\mathbf{u}; \mathbf{v}) = \int_{\Omega_0} \nabla_{\mathbf{X}}\mathbf{v} : \mathbf{P}(\mathbf{F}(\mathbf{u}))\,d\Omega_0 - \int_{\Gamma_N} \mathbf{v} \cdot \mathbf{t}_0\,d\Gamma_0 = 0 \qquad \forall\,\mathbf{v} \in \mathcal{V}_0.$$

`femx` assembles the exact consistent tangent stiffness $K_{ab} = \frac{\partial R_a}{\partial u_b}$ via JAX automatic differentiation and solves $R(\mathbf{u}) = \mathbf{0}$ using `jetsci`'s damped Newton–Raphson solver with Armijo backtracking line search.

---

## 2. Geometry, Material & Discretization

| Parameter | Value | Description |
| :--- | :--- | :--- |
| Domain corners | $(0,0),\ (48,44),\ (48,60),\ (0,44)\text{ mm}$ | Exact trapezoidal area $A_0 = 1\,440.0\text{ mm}^2$, span $L = 48\text{ mm}$ |
| Material | $E = 240.0\text{ MPa}$, $\nu = 0.38$ | $\mu = 86.957\text{ MPa}$, $\lambda = 275.362\text{ MPa}$ |
| Nominal shear traction | $t_y = 10.00\text{ MPa}$ on $X = 48$ ($h_R = 16\text{ mm}$) | Total upward shear force $F_y = 160.00\text{ N/mm}$ |
| Mesh (`fx.Mesh` + `.to_quadratic()`) | $16 \times 16$ biquadratic **Q2** quads | $256$ cells, $1\,089$ nodes, $2\,178$ DOFs (eliminates Q1 shear locking) |
| Quadrature | $3 \times 3$ Gauss–Legendre | Exact integration for Q2 elements |
| Nonlinear solver | Newton–Raphson + Armijo line search (`CG + Chebyshev`) | Direct full-load solve from $\mathbf{u}_0 = \mathbf{0}$: $13$ Newton iters, rel. residual $9.76 \times 10^{-11}$ |
| Linear reference solver | `LinearElasticity(..., formulation="plane_strain")` | `CG + Chebyshev`: $219$ iters, rel. residual $8.62 \times 10^{-11}$ |

---

## 3. Results & Physical Interpretation

### Large Deformation: Neo-Hookean vs Linear Elasticity

Under $F_y = 160\text{ N/mm}$, the membrane swings upward by more than $22\%$ of its horizontal span and rotates the tip edge by $+22.5^\circ$:

- **Geometric stiffening:** As the tapered panel deflects upward and retracts horizontally ($u_x(C) = -10.13\text{ mm}$), the effective bending lever arm shortens and membrane tension carries a larger fraction of the load. Consequently, the Neo-Hookean vertical tip deflection ($u_y(C) = 10.77\text{ mm}$) is **$25.74\%$ stiffer** than small-strain linear elasticity ($u_y(C) = 14.50\text{ mm}$).
- **Objectivity under finite rotation:** Small-strain kinematics approximate rigid rotation linearly, causing the right tip edge $B \to C$ (original length $16.00\text{ mm}$) to spuriously elongate to $18.82\text{ mm}$ ($+17.6\%$). By contrast, finite-strain Neo-Hookean kinematics preserve physical edge geometry ($16.72\text{ mm}$ under $+22.49^\circ$ rotation).

![Neo-Hookean vs linear elasticity deformed shapes and load-deflection curve](figures/deformed_vs_linear.png)

### Cauchy Stress Tensor on the Deformed Configuration

Plotting the true Cauchy stresses on $\mathbf{x} = \mathbf{X} + \mathbf{u}$ reveals:
- Compression ($\sigma_{xx} < 0$) along the upper clamped edge and tension ($\sigma_{xx}, \sigma_{yy} > 0$) along the swept lower diagonal fiber,
- Strong positive shear stress $\tau_{xy}$ channeling from the loaded right edge down toward the lower-left clamped base, and
- Peak von Mises stress concentrated at the re-entrant top-left clamped corner $D = (0, 44)$ (where the clamped-to-free boundary transition produces a classical elastic corner singularity).

![Cauchy stress components on deformed configuration](figures/cauchy_stress_components.png)

### Green–Lagrange Finite Strain & Local Volume Ratio $J = \det(\mathbf{F})$

- $E_{xx}$ and $E_{yy}$ reach finite magnitudes ($\sim 10$–$22\%$), well beyond the small-strain regime.
- The local volume ratio $J = \det(\mathbf{F})$ remains strictly positive everywhere ($J \in [0.8373, 1.0446]$ at all Gauss points; net deformed area $1\,449.75\text{ mm}^2$, $+0.677\%$ volume expansion), exhibiting local compression ($J < 1$) near the compressed upper-left clamped corner and local dilation ($J > 1$) along the tensile lower-right flank.

![Green-Lagrange strains and Jacobian J on deformed configuration](figures/finite_strain_and_jacobian.png)

---

## 4. Quantitative Verification Summary

| Metric | Neo-Hookean (Finite Strain) | Linear Elasticity (Small Strain) | Notes |
| :--- | :---: | :---: | :--- |
| Solver convergence | `True` ($13$ Newton iters, $2\,498$ CG iters) | `True` ($219$ CG iters) | Direct full-load solve from $\mathbf{u}_0 = \mathbf{0}$ |
| Relative residual | $9.758 \times 10^{-11}$ | $8.615 \times 10^{-11}$ | Both below $10^{-10}$ |
| Reaction force balance $\|\mathbf{F}_{\text{ext}} + \mathbf{R}\|$ | $5.85 \times 10^{-13}\text{ N/mm}$ | — | Machine-precision static equilibrium ($F_y = 160.0000$) |
| Tip $C(48, 60)$ vertical displacement $u_y$ | $+10.7680\text{ mm}$ ($22.43\%$ of span) | $+14.4997\text{ mm}$ ($30.21\%$ of span) | $-25.74\%$ nonlinear geometric stiffening |
| Tip $C(48, 60)$ horizontal displacement $u_x$ | $-10.1276\text{ mm}$ | $-10.6908\text{ mm}$ | Leftward swing/retraction |
| Tip edge $B \to C$ deformed length ($L_0 = 16\text{ mm}$) | $16.717\text{ mm}$ (rot $+22.49^\circ$) | $18.822\text{ mm}$ (rot $+24.85^\circ$) | Linear model suffers spurious rotational stretching |
| Reference $\to$ deformed area | $1\,440.000 \to 1\,449.748\text{ mm}^2$ | — | Net area change $+0.677\%$; exact $A_0 = 1\,440.0$ |
| Local Jacobian $J = \det(\mathbf{F})$ (quad / nodal) | $[0.8373,\ 1.0446]$ / $[0.7410,\ 1.0450]$ | — | Strictly $J > 0$ at every quadrature point |
| Cauchy $\sigma_{xx}$ (quad / nodal, MPa) | $[-94.06,\ +13.89]$ / $[-148.65,\ +13.90]$ | — | Peak magnitude at clamped corner $D(0,44)$ |
| Cauchy $\sigma_{yy}$ (quad / nodal, MPa) | $[-51.26,\ +23.66]$ / $[-94.34,\ +24.05]$ | — | Tension along lower-right flank |
| Cauchy $\tau_{xy}$ (quad / nodal, MPa) | $[-15.87,\ +16.19]$ / $[-15.95,\ +16.34]$ | — | Shear transfer across tapered web |
| Plane-strain $\sigma_{\mathrm{vM}}$ (quad / nodal, MPa) | $[0.69,\ 40.03]$ / $[0.15,\ 49.43]$ | — | Includes exact $\sigma_{zz} = (\lambda\ln J)/J$ |
| Green–Lagrange $E_{xx}, E_{yy}, E_{xy}$ (nodal) | $[-0.222, +0.041]$, $[-0.016, +0.115]$, $[-0.068, +0.101]$ | — | Genuine finite-strain regime |

---

## 5. How to Run

From the repository root:

```bash
# CPU execution (headless)
JAX_PLATFORMS=cpu MPLBACKEND=Agg .venv/bin/python examples/04_hyperelastic_cook/run.py

# CUDA GPU execution (headless)
MPLBACKEND=Agg .venv/bin/python examples/04_hyperelastic_cook/run.py
```
