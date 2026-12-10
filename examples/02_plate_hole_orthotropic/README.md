# Example 02 — Infinite Plate with a Circular Hole: Isotropic vs Orthotropic Composite

This example solves the classic Kirsch/Lekhnitskii stress-concentration benchmark for a thin plate with a central circular hole of radius $a$ under remote uniaxial tension $\sigma_0$ using a mapped, radially graded curved `Q2` quadrilateral mesh in `femx`. It compares an **isotropic aluminum alloy** (`LinearElasticity`) against a **unidirectional carbon/epoxy composite** (`LinearElasticity.orthotropic`) with $0^\circ$ fibers aligned along the loading axis, quantifying the dramatic $>2.3\times$ amplification of the stress concentration factor $K_t$ caused by high longitudinal-to-shear anisotropy ($E_x / G_{xy} = 28$).

![Problem Schematic](figures/problem_schematic.png)

---

## 1. Physical Model & Governing Equations

By double reflection symmetry across $x = 0$ and $y = 0$, the full plate $[-W, W]\times[-H, H] \setminus B_a(0)$ is reduced to the first-quadrant domain:
$$\Omega = \left\{(x, y) \in [0, W] \times [0, H] : x^2 + y^2 \ge a^2\right\}, \qquad W = H = 24a.$$
Choosing $W = H = 24a \gg a$ keeps finite-plate boundary effects below $\sim 0.5\%$ (isotropic) and $\sim 1.5\%$ (orthotropic, whose stress decay length along the fiber axis scales with $\beta_1 a \approx 5.18a$).

### Strong Form & Weak Form (2D Plane-Stress Linear Elasticity)
Find $\mathbf{u} = (u_x, u_y)^\top : \Omega \to \mathbb{R}^2$ solving static equilibrium with zero body force:
$$-\nabla \cdot \boldsymbol{\sigma}(\mathbf{u}) = \mathbf{0} \quad \text{in } \Omega, \qquad \boldsymbol{\varepsilon}(\mathbf{u}) = \frac{1}{2}\left(\nabla\mathbf{u} + (\nabla\mathbf{u})^\top\right).$$
The corresponding variational weak form seeks $\mathbf{u} \in V_0$ (satisfying the homogeneous symmetry Dirichlet conditions) such that:
$$\int_{\Omega} \boldsymbol{\sigma}(\mathbf{u}) : \boldsymbol{\varepsilon}(\mathbf{v})\,d\Omega = \int_{\Gamma_{x=W}} \sigma_0 v_x\,d\Gamma \qquad \forall \mathbf{v} \in V_0.$$

### Constitutive Laws (Plane Stress)

1. **Isotropic Aluminum Alloy** ($E = 70\ \mathrm{GPa}$, $\nu = 0.30$):
   $$\begin{pmatrix} \sigma_{xx} \\ \sigma_{yy} \\ \tau_{xy} \end{pmatrix} = \frac{E}{1 - \nu^2} \begin{pmatrix} 1 & \nu & 0 \\ \nu & 1 & 0 \\ 0 & 0 & \frac{1 - \nu}{2} \end{pmatrix} \begin{pmatrix} \varepsilon_{xx} \\ \varepsilon_{yy} \\ 2\varepsilon_{xy} \end{pmatrix}.$$

2. **Orthotropic Unidirectional Carbon/Epoxy** ($0^\circ$ fibers along $x$: $E_x = 140\ \mathrm{GPa}$, $E_y = 10\ \mathrm{GPa}$, $\nu_{xy} = 0.30$, $G_{xy} = 5\ \mathrm{GPa}$; minor Poisson's ratio $\nu_{yx} = \nu_{xy} E_y / E_x = 0.0214$):
   $$\begin{pmatrix} \sigma_{xx} \\ \sigma_{yy} \\ \tau_{xy} \end{pmatrix} = \frac{1}{1 - \nu_{xy}\nu_{yx}} \begin{pmatrix} E_x & \nu_{xy} E_y & 0 \\ \nu_{xy} E_y & E_y & 0 \\ 0 & 0 & (1 - \nu_{xy}\nu_{yx}) G_{xy} \end{pmatrix} \begin{pmatrix} \varepsilon_{xx} \\ \varepsilon_{yy} \\ 2\varepsilon_{xy} \end{pmatrix}.$$

### Boundary Conditions
- **Left symmetry plane ($x = 0,\ y \in [a, H]$)**: Roller constraint $u_x = 0$, zero tangential traction $\tau_{xy} = 0$.
- **Bottom symmetry plane ($y = 0,\ x \in [a, W]$)**: Roller constraint $u_y = 0$, zero tangential traction $\tau_{xy} = 0$.
- **Right loaded boundary ($x = W$)**: Uniform remote uniaxial tension $\bar{\mathbf{t}} = (\sigma_0, 0)^\top$ with $\sigma_0 = 100\ \mathrm{MPa}$ via `NeumannBC.on_boundary`.
- **Hole rim ($r = a$) and top boundary ($y = H$)**: Traction-free ($\boldsymbol{\sigma}\mathbf{n} = \mathbf{0}$).

---

## 2. Analytical Solutions (Kirsch 1898 & Lekhnitskii 1968)

### Isotropic Kirsch Solution
On the traction-free hole rim $r = a$ (polar angle $\theta$ measured from the $+x$ load axis) and along the net section $x = 0$ ($y \ge a$):
$$\sigma_{\theta\theta}^{\mathrm{iso}}(a, \theta) = \sigma_0(1 - 2\cos 2\theta), \qquad \sigma_{xx}^{\mathrm{iso}}(0, y) = \sigma_0\left(1 + \frac{1}{2}\frac{a^2}{y^2} + \frac{3}{2}\frac{a^4}{y^4}\right).$$
Thus the isotropic stress concentration factor at the hole crown $(0, a)$ is $K_t^{\mathrm{iso}} = 3.0$, while the side $(a, 0)$ experiences compression $\sigma_{yy}(a, 0) = -\sigma_0$.

### Orthotropic Lekhnitskii Solution
Define the dimensionless orthotropy invariants:
$$k = \sqrt{\frac{E_x}{E_y}} = \sqrt{14} \approx 3.7417, \qquad n = \sqrt{2\left(\sqrt{\frac{E_x}{E_y}} - \nu_{xy}\right) + \frac{E_x}{G_{xy}}} \approx 5.9062.$$
The exact hoop stress along the circular hole rim $r = a$ for uniaxial tension $\sigma_0$ along the principal fiber axis $x$ is:
$$\sigma_{\theta\theta}^{\mathrm{ortho}}(a, \theta) = \sigma_0\,\frac{-k\cos^2\theta + (1 + n)\sin^2\theta}{\sin^4\theta + (n^2 - 2k)\sin^2\theta\cos^2\theta + k^2\cos^4\theta},$$
giving the crown stress concentration factor and side compression:
$$K_t^{\mathrm{ortho}} = \frac{\sigma_{xx}(0, a)}{\sigma_0} = 1 + \sqrt{2\left(\sqrt{\frac{E_x}{E_y}} - \nu_{xy}\right) + \frac{E_x}{G_{xy}}} = 6.9062, \qquad \frac{\sigma_{yy}(a, 0)}{\sigma_0} = -\frac{1}{k} = -0.2673.$$
Because the composite's low shear modulus ($G_{xy} \ll E_x$) resists redistributing load around the cutout, peak axial stress at $(0, a)$ jumps by $2.30\times$ relative to an isotropic plate while the shear-lag transfer zone stretches far downstream along the fiber direction $x$.

---

## 3. Finite Element Discretization

- **Mapped curved `Q2` mesh**: A single-block structured 9-node biquadratic (`CellType.QUAD`, `degree=2`) mesh with $n_r = 36$ exponentially graded radial layers ($\beta = 4.6$, concentrating fine elements at $r = a$) and $n_\theta = 40$ angular elements ($1{,}440$ elements, $5{,}913$ nodes, $11{,}826$ DOFs).
- **Exact isoparametric hole geometry**: Midside nodes on $r = a$ are placed directly on the circle $x^2 + y^2 = a^2$ ($\max |r - a| = 1.11 \times 10^{-16}$).
- **Jacobian verification**: Strictly positive element Jacobians across all quadrature points ($\det(J) \in [2.98 \times 10^{-4},\, 1.36]$).
- **Solver & post-processing**: `femx.SolverConfig(method="auto", rtol=1e-11, atol=1e-13)` (CG+preconditioner converging in ~221 iterations to residual $\sim 3.5 \times 10^{-9}$) with global `consistent_l2` nodal stress/strain projection.

---

## 4. Results & Quantitative Verification

### Isotropic Stress & Strain Fields and Graded Q2 Mesh
![Isotropic Stress and Strain Fields](figures/isotropic_stress_strain.png)

### Isotropic vs Orthotropic Composite Stress Concentration Comparison
![Isotropic vs Orthotropic Comparison](figures/orthotropic_comparison.png)

### Angular Hole-Rim & Radial Net-Section Verification vs Analytical Theory
![Stress Concentration Profiles](figures/stress_profiles.png)

### Quantitative Verification Table ($W = H = 24a$, $11{,}826$ DOFs)

| Material / Metric | FEA (`femx` Q2) | Infinite-Plate Exact | Difference (finite plate) |
| :--- | :---: | :---: | :---: |
| **Isotropic Aluminum** — Crown $K_t = \sigma_{xx}(0, a)/\sigma_0$ | $3.0140$ | $3.0000$ *(Kirsch)* | $+0.47\%$ |
| **Isotropic Aluminum** — Side $\sigma_{yy}(a, 0)/\sigma_0$ | $-1.0115$ | $-1.0000$ *(Kirsch)* | $-1.15\%$ |
| **Isotropic Aluminum** — Hole-rim hoop RMSE ($\sigma_{\theta\theta}/\sigma_0$) | $0.0092$ | $0$ | — |
| **Carbon/Epoxy ($0^\circ$)** — Crown $K_t^{\mathrm{ortho}} = \sigma_{xx}(0, a)/\sigma_0$ | $7.0100$ | $6.9062$ *(Lekhnitskii)* | $+1.50\%$ |
| **Carbon/Epoxy ($0^\circ$)** — Side $\sigma_{yy}(a, 0)/\sigma_0$ | $-0.2734$ | $-0.2673$ *(Lekhnitskii)* | $-2.31\%$ |
| **Carbon/Epoxy ($0^\circ$)** — Hole-rim hoop RMSE ($\sigma_{\theta\theta}/\sigma_0$) | $0.0590$ | $0$ | — |
| **Anisotropy Amplification** — $K_t^{\mathrm{ortho}} / K_t^{\mathrm{iso}}$ | $2.326\times$ | $2.302\times$ | $+1.03\%$ |

---

## 5. How to Run

From the repository root:

```bash
JAX_PLATFORMS=cpu MPLBACKEND=Agg .venv/bin/python examples/02_plate_hole_orthotropic/run.py
```
