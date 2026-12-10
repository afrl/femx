# Example 01 — 2D Timoshenko Cantilever Beam under Parabolic Tip Shear

This example solves a classic 2D plane-stress linear elasticity benchmark — a cantilever beam loaded by a parabolic tip shear traction — using 9-node biquadratic (`Q2`) quadrilateral elements in `femx`, and verifies displacements, Cauchy stresses, strains, and optimal $O(h^3)$ / $O(h^2)$ convergence rates against the exact Timoshenko/Airy stress-function analytical solution.

![Problem Schematic](figures/problem_schematic.png)

---

## 1. Physical Model & Governing Equations

Consider a homogeneous, isotropic elastic beam occupying the rectangular domain $\Omega = [0, L] \times [-c, c]$ with length $L = 4.0\ \mathrm{m}$, height $H = 2c = 1.0\ \mathrm{m}$, unit out-of-plane thickness, and second moment of area $I = H^3 / 12 = \tfrac{2}{3}c^3$.

### Strong Form (2D Linear Elasticity, Zero Body Force)
Find the displacement field $\mathbf{u} = (u_x, u_y)^\top : \Omega \to \mathbb{R}^2$ satisfying static equilibrium:
$$-\nabla \cdot \boldsymbol{\sigma}(\mathbf{u}) = \mathbf{0} \quad \text{in } \Omega,$$
where the infinitesimal strain tensor is
$$\boldsymbol{\varepsilon}(\mathbf{u}) = \frac{1}{2}\left(\nabla\mathbf{u} + (\nabla\mathbf{u})^\top\right) = \begin{pmatrix} \varepsilon_{xx} & \varepsilon_{xy} \\ \varepsilon_{xy} & \varepsilon_{yy} \end{pmatrix}, \qquad \gamma_{xy} = 2\varepsilon_{xy}.$$

### Plane-Stress Constitutive Law
Under plane-stress conditions ($\sigma_{zz} = \tau_{xz} = \tau_{yz} = 0$) for an isotropic linear elastic material with Young's modulus $E = 200\ \mathrm{GPa}$ and Poisson's ratio $\nu = 0.30$ (shear modulus $G = \frac{E}{2(1+\nu)} = 76.92\ \mathrm{GPa}$):
$$\begin{pmatrix} \sigma_{xx} \\ \sigma_{yy} \\ \tau_{xy} \end{pmatrix} = \frac{E}{1 - \nu^2} \begin{pmatrix} 1 & \nu & 0 \\ \nu & 1 & 0 \\ 0 & 0 & \frac{1 - \nu}{2} \end{pmatrix} \begin{pmatrix} \varepsilon_{xx} \\ \varepsilon_{yy} \\ \gamma_{xy} \end{pmatrix}.$$
The plane-stress von Mises equivalent stress is
$$\sigma_{\mathrm{vM}} = \sqrt{\sigma_{xx}^2 - \sigma_{xx}\sigma_{yy} + \sigma_{yy}^2 + 3\tau_{xy}^2}.$$

### Weak Form
Let $V_g = \{\mathbf{u} \in [H^1(\Omega)]^2 : \mathbf{u}|_{\Gamma_D} = \mathbf{u}_D\}$ and $V_0 = \{\mathbf{v} \in [H^1(\Omega)]^2 : \mathbf{v}|_{\Gamma_D} = \mathbf{0}\}$. Multiply the strong form by a test function $\mathbf{v} \in V_0$ and integrate by parts:
$$\int_{\Omega} \boldsymbol{\sigma}(\mathbf{u}) : \boldsymbol{\varepsilon}(\mathbf{v})\,d\Omega = \int_{\Gamma_N} \bar{\mathbf{t}} \cdot \mathbf{v}\,d\Gamma \qquad \forall \mathbf{v} \in V_0.$$

---

## 2. Boundary Conditions & Exact Timoshenko / Airy Solution

For a downward total tip shear force $P = 10\ \mathrm{MN/m}$ applied at $x = L$, the exact Airy stress field is:
$$\sigma_{xx}(x, y) = \frac{P(L - x)y}{I}, \qquad \sigma_{yy}(x, y) = 0, \qquad \tau_{xy}(x, y) = -\frac{P}{2I}(c^2 - y^2).$$
Integrating the plane-stress strain-displacement relations with the kinematic fixity conditions $u_x(0, 0) = u_x(0, \pm c) = 0$ and $u_y(0, 0) = 0$ yields the exact Timoshenko displacement field:
$$u_x(x, y) = \frac{P y}{6 E I}\Big[(6L - 3x)x + (2 + \nu)(y^2 - c^2)\Big],$$
$$u_y(x, y) = -\frac{P}{6 E I}\Big[3\nu y^2(L - x) + (4 + 5\nu)c^2 x + (3L - x)x^2\Big].$$
At the free tip centerline $(L, 0)$, the exact deflection decomposes into classical Euler-Bernoulli bending plus transverse shear deformation:
$$u_y(L, 0) = \underbrace{-\frac{P L^3}{3 E I}}_{-12.800\ \mathrm{mm}} \underbrace{-\frac{(4 + 5\nu) P c^2 L}{6 E I}}_{-0.550\ \mathrm{mm}} = -13.350\ \mathrm{mm}.$$

The boundary conditions imposed in `femx` are:
- **Left support ($\Gamma_D$: $x = 0$)**: Essential Timoshenko-end Dirichlet BC $\mathbf{u}(0, y) = \mathbf{u}_{\mathrm{exact}}(0, y)$, eliminating Saint-Venant boundary-layer artifacts so the Airy solution is exact throughout $\Omega$.
- **Right loaded tip ($\Gamma_N$: $x = L$)**: Parabolic downward shear traction $\bar{\mathbf{t}}(L, y) = (0,\, -\tfrac{P}{2I}(c^2 - y^2))^\top$ applied via `NeumannBC.on_boundary`.
- **Top & bottom surfaces ($y = \pm c$)**: Homogeneous natural traction-free BCs ($\boldsymbol{\sigma}\mathbf{n} = \mathbf{0}$).

---

## 3. Finite Element Discretization

- **Element family**: 9-node biquadratic Lagrange quadrilaterals (`CellType.QUAD`, `degree=2`, $3\times 3$ Gauss quadrature) via `femx.rectangle_quad`.
- **Primary mesh**: $48 \times 12 = 576$ `Q2` elements, $2{,}425$ nodes, $4{,}850$ DOFs (exact $1:1$ element aspect ratio, $h = 1/12\ \mathrm{m}$).
- **Linear solver**: `femx.SolverConfig(method="auto", rtol=1e-12, atol=1e-14)` (symmetric CG with preconditioning in `float64`).
- **Stress & strain recovery**: Quadrature-point evaluation via `sol.compute_derived(...)` and global consistent-mass $L^2$ nodal projection (`consistent_l2`).

---

## 4. Results & Quantitative Verification

### Displacement Field & Deformed Configuration
![Displacement and Deformed Shape](figures/displacement_and_deformed.png)

### Cauchy Stress Components & Von Mises Stress
![Stress Components](figures/stress_components.png)

### Strain Field & Midspan Cross-Section Stress Verification
![Strain and Cross-Section Verification](figures/strain_and_verification.png)

### Primary Mesh Verification ($48 \times 12$ Q2, $4{,}850$ DOFs)

| Quantity | FEA (`femx` Q2) | Analytical (Timoshenko) | Relative Error |
| :--- | :---: | :---: | :---: |
| Tip deflection $u_y(L, 0)$ | $-13.349996\ \mathrm{mm}$ | $-13.350000\ \mathrm{mm}$ | $2.93 \times 10^{-7}$ |
| Euler-Bernoulli tip deflection (bending only) | — | $-12.800000\ \mathrm{mm}$ | *(shear adds $+4.30\%$)* |
| Max bending stress $\sigma_{xx}(0, +c)$ | $239.978\ \mathrm{MPa}$ | $240.000\ \mathrm{MPa}$ | $8.97 \times 10^{-5}$ |
| Midspan peak shear $\tau_{xy}(L/2, 0)$ | $-15.088\ \mathrm{MPa}$ | $-15.000\ \mathrm{MPa}$ | $5.88 \times 10^{-3}$ |
| Max transverse normal stress $\|\sigma_{yy}\|$ | $0.066\ \mathrm{MPa}$ | $0\ \mathrm{MPa}$ | $2.76 \times 10^{-4}$ *(of $\sigma_{xx,\max}$)* |
| Global displacement $L^2$ relative error | $6.41 \times 10^{-7}$ | $0$ | $6.41 \times 10^{-7}$ |
| Global stress $L^2$ relative error | $5.20 \times 10^{-4}$ | $0$ | $5.20 \times 10^{-4}$ |

### Q2 Mesh Convergence Study

Because the exact displacement is cubic in $(x, y)$, biquadratic `Q2` elements attain the theoretically optimal $O(h^3)$ $L^2$ displacement rate and $O(h^2)$ $L^2$ stress rate:

| Mesh ($n_x \times n_y$) | DOFs | Element size $h$ [m] | $\|\mathbf{u}_h - \mathbf{u}\|_{L^2}/\|\mathbf{u}\|_{L^2}$ | Rate | $\|\boldsymbol{\sigma}_h - \boldsymbol{\sigma}\|_{L^2}/\|\boldsymbol{\sigma}\|_{L^2}$ | Rate |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $12 \times 3$ | $350$ | $0.3333$ | $4.44 \times 10^{-5}$ | — | $8.30 \times 10^{-3}$ | — |
| $24 \times 6$ | $1{,}274$ | $0.1667$ | $5.24 \times 10^{-6}$ | $3.08$ | $2.08 \times 10^{-3}$ | $2.00$ |
| $48 \times 12$ | $4{,}850$ | $0.0833$ | $6.41 \times 10^{-7}$ | $3.03$ | $5.20 \times 10^{-4}$ | $2.00$ |

---

## 5. How to Run

From the repository root (using CPU backend to run cleanly without GPU contention, or omit `JAX_PLATFORMS=cpu` for GPU execution):

```bash
JAX_PLATFORMS=cpu MPLBACKEND=Agg .venv/bin/python examples/01_cantilever_2d/run.py
```
