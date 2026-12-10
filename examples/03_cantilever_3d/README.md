# Example 03: 3D Cantilever Beam under Combined Bending & Torsional Shear (Hex8)

This example demonstrates **3D isotropic linear elasticity** in `femx` on a rectangular cantilever beam discretized with structured 8-node hexahedral (**Hex8**) elements. By applying a combined vertical shear and twisting traction on the free end, the solution exhibits four simultaneous, genuinely 3D structural mechanics phenomena:

1. **Cantilever bending** ($\sigma_{xx}$ tension/compression along top and bottom fibers),
2. **Asymmetric combined shear** ($\tau_{xy}$ superposing parabolic transverse bending shear and antisymmetric torsional shear),
3. **Saint-Venant torsion with root warping restraint** ($\tau_{xz}$ and axial twist $\theta_x$), and
4. **3D Poisson anticlastic curvature** ($\varepsilon_{yy}, \varepsilon_{zz} \approx -\nu \varepsilon_{xx}$, causing the stretched top face to narrow laterally and the compressed bottom face to widen into a saddle shape).

![Problem schematic](figures/problem_schematic.png)

---

## 1. Governing Equations & Constitutive Law

### Strong Form (3D Linear Elasticity)

On the beam domain $\Omega = [0, L] \times [-H/2, H/2] \times [-W/2, W/2]$ with zero body force ($\mathbf{b} = \mathbf{0}$), the displacement field $\mathbf{u} = (u_x, u_y, u_z) : \Omega \to \mathbb{R}^3$ satisfies static equilibrium:

$$-\nabla \cdot \boldsymbol{\sigma}(\mathbf{u}) = \mathbf{0} \quad \text{in } \Omega.$$

Under infinitesimal kinematics, the symmetric strain tensor is

$$\boldsymbol{\varepsilon}(\mathbf{u}) = \frac{1}{2}\left(\nabla\mathbf{u} + (\nabla\mathbf{u})^T\right),$$

and isotropic 3D Hooke's law relates stress to strain via the Lamé parameters $\lambda, \mu$ (with shear modulus $G = \mu$):

$$\boldsymbol{\sigma}(\mathbf{u}) = \mathbb{C} : \boldsymbol{\varepsilon}(\mathbf{u}) = \lambda\,\operatorname{tr}(\boldsymbol{\varepsilon})\,\mathbf{I} + 2\mu\,\boldsymbol{\varepsilon},$$

$$\mu = G = \frac{E}{2(1 + \nu)}, \qquad \lambda = \frac{E\nu}{(1 + \nu)(1 - 2\nu)}.$$

The von Mises equivalent stress in 3D is

$$\sigma_{\mathrm{vM}} = \sqrt{\frac{1}{2}\Big[(\sigma_{xx} - \sigma_{yy})^2 + (\sigma_{yy} - \sigma_{zz})^2 + (\sigma_{zz} - \sigma_{xx})^2\Big] + 3\left(\tau_{xy}^2 + \tau_{yz}^2 + \tau_{xz}^2\right)}.$$

### Boundary Conditions

- **Clamped root ($\Gamma_D = \{x = 0\}$):**
  $$\mathbf{u}(0, y, z) = \mathbf{0}.$$
- **Combined shear + torsional couple ($\Gamma_N = \{x = L\}$):**
  $$\boldsymbol{\sigma}\mathbf{n} = \mathbf{t}(L, y, z) = \begin{bmatrix} 0 \\ -t_0 - \alpha z \\ +\alpha y \end{bmatrix}.$$
  Integrating $\mathbf{t}$ over the rectangular cross-section $A = H W$ yields exact static resultants:
  $$F_y = \int_{-W/2}^{W/2}\int_{-H/2}^{H/2} (-t_0 - \alpha z)\,dy\,dz = -t_0 H W, \qquad F_z = 0,$$
  $$M_x = \int_{-W/2}^{W/2}\int_{-H/2}^{H/2} \big(y\,t_z - z\,t_y\big)\,dy\,dz = \alpha (I_z + I_y) = \alpha\,\frac{HW(H^2 + W^2)}{12},$$
  producing a positive right-hand twist around $+x$ together with a downward tip load $F_y < 0$ (whose zero-traction center shifts laterally to $z = -t_0/\alpha$).
- **Traction-free lateral faces ($\Gamma_{\text{free}}$):** $\boldsymbol{\sigma}\mathbf{n} = \mathbf{0}$ on $y = \pm H/2$ and $z = \pm W/2$.

### Weak (Variational) Form

Find $\mathbf{u} \in \mathcal{V}_0 = \{\mathbf{v} \in [H^1(\Omega)]^3 : \mathbf{v}|_{\Gamma_D} = \mathbf{0}\}$ such that for all test functions $\mathbf{v} \in \mathcal{V}_0$:

$$\int_{\Omega} \boldsymbol{\varepsilon}(\mathbf{v}) : \mathbb{C} : \boldsymbol{\varepsilon}(\mathbf{u})\,d\Omega = \int_{\Gamma_N} \mathbf{v} \cdot \mathbf{t}\,d\Gamma.$$

---

## 2. Geometry, Material & Discretization

| Parameter | Value | Description |
| :--- | :--- | :--- |
| Beam dimensions $(L, H, W)$ | $(400, 80, 60)\text{ mm}$ | Slenderness $L/H = 5$, section aspect ratio $H/W = 4/3$ |
| Material (Al 6061-T6) | $E = 70\,000\text{ MPa}$, $\nu = 0.33$ | Shear modulus $G = 26\,315.8\text{ MPa}$ |
| Traction parameters | $t_0 = 2.0\text{ MPa}$, $\alpha = 0.25\text{ MPa/mm}$ | $F_y = -9.60\text{ kN}$, $M_x = 1\,000\text{ N}\cdot\text{m}$ |
| Mesh (`fx.box_hex`) | $30 \times 8 \times 8$ Hex8 (`degree=1`) | $1\,920$ elements, $2\,511$ nodes, $7\,533$ DOFs |
| Quadrature | $2 \times 2 \times 2$ Gauss-Legendre | Default exact stiffness integration for Hex8 |
| Solver | CG + Chebyshev (`SolverConfig(rtol=1e-10)`) | Converged in $139$ iterations (rel. residual $8.41 \times 10^{-11}$) |

Derived fields (`"stress"`, `"strain"`, `"von_mises"`, `"strain_energy_density"`) are evaluated at Gauss quadrature points via `sol.compute_derived(...)` and projected smoothly to mesh nodes using consistent mass $L^2$ projection (`nodal_values(method="consistent_l2")`).

---

## 3. Solution & Derived-Field Analysis

### Deformed 3D Surface & Von Mises Stress

The 3D exterior surface (`mesh.boundary_facets()`) rendered with `Poly3DCollection` clearly displays the combined downward cantilever deflection and right-hand axial twist around $+x$, alongside peak von Mises stresses along the clamped root top and bottom fibers.

![Deformed 3D beam colored by von Mises stress](figures/deformed_3d_von_mises.png)

### 3D Stress Slices: Bending, Combined Shear Asymmetry & Torsion

- **Longitudinal mid-plane ($z = 0$):** $\sigma_{xx}$ varies linearly along $x$ and $y$, from tension at $y = +H/2$ to compression at $y = -H/2$, with localized 3D clamping intensification near $x = 0$.
- **Mid-span cross-section ($x = L/2$):**
  - $\tau_{xy}$ shows the striking **asymmetric superposition** of downward bending shear (symmetric in $z$, peak $\approx -3.0\text{ MPa}$ at $y=0$) and torsional shear (antisymmetric in $z$, $\approx \pm 15.6\text{ MPa}$): the two components reinforce on the $+z$ face (reaching $-18.62\text{ MPa}$) and partially cancel on the $-z$ face ($+12.14\text{ MPa}$), shifting the $\tau_{xy}=0$ contour to $z < 0$.
  - $\tau_{xz}$ is purely antisymmetric in $y$ ($\pm 13.66\text{ MPa}$ at the midpoints of the top and bottom edges), matching classical Saint-Venant rectangular-bar torsion.
  - The shear vector field $(\tau_{xz}, \tau_{xy})$ overlaid on $\sigma_{\mathrm{vM}}$ circulates around the shifted zero-shear center.

![Stress slices in 3D cantilever](figures/stress_slices_3d.png)

### 3D Strain Components & Anticlastic Poisson Curvature

At $x = L/2$, all five major strain components ($\varepsilon_{xx}, \varepsilon_{yy}, \varepsilon_{zz}, \varepsilon_{xy}, \varepsilon_{xz}$) are non-trivial. Because the lateral surfaces are traction-free ($\sigma_{yy} \approx \sigma_{zz} \approx 0$ away from the root), Poisson's effect produces $\varepsilon_{yy} \approx \varepsilon_{zz} \approx -\nu \varepsilon_{xx}$:
- The upper tensile zone ($\varepsilon_{xx} > 0$) contracts laterally ($\varepsilon_{zz} < 0$),
- The lower compressive zone ($\varepsilon_{xx} < 0$) expands laterally ($\varepsilon_{zz} > 0$).

Isolating the non-rigid in-plane cross-section deformation (panel f) reveals the classic **anticlastic saddle** curvature superposed beneath the torsional rotation.

![3D strain components and anticlastic curvature](figures/strain_and_anticlastic.png)

---

## 4. Quantitative Verification Checks

The script verifies static equilibrium, elastic energy conservation, and analytical 3D beam/torsion benchmarks:

| Verification Metric | FEM (`femx` Hex8) | Analytical Reference | Agreement / Note |
| :--- | :---: | :---: | :--- |
| Resultant force balance $\|\mathbf{F}_{\text{ext}} + \mathbf{R}\|$ | $3.64 \times 10^{-6}\text{ N}$ | $0$ | Force equilibrium to $3.8 \times 10^{-10}$ rel. ($F_y = -9\,600.000\text{ N}$) |
| Resultant torque balance $|M_{x,\text{ext}} + R_{M_x}|$ | $2.54 \times 10^{-4}\text{ N}\cdot\text{mm}$ | $0$ | Torque equilibrium to $2.5 \times 10^{-10}$ rel. ($M_x = 10^6\text{ N}\cdot\text{mm}$) |
| Root bending moment $M_{z,\text{react}}$ | $3\,840\,000.00\text{ N}\cdot\text{mm}$ | $3\,840\,000.00\text{ N}\cdot\text{mm}$ | Exact match to $-F_y L$ |
| Energy balance $\big|U_{\text{int}} - \tfrac{1}{2}W_{\text{ext}}\big|/U_{\text{int}}$ | $1.31 \times 10^{-10}$ | $0$ | $U_{\text{int}} = 7\,881.0161\text{ N}\cdot\text{mm}$ |
| Tip centerline deflection $u_y(L,0,0)$ | $-1.14155\text{ mm}$ | $-1.14286\text{ mm}$ (EB) / $-1.17858\text{ mm}$ (Timo) | Within $3.14\%$ of Timoshenko (Q1 bending + 3D clamping) |
| Tip twist angle $\theta_x(L)$ | $0.004802\text{ rad}$ ($0.2751^\circ$) | $0.004874\text{ rad}$ ($0.2793^\circ$, Saint-Venant) | $-1.49\%$ stiffer due to clamped-root warping restraint |
| Anticlastic ratio $-\varepsilon_{zz}/\varepsilon_{xx}$ at $(L/2, H/2, 0)$ | $0.33315$ | $\nu = 0.33000$ | Matches Poisson contraction within $1\%$ |
| Mid-span bending stress $\sigma_{xx}(L/2, \pm H/2)$ | $\pm 30.080\text{ MPa}$ | $\pm 30.000\text{ MPa}$ | Within $0.27\%$ of beam theory |
| Mid-span combined shear $\tau_{xy}$ range | $[-18.624,\,+12.138]\text{ MPa}$ | Asymmetric bending + torsion | Clear reinforcement on $+z$, cancellation on $-z$ |
| Mid-span torsional shear $\tau_{xz}$ range | $[-13.664,\,+13.664]\text{ MPa}$ | Antisymmetric in $y$ | Peak at top/bottom midpoints $(z=0, y=\pm H/2)$ |
| Peak von Mises stress $\sigma_{\mathrm{vM}}$ | $63.851\text{ MPa}$ (nodal) / $61.121\text{ MPa}$ (quad) | — | Located at clamped root $x = 0$ |

---

## 5. How to Run

From the repository root:

```bash
# CPU execution (headless)
JAX_PLATFORMS=cpu MPLBACKEND=Agg .venv/bin/python examples/03_cantilever_3d/run.py

# CUDA GPU execution (headless)
MPLBACKEND=Agg .venv/bin/python examples/03_cantilever_3d/run.py
```
