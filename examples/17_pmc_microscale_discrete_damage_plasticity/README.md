# Example 17: Microscale Discrete Cohesive XFEM Damage & Raghava Plasticity in a Polymer Matrix Composite RVE

This example models **microscale transverse tensile failure** of a unidirectional carbon/epoxy Polymer Matrix Composite (PMC) single-fiber Representative Volume Element (RVE) by coupling **discrete evolving cohesive XFEM crack propagation** (`EvolvingCrack2D` + `CohesiveHeavisideEnrichment` + `XFEMCohesiveContribution` + `EvolvingCohesiveCrackProblem`) with **pressure-sensitive thermoset matrix elastoplasticity** (`TsaiWuPlasticity.polymer_raghava`) and **bound-preserving quadrature history projection** (`transfer_xfem_state`).

See **[Example 18](../18_pmc_microscale_continuum_vs_discrete_comparison/README.md)** for the matched continuum crack-band damage-plasticity (`ChennieMatrixDamage`) RVE simulation and direct quantitative head-to-head comparison.

---

## 1. Physical Engineering Setup & Consistent Microscale Units (`[MPa, µm, µN]`)

Transverse matrix cracking is the first intralaminar failure mode in aerospace carbon/epoxy laminates ($90^\circ$ plies under tension). At the fiber–matrix microscale ($\sim 10\,\mu\text{m}$), two physical mechanisms interact strongly:
1. **Stiffness-Contrast Strain Concentration & Hydrostatic Triaxiality**: Carbon fibers ($E_f = 230\,\text{GPa}$) are $\sim 65.7\times$ stiffer than the surrounding glassy epoxy matrix ($E_m = 3.5\,\text{GPa}$). Under macroscopic transverse tension $\bar{\varepsilon}_{xx} > 0$, almost all deformation concentrates into the narrow matrix ligament in series with the fiber crown, generating high hydrostatic tension $I_1 = \operatorname{tr}(\boldsymbol{\sigma}) > 0$. Because glassy polymers yield earlier under hydrostatic tension than compression ($\sigma_{yt} = 65\,\text{MPa} < \sigma_{yc} = 95\,\text{MPa}$), classical $J_2$ von Mises plasticity overpredicts yield resistance; `TsaiWuPlasticity.polymer_raghava` captures this pressure sensitivity directly.
2. **Cohesive Process Zone Scaling**: With matrix plane-strain modulus $E_m' = E_m / (1 - \nu_m^2) = 3{,}988.6\,\text{MPa}$, cohesive tensile strength $\sigma_{\max} = 55.0\,\text{MPa}$, and microscale epoxy/interfacial fracture energy $G_{Ic} = 5.0\,\text{J/m}^2 = 5.0\,\text{MPa}\cdot\mu\text{m}$, the characteristic Hillerborg cohesive zone length is
   $$l_{\text{cz}} = \frac{E_m' G_{Ic}}{\sigma_{\max}^2} \approx 6.59\,\mu\text{m} \gg h_e, \qquad \delta_f = \frac{2 G_{Ic}}{\sigma_{\max}} = 0.1818\,\mu\text{m},$$
   comfortably resolved by the 10-block conforming `Q1` O-grid + ligament mesh ($L = 10.0\,\mu\text{m}$, $R_f = 3.78\,\mu\text{m}$, $V_f = 0.4374$ discrete vs. $0.4489$ analytical circle, 68 `QUAD` cells).

![PMC RVE Schematic and Transverse Stress-Strain Curve](figures/pmc_discrete_rve_schematic_and_curve.png)

---

## 2. Variational Formulation & Bound-Preserving State Projection

On the evolving cracked domain $\Omega \setminus \Gamma_c(t)$, the displacement field lies in the Moës–Belytschko shifted Heaviside space (`CohesiveHeavisideEnrichment`, enriching cut/tip nodes strictly behind the crack front $\psi(\mathbf{x}_I) < -\text{snap\_tol}\cdot h_I$ so $\llbracket \mathbf{u}_h \rrbracket \to \mathbf{0}$ smoothly at the tip $\psi = 0$):

$$\mathbf{u}_h(\mathbf{x}) = \sum_{I \in \mathcal{I}_{\text{std}}} N_I(\mathbf{x})\,\mathbf{u}_I + \sum_{I \in \mathcal{I}_H(t)} N_I(\mathbf{x})\,\frac{1}{2}\big(H(\phi(\mathbf{x})) - H(\phi(\mathbf{x}_I))\big)\,\mathbf{a}_I.$$

Equilibrium solves the coupled bulk-plastic + cohesive-interface weak form:

$$\int_{\Omega_f} \nabla\delta\mathbf{u}_h : \mathbb{C}_f : \boldsymbol{\varepsilon}(\mathbf{u}_h)\, d\Omega + \int_{\Omega_m \setminus \Gamma_c} \nabla\delta\mathbf{u}_h : \boldsymbol{\sigma}_m(\boldsymbol{\varepsilon}, \boldsymbol{\varepsilon}^p, \bar{\varepsilon}^p)\, d\Omega + \int_{\Gamma_c(t)} \llbracket \delta\mathbf{u}_h \rrbracket \cdot \mathbf{R}^\top \mathbf{t}_{\text{loc}}\big(\mathbf{R}\llbracket \mathbf{u}_h \rrbracket, \kappa, d\big)\, d\Gamma = 0.$$

- **Stationary vs. Propagation Regimes**: Below critical crack-front cohesive opening ($\delta_{\text{front}} < \delta_{\text{crit}} = \sigma_{\max}/K_n$), `EvolvingCohesiveCrackProblem` keeps $\Gamma_c$ strictly stationary ($\Delta a = 0$). Once $\delta_{\text{front}} \ge \delta_{\text{crit}}$, `crack.advance(...)` extends $\Gamma_c$ across the matrix ligament.
- **State Projection Across Newly Cut Elements**: Whenever an uncut yielded matrix element is split into subcell triangles (`CutElementQuadrature`), `transfer_xfem_state` reconstructs $(\boldsymbol{\varepsilon}^p, \bar{\varepsilon}^p)$ in reference coordinates, applies the Barth–Jespersen / Zhang–Shu convex mean-preserving slope limiter, and invokes `sanitize_projected_state` so $\bar{\varepsilon}^p \ge 0$ holds pointwise while `transfer_xfem_cohesive_state` preserves wake cohesive damage and initializes newly created crack surfaces to virgin undamaged state ($d = 0, \kappa = 0$).
- **Exact Homogenization Identity**: Testing the equilibrated discrete weak form with the unenriched standard trial field $\mathbf{v}_h = (x/L, 0)$ ($\llbracket \mathbf{v}_h \rrbracket_{\Gamma_c} \equiv \mathbf{0}$) proves that volume-averaged Cauchy stress $\bar{\sigma}_{xx} = \frac{1}{|\Omega|}\int_\Omega \sigma_{xx}\, d\Omega$ equals boundary reaction traction $F_x^{\text{react}} / L$ up to nonlinear solver tolerance.

![Post-Peak Stress Relief, Projected Plastic Strain, and Energy Partition](figures/pmc_discrete_fields_and_energies.png)

---

## 3. Verified Quantitative Results

| Quantity | Verified Value | Physical / Numerical Significance |
| :--- | :---: | :--- |
| **Initial homogenized transverse modulus $\bar{E}_T$** | $10{,}529.4\ \mathrm{MPa}$ | Matches Example 18 continuum model within $< 0.5\%$ |
| **Homogenized $\bar{\sigma}_{xx}$ vs. reaction $F_x/L$ max rel. error** | $5.30 \times 10^{-8}$ | Exact discrete divergence-theorem equilibrium |
| **Crack stationarity across $\bar{\varepsilon}_{xx} \in [0.10\%, 0.80\%]$** | $a = 2.400\ \mu\mathrm{m}$ ($\Delta a = 0$) | Strictly stationary while $\delta_{\text{front}} < \delta_{\text{crit}}$ |
| **Crack propagation trajectory** | $2.40 \to 10.00\ \mu\mathrm{m}$ | Multi-element advance across yielded ligament (`160 -> 172` DOFs) |
| **Peak homogenized transverse strength $\bar{\sigma}_{xx}^{\max}$** | $67.50\ \mathrm{MPa}$ @ $\bar{\varepsilon}_{xx} = 0.80\%$ | Precedes unstable cohesive propagation & softening |
| **Projected matrix plastic strain range $\bar{\varepsilon}^p$** | $[0.00,\ 0.0884]$ | Strict non-negativity preserved across live cut projections |
| **Final discrete cohesive dissipation $\mathcal{D}_{\text{coh}}$** | $46.03\ \mathrm{MPa\cdot\mu m^2}$ | Approaches full-ligament $G_{Ic} L = 50.0\ \mathrm{MPa\cdot\mu m^2}$ |

---

## 4. Running the Example

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.30 MPLBACKEND=Agg \
  /home/ballarmk/dev/femx/.venv/bin/python examples/17_pmc_microscale_discrete_damage_plasticity/run.py
```

Outputs are written to `figures/pmc_discrete_rve_schematic_and_curve.png`, `figures/pmc_discrete_fields_and_energies.png`, and `figures/pmc_discrete_metrics.json` (consumed automatically by Example 18).
