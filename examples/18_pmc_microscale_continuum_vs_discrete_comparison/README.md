# Example 18: Microscale Continuum Damage-Plasticity vs. Discrete Cohesive XFEM in a Polymer Matrix Composite RVE

This example simulates **microscale transverse tensile failure** of the exact same carbon/epoxy Polymer Matrix Composite (PMC) single-fiber RVE as **[Example 17](../17_pmc_microscale_discrete_damage_plasticity/README.md)** using **crack-band-calibrated continuum epoxy damage-plasticity** (`ChennieMatrixDamage`) and executes a **self-contained, quantitative head-to-head comparison** against Example 17's discrete cohesive XFEM + Raghava plasticity model.

---

## 1. Matched Physical RVE & Analytical Crack-Band Calibration

Both simulations share **100% identical RVE geometry, mesh, elastic & yield constants, fracture energy, and displacement-controlled loading**:
- **Unit cell & fiber**: $\Omega = [0, 10.0\,\mu\text{m}]^2$, circular carbon fiber $R_f = 3.78\,\mu\text{m}$ ($V_f = 0.4374$, 68 `Q1` quads), $E_f = 230{,}000\,\text{MPa}, \nu_f = 0.22$ (`LinearElasticity(..., formulation="plane_strain")`).
- **Epoxy matrix**: $E_m = 3{,}500\,\text{MPa}, \nu_m = 0.35$, pressure-sensitive Raghava tensile/compressive yield strengths $\sigma_{yt} = 65.0\,\text{MPa}, \sigma_{yc} = 95.0\,\text{MPa}$, damage initiation strength $\sigma_0 = 55.0\,\text{MPa}$, and microscale fracture energy $G_c = 5.0\,\text{MPa}\cdot\mu\text{m}$ ($= 5.0\,\text{J/m}^2$).

### Exact Directional Bažant Crack-Band Calibration
In `ChennieMatrixDamage`, under uniaxial strain $\varepsilon \ge 0$ in plane strain ($C_{11} = \frac{E_m(1-\nu_m)}{(1+\nu_m)(1-2\nu_m)} = 5{,}617.3\,\text{MPa}$), damage initiates at $\varepsilon_t = \sigma_0 / C_{11}$ ($\tau_0 = \sigma_0 / \sqrt{C_{11}}$) and evolves according to $G(\tau) = 1 - \frac{\tau_0}{\tau}(1 - A) - A e^{-B(\tau - \tau_0)}$. Integrating uniaxial work $\int_0^\infty \sigma(\varepsilon)\, d\varepsilon = g_f = G_c / h_{\text{band}}$ over the true element width $h_{\text{band}} = \Delta x_e$ perpendicular to the vertical localization band yields a closed-form quadratic equation for $x = 1/B > 0$:

$$A x^2 + \left(\frac{A \sigma_0}{\sqrt{C_{11}}}\right) x + \left(\frac{1}{2}\sigma_0 \varepsilon_t - \frac{G_c}{h_{\text{band}}}\right) = 0 \implies B_{\text{cal}} = \frac{1}{x},$$

matching the discrete cohesive law's fracture energy $G_c$ per unit crack area without ad-hoc parameter tuning.

![Head-to-Head Comparison: Discrete Cohesive XFEM vs Continuum Crack-Band](figures/pmc_discrete_vs_continuum_comparison.png)

---

## 2. Quantitative Side-by-Side Comparison (`h_band = 0.8500 µm`, `B_cal = 0.4868`)

| Metric | Discrete Cohesive XFEM (Ex. 17) | Continuum Crack-Band (Ex. 18) | Physical / Computational Interpretation |
| :--- | :---: | :---: | :--- |
| **Initial transverse modulus $\bar{E}_T$** | $10{,}529.4\ \mathrm{MPa}$ | $10{,}532.1\ \mathrm{MPa}$ | **$0.025\%$ relative difference** ($< 2\%$ tolerance) |
| **Peak transverse strength $\bar{\sigma}_{xx}^{\max}$** | $67.50\ \mathrm{MPa}$ (@ $0.80\%$) | $57.26\ \mathrm{MPa}$ (@ $0.73\%$) | Discrete cohesive pre-crack vs. crack-band flaw initiation |
| **Post-peak stress @ $\bar{\varepsilon}_{xx}=3.0\%$** | $18.78\ \mathrm{MPa}$ | $4.67\ \mathrm{MPa}$ | Discrete wake unloading + intact shear ligament vs. diffuse matrix softening |
| **Stored elastic energy $\Psi_e$** | $17.93\ \mathrm{MPa\cdot\mu m^2}$ | $5.75\ \mathrm{MPa\cdot\mu m^2}$ | Higher retained elastic energy in uncracked discrete blocks |
| **Bulk plastic dissipation $\mathcal{D}_p$** | $33.95\ \mathrm{MPa\cdot\mu m^2}$ | $38.53\ \mathrm{MPa\cdot\mu m^2}$ | Close bulk plastic energy agreement prior to complete localization |
| **Fracture / damage dissipation** | $46.03\ \mathrm{MPa\cdot\mu m^2}$ | $31.72\ \mathrm{MPa\cdot\mu m^2}$ | Discrete crack dissipates $\approx G_{Ic} L$; continuum partitions $W_{\text{ext}}$ between $\mathcal{D}_p$ & $\mathcal{D}_{\text{dmg}}$ |
| **Active DOFs (initial $\to$ final)** | $160 \to 172$ | $156 \to 156$ | Dynamic Heaviside jump enrichment vs. static $C^0$ space (`traces == 1`) |
| **Total Newton iterations** | $42$ | $24$ | Lagged-onset SPD tangent in `ChennieMatrixDamage` converges in $1\text{–}2$ iters/step |

---

## 3. Mathematical & Engineering Insights from the Head-to-Head Comparison

1. **Elastic Homogenization Equivalence ($\Delta \bar{E}_T < 1\%$)**: Prior to damage/yield initiation, the intact cohesive penalty stiffness ($K_n h_e / E_m' \gg 1$) in Example 17 and undamaged `ChennieMatrixDamage` in Example 18 reproduce virtually identical homogenized transverse stiffness $\bar{E}_T \approx 10.6\,\text{GPa}$.
2. **Sharp Kinematics vs. Smeared Localization**:
   - **Discrete Cohesive XFEM (Example 17)** introduces an explicit displacement jump $\llbracket u_x \rrbracket$ across $\phi(\mathbf{x}) = 0$; bulk elements on either side of the open crack **unload elastically** while retaining locked-in plastic strain $\bar{\varepsilon}^p \ge 0$.
   - **Continuum Damage-Plasticity (Example 18)** keeps $\mathbf{u}_h \in C^0(\bar{\Omega})$ continuous, concentrating deformation into a 1-element-wide high-strain band ($d \to d_{\max}$) of width $h_{\text{band}}$.
3. **Computational Trade-Off & Practitioner Selection Rule**:
   - Choose **Continuum Crack-Band Damage (`ChennieMatrixDamage` / `CompositeContinuumDamage`)** when mesh topology must remain fixed (`traces == 1` XLA compilation, fast multi-step RVE homogenization, distributed microcrack nucleation without pre-seeded flaws, or end-to-end `jax.grad` inverse parameter identification via `event_resolved=True`).
   - Choose **Discrete Cohesive XFEM (`EvolvingCohesiveCrackProblem`)** when local crack-opening displacement $\llbracket \mathbf{u} \rrbracket$, complete wake stress relief, or discrete microcrack-to-delamination coalescence governs component failure.

![Continuum Damage Band, Damaged Stress, and Deformed RVE](figures/pmc_continuum_damage_plasticity_fields.png)

---

## 4. Running the Comparison

`run.py` is 100% self-contained: if Example 17's `figures/pmc_discrete_metrics.json` is not yet present (or if `--recompute-discrete` is passed), it runs Example 17 automatically before executing the continuum model and generating comparison plots.

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.30 MPLBACKEND=Agg \
  /home/ballarmk/dev/femx/.venv/bin/python examples/18_pmc_microscale_continuum_vs_discrete_comparison/run.py
```
