# Example 09: Composite Plasticity, Continuum Damage, & Cohesive Zone Delamination

This example demonstrates **`femx`'s composite inelasticity, event-resolved continuum damage AD, and zero-thickness cohesive zone delamination models** ([`run.py`](run.py)):

1. **Chennie Event-Resolved Matrix Continuum Damage & Multi-Step AD (`fx.ChennieMatrixDamage`):** Integrates and generalizes the coupled Raghava pressure-sensitive epoxy damage + Ramberg–Osgood plasticity + Duvaut–Lions viscous regularization model from `origin/chennie`, contrasting unsmoothed step switching (`event_resolved=False`) against exact quadratic path crossing-time resolution (`event_resolved=True`) across multi-step `jax.lax.scan` rollouts.
2. **Off-Axis Unidirectional Composite Plasticity vs Intralaminar Ply Damage (`fx.SunChenCompositePlasticity` & `fx.CompositeContinuumDamage`):** Compares fiber-elastic Sun–Chen matrix plasticity ($\dot{\varepsilon}_{11}^p = 0$) against non-symmetric intralaminar Hashin / Matzenmiller–Lubliner–Taylor (MLT) progressive ply damage (`is_symmetric=False`, automatically routed to GMRES/direct and transpose IFT AD) on a $35^\circ$ off-axis waisted composite coupon.
3. **Zero-Thickness Cohesive Zone Delamination (`fx.insert_cohesive_interface` + `fx.CohesiveInterface`):** Compares `BilinearCohesiveLaw` (Camanho–Dávila / Benzeggagh–Kenane mixed-mode), `ExponentialCohesiveLaw` (Ortiz–Pandolfi), `TrapezoidalCohesiveLaw` (Tvergaard–Hutchinson ductile adhesive), and `MockMLTractionSeparationLaw` on split multi-region meshes, alongside a pre-cracked Double Cantilever Beam (DCB) peeling simulation.

---

## 1. Chennie Event-Resolved Continuum Damage & AD Sensitivity

![Chennie Event-Resolved Continuum Damage AD](figures/chennie_event_resolved_ad.png)

- Hard `jax.lax.cond(crit > 0, ...)` onset switching (`event_resolved=False`) produces step-jump discontinuities whenever damage or yield onset crosses zero between discrete load steps, corrupting `jax.grad` / `jax.jacfwd` sensitivities.
- `event_resolved=True` computes the exact 3-point quadratic crossing fraction within the active step and latches the crossing-state thresholds (`tau0`, `vM0`), restoring smooth sensitivities $\partial \sigma_{11}(T)/\partial \varepsilon_t$ that match central finite differences across the entire parameter sweep.

---

## 2. Off-Axis Composite Plasticity & Hashin/MLT Ply Damage

![Composite Plasticity and Ply Damage](figures/composite_plasticity_and_ply_damage.png)

- **`SunChenCompositePlasticity`:** Spectral return-mapping preserves strict elastic behavior along the rotated $35^\circ$ fiber axis while accumulating matrix-dominated transverse/shear plastic strain $\bar{\varepsilon}^p$ in the waisted gauge section.
- **`CompositeContinuumDamage`:** Tracks separate tensile/compressive fiber and matrix damage modes ($d_{1t}, d_{1c}, d_{2t}, d_{2c}$) with crack-band fracture-energy regularization and post-commit `sol.state` field evaluation (`matrix_damage`, `shear_damage`).

---

## 3. Cohesive Zone Delamination (Standard & Mock-ML TSLs)

![Cohesive Zone Delamination](figures/cohesive_zone_delamination.png)

- **`insert_cohesive_interface`:** Automatically identifies shared interior facets between `"bottom_ply"` and `"top_ply"`, duplicates interface vertices in exact point-wise spatial correspondence ($\llbracket \mathbf{u} \rrbracket \equiv \mathbf{0}$ under rigid-body motion), and remaps exterior boundary facet tags.
- **`MockMLTractionSeparationLaw`:** Wraps the analytical Ortiz–Pandolfi cohesive potential inside `MLTractionSeparationLaw`, matching `ExponentialCohesiveLaw` displacements and tractions to $< 10^{-11}$ relative error end-to-end.

---

## 4. Running the Script

```bash
# CPU
JAX_PLATFORMS=cpu MPLBACKEND=Agg /home/ballarmk/dev/femx-improved/.venv/bin/python \
  examples/09_composite_damage_cohesive/run.py

# CUDA GPU (shared-GPU VRAM hygiene)
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 MPLBACKEND=Agg \
  /home/ballarmk/dev/femx-improved/.venv/bin/python examples/09_composite_damage_cohesive/run.py
```
