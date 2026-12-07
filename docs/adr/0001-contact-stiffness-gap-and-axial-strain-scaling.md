# 0001: Contact Stiffness Gap Parameterization and Axial Strain Scaling

## Context
When modeling contact between objects with disparate radii (e.g., thin fibers $r=0.05$ impacted by a thick pin $r=0.5$), scaling contact deformation distances by $r_{\text{total}} = r_1 + r_2$ causes excessive allowed penetration before hard contact against the pin (almost $7\times$ that of fiber-fiber contact).

We reformulated the stiffness curves (e.g. piecewise quadratic) to act on the physical surface clearance gap $g = L - r_{\text{total}}$, setting ramp-up and hard-contact thresholds using the minimum diameter $d_{\text{contact}} = 2 \min(r_1, r_2)$ so that the allowed physical penetration depth is uniform across all contact pairs.

## Decision
1. **Stiffness Evaluation on Surface Gap:** Contact stiffness functions evaluate on surface gap $g_{\text{cur}} = L_{\text{cur}} - r_{\text{total}}$, using $d_{\text{contact}} = 2 \min(r_0, r_1)$ to scale `ramp_up_distance` and `hard_contact_distance`.
2. **Retain Center-to-Center Ratio for Axial Strain:** Contact strain retains the normalized center-to-center ratio:
   $$\epsilon_a = \frac{L_{\text{cur}} - L_{\text{ref}}}{L_{\text{ref}}}$$
   We explicitly **reject** formulating strain on the surface gap $\epsilon_a = \frac{g_{\text{cur}} - g_{\text{ref}}}{2 d_{\text{contact}}}$. Because $g_{\text{ref}} = r_{\text{total}}(\alpha - 1)$ scales with the pin radius while the denominator scales with the fiber diameter, gap-based strain reaches $-275\%$ at initial surface contact ($g_{\text{cur}} = 0$), spiking tangent stiffness by $>5.5\times$ and causing solver divergence. The ratio $(L_{\text{cur}} - L_{\text{ref}})/L_{\text{ref}}$ guarantees $\epsilon_a \in [-0.5, 0]$ at surface touch regardless of the radius ratio.

## Consequences & Notes
- **Pin Discretization Artifact:** In node-to-node contact simulations (e.g., `19Tow`), visible pin penetration is primarily caused by discrete node spacing along the cylinder (e.g. $\Delta z = 0.8$ with no node at $z = 0$), allowing fibers to slip into the geometric saddle between pin nodes. Decreasing penetration against rigid bodies requires refining the pin's axial node resolution ($\Delta z \le 2 r_{\text{fiber}}$) or implementing segment-to-node contact.
