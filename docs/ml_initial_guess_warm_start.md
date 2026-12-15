# ML Warm-Starting for Non-Linear FEM Solvers

## 1. Executive Summary & Motivation

In non-linear finite element analysis (FEA)—especially for fiber mechanics, large rotations, and contact problems—incremental Newton-Raphson solves often struggle at the beginning of load steps. Specifically:
* Initial steps often require large iteration counts (e.g., 25+ iterations) due to aggressive line-search backtracking and damping required when the initial guess ($\mathbf{u}^{n+1,(0)} = \mathbf{u}^n$) is outside Newton's quadratic convergence basin.
* Later steps spike in iteration count when contact pairs activate or geometric non-linearities stiffen.

Inspired by techniques in fluid mechanics (e.g., neural initial guesses for the pressure Poisson solve in Chorin-type projection methods), we propose training a machine learning (ML) model to predict the **displacement increment $\Delta \mathbf{u}$** as an **initial guess (warm start)** for the Newton solver.

### Key Advantages over Pure Surrogates
1. **Guaranteed Physical Fidelity**: Pure surrogate models suffer from drift, accumulation of error, and violation of conservation laws. Using ML solely as an initial guess guarantees 100% exact numerical solutions, certified by the standard FEM residual tolerance $\Vert\mathbf{R}(\mathbf{u})\Vert < \epsilon_{\text{tol}}$.
2. **Safe Fallback**: If the model prediction is poor or out-of-distribution, Newton-Raphson (with line search) still converges to the exact physical solution; it simply falls back to standard iteration counts.
3. **Significant Iteration Reduction**: A good initial guess lands directly inside the quadratic convergence basin, turning 8–25 iteration solves into 1–3 iteration solves.

---

## 2. Formulation & Input Representation

### Why the Initial Residual $\mathbf{R}^0$ is the Right Input
At the start of load increment $n+1$, before any Newton iterations occur, the out-of-balance nodal force vector (residual) is evaluated at the previous converged state $\mathbf{u}^n$:

$$\mathbf{R}^0 = \mathbf{R}(\mathbf{u}^n, \text{BC}^{n+1}) = \mathbf{f}_{\text{ext}}^{n+1} - \mathbf{f}_{\text{int}}(\mathbf{u}^n, \boldsymbol{\varepsilon}_{\text{internal}}^{n+1})$$

Unlike relying strictly on external loads $\mathbf{f}_{\text{ext}}$ (which fails for displacement-driven problems, angle interlocks, or pre-strain loading), **$\mathbf{R}^0$ encapsulates all physical drivers into a single summed nodal force field**:
* **Kinematic / Dirichlet BCs**: Prescribed displacement increments appear directly as force mismatches.
* **Internal Strains**: Pre-strain, thermal contraction, or swelling are reflected in $\mathbf{f}_{\text{int}}$.
* **Contact Stiffening**: Newly interpenetrating fibers generate immediate contact penalty forces in $\mathbf{R}^0$.

### The Target Mapping
Standard Newton iteration 0 solves:
$$\mathbf{K}(\mathbf{u}^n) \Delta \mathbf{u}^{(0)} = \mathbf{R}^0$$

The ML model learns a non-linear, state-dependent compliance operator:
$$\Delta \mathbf{u}^{\text{guess}} = \mathcal{M}_\theta(\mathbf{u}^n, \mathbf{R}^0) \approx \mathbf{K}^{-1}(\mathbf{u}^n) \mathbf{R}^0$$

The updated initial guess for Newton becomes:
$$\mathbf{u}^{n+1, (0)} = \mathbf{u}^n + \Delta \mathbf{u}^{\text{guess}}$$

### Boundary Condition Handling
At constrained (Dirichlet) degrees of freedom, the ML prediction should either:
1. Predict only unconstrained DOFs, or
2. Enforce the exact kinematic step $\Delta u_i = \Delta g_i$ in post-processing via `ConstraintSystem.apply_to_delta_solution`.

---

## 3. Recommended Model Architectures

### Phase 1: Fixed Topology Baseline (POD-ML / Ridge Regression)
For a fixed mesh topology (fixed number of fibers and elements):
1. **Proper Orthogonal Decomposition (POD / PCA)**: Collect snapshot displacement increment vectors $\Delta \mathbf{U} = [\Delta \mathbf{u}_1, \dots, \Delta \mathbf{u}_M] \in \mathbb{R}^{D \times M}$. Compute SVD to extract the top $k$ principal spatial modes $\mathbf{V}_k \in \mathbb{R}^{D \times k}$ (typically $k \approx 5\text{--}20$ captures $>99\%$ of variance).
2. **Linear / Ridge Regression or Small MLP**: Train a model to map $(\mathbf{u}^n, \mathbf{R}^0) \to \boldsymbol{\alpha} \in \mathbb{R}^k$, where:
   $$\Delta \mathbf{u}^{\text{guess}} = \mathbf{V}_k \boldsymbol{\alpha}$$
* *Pros*: Trains in seconds, virtually immune to overfitting, mathematically transparent.

### Phase 2: Variable Geometry & Mesh Invariance (Graph Neural Networks)
When varying the number of fibers per tow, fiber lengths, or element discretizations:
* Standard dense networks fail due to changing vector dimensions.
* **MeshGraphNets / GNNs**: Represent each FE node as a graph node and each truss/beam element and active contact pair as graph edges.
* Message passing operates locally and naturally handles arbitrary node counts and topologies.

---

## 4. Data Strategy & Training

### Dataset Size
* High precision (e.g. 6 digits) is **not** required for an initial guess. An 80–90% accurate prediction is sufficient to enter Newton's quadratic convergence basin.
* **Required Data**: 50–200 full simulation trajectories (500–2,000 load-increment snapshots) are generally sufficient for fixed or parameterized geometries.
* **Data Variations**:
  1. Load magnitude scaling (e.g. $[0.2\times 10^3, 20\times 10^3]$).
  2. Perturbations in load angle/direction ($\pm 10^\circ$).
  3. Slight variations in fiber spacing ($d$), pre-strain, or stiffness ratios.

### Offline Pre-Training + Online Adaptation
* **Offline**: Train a broad prior on general fiber bending and contact response.
* **Online Adaptation**: For a simulation with $N$ incremental loads, use the exact solutions from the first $M \ll N$ steps to fine-tune the final linear layer or adapter weights online. This tailors the model to the specific friction, contact states, and specimen parameters for subsequent steps.

---

## 5. Proof of Concept: `ThreeFiberSpread.py`

The sandbox benchmark `experiments/sandboxes/contact/ThreeFiberSpread.py` (3 fibers, 123 nodes, ~369 DOFs) serves as a proof of concept:

### Baseline Newton Iteration Profile (10 Load Steps)
$$\{25, 8, 4, 4, 3, 3, 3, 7, 6, 6\} \quad \text{Total: } 69 \text{ solves}$$

* **Step 1 Bottleneck (25 solves)**: Starting from $\mathbf{u} = \mathbf{0}$ with zero contact information causes severe line-search backtracking.
* **Steps 8–10 Bottleneck (6–7 solves)**: Contact stiffening increases iteration counts.
* **Success Metric**: If an ML initial guess reduces Step 1 to $\le 4$ iterations and Steps 8–10 to $\le 3$ iterations, total iterations drop from **69 down to $\sim 28$** (>55% wall-clock speedup).
* **Speed of Experimentation**: Because `ThreeFiberSpread.py` solves in seconds, hundreds of training trajectories can be generated and evaluated in minutes.

---

## 6. Implementation Feasibility & JAX Integration

* **Logging**: Passive logging of $(\mathbf{u}^n, \mathbf{R}^0, \Delta \mathbf{u})$ in `solve_fiber_mechanics_bvp` during normal execution (~20 lines of code).
* **Inference Overhead**: In JAX (`fe_jax`), neural network inference takes $<1$ ms on GPU/CPU with zero memory transfer overhead.
* **Newton Iteration Cost**: Each Newton iteration in `fe_jax` requires non-linear residual evaluation, sparse Jacobian assembly, and linear system solves (`spsolve` / CG / BiCGStab), taking tens to hundreds of milliseconds.
* **ROI**: Shaving off even 2–3 Newton iterations per load step easily offsets the sub-millisecond ML inference cost.
