# Experiments & Benchmarks Guide

A practical guide and reference cookbook for setting up, running, and debugging FEA simulations in `experiments/` following the modular refactor.

All shared helpers are accessible via:
```python
from experiments.common import (
    # Generators
    create_fiber_bundle,
    create_straight_fiber,
    build_custom_hex,

    # Boundary conditions & loads
    pin_fiber_ends,
    apply_integrated_line_load,
    apply_point_load,
    create_bc_schedule,

    # CLI Resolvers
    resolve_contact_model,
    resolve_strain_measure,
    resolve_solver,
    CONTACT_MODELS,
    SOLVERS,

    # Debugging
    create_debug_info,
    populate_debug_attributes,
)
```

---

## 1. Mesh & Fabric Generation

Never copy-paste raw node indexing or manual coordinate offsets.

### Hexagonal Fiber Patterns
```python
# Creates 2D (x, y) center coordinates for hexagonal packings (e.g. 19-tow bundle: [3, 4, 5, 4, 3])
centers = build_custom_hex(pattern=[2, 1], diameter=0.1)
```

### Straight Fibers & Bundles
```python
# Multi-fiber bundle with optional coordinate perturbations
fabric = create_fiber_bundle(
    n_elements=[40, 40, 40],
    X0=[[x, y, -1.0] for x, y in centers],
    XN=[[x, y,  1.0] for x, y in centers],
    bundle_offsets=[0, 3],        # optional: fiber indices where bundles start
    material_ids=[0],             # material assigned to each bundle
    diameters=[0.1],              # outer diameter of each bundle
    y_shifts=y_shift_perturbation # optional: shape (n_nodes, 1) or function
)
```

---

## 2. Boundary Conditions & Loads

In 1D truss/beam elements with translational DOFs, fixed displacements are **pinned** (`pin_fiber_ends`), not clamped.

### Pinning Fiber Ends
Pins the first and last node of target fibers:
```python
# Target all fibers:
bcs = pin_fiber_ends(fabric, components=(0, 1, 2), value=0.0)

# Target by bundle or material ID:
bcs = pin_fiber_ends(fabric, bundle_ids=0, components=(0, 1), value=0.0)
bcs = pin_fiber_ends(fabric, material_ids=[1], components=(2,), value=0.05)
```

### Continuous Line Load (Simpson's Rule Integration)
Applies a continuous function $f(z)$ integrated over element spans rather than mesh-dependent point evaluations:
```python
f_n = lambda z, nf: nf * (np.exp(-(4 * z)**2) - np.exp(-16)) / (1 - np.exp(-16))

step_bcs = [
    *base_pinned_bcs,
    *apply_integrated_line_load(
        fabric=fabric,
        force_func=lambda z: -f_n(z, nf=1e3),
        fiber_ids=2,             # target fiber index
        component=1,             # Y-direction
        axis_coord_index=2,      # coordinate axis to integrate over (Z = 2)
    )
]
```

### Discrete Point Loads
```python
point_bcs = apply_point_load(
    fabric,
    value=1e5,
    fiber_ids=0,
    node_fraction=0.5,           # middle node along the fiber length
    span=3,                      # spread over 3 nodes
    component=0,
)
```

### Multi-Stage Schedules (`create_bc_schedule`)
Generates pseudotime step lists without manual loop duplication:
```python
def make_step_bcs(nf):
    return [
        *pin_fiber_ends(fabric),
        *apply_integrated_line_load(fabric, lambda z: -f_n(z, nf), fiber_ids=2, component=1)
    ]

# Returns: dyn_bcs (list of BC lists), labels (e.g. [('LOAD', 0), ('LOAD', 1), ...])
dyn_bcs, stage_labels = create_bc_schedule(
    bc_builder_fn=make_step_bcs,
    parameter_steps=[1e3, 2e3, 3e3, 4e3, 5e3],
    stages=("LOAD",),            # or ("LOAD", "RELAX")
)
```

---

## 3. CLI Resolvers

Centralized string-to-object resolvers for standard benchmark scripts:

```python
# Contact model:
contact_fn, contact_name = resolve_contact_model("piecewise_quadratic")

# Strain measure:
strain_enum, strain_name = resolve_strain_measure("green_lagrange")

# Solver & damping:
(linear_solve_type, damp_Newton_diag), solver_name = resolve_solver("cg_damp_0p1")
```

Available `SOLVERS` keys (bundles linear solver type + Newton damping):
* `pardiso_no_damp`, `pardiso_damp_0p1`, `pardiso_damp_1p0`
* `cg_no_damp`, `cg_damp_0p1`, `cg_damp_1p0`
* `bicgstab_no_damp`, `bicgstab_damp_0p1`, `bicgstab_damp_1p0`
* `gmres_no_damp`, `gmres_damp_0p1`, `gmres_damp_1p0`

---

## 4. HDF5 Debug Logging

`create_debug_info` handles file creation, directory setup, and clean context management.

### Available Quantities & Stages
```python
from fe_jax.debug_outputs import DebugOutputQuantities, DebugOutputStage

# Quantities:
#   NODE_SOLUTION         (nodal displacement vector u, du)
#   NODE_RESIDUAL         (nodal residual vector R)
#   GLOBAL_JACOBIAN_COO   (sparse Jacobian data, row, col)
#   ELEMENT_JACOBIAN      (per-element tangent matrices)
#   ELEMENT_RESIDUAL      (per-element residual vectors)

# Stages:
#   TIME_STEP             (once per pseudotime increment)
#   NONLINEAR_SOLVE       (every Newton-Raphson iteration)
#   LINEAR_SOLVE          (inside the linear Krylov solver)
```

### Standard Debug Flags
```python
flags = [
    (DebugOutputQuantities.NODE_SOLUTION, DebugOutputStage.TIME_STEP),
    (DebugOutputQuantities.NODE_RESIDUAL, DebugOutputStage.NONLINEAR_SOLVE),
    (DebugOutputQuantities.GLOBAL_JACOBIAN_COO, DebugOutputStage.NONLINEAR_SOLVE),
]
```

### Critical JAX Execution Rule (`block_until_ready`)
Because JAX evaluates asynchronously and debug logging uses `jax.experimental.io_callback`, you **must** block before exiting the context manager so the file handle is not closed while GPU writes are pending:

```python
with create_debug_info("output/beam/debug.h5", flags=flags) as deb:
    res = solve_fiber_mechanics_bvp(..., debug_info=deb)
    jax.block_until_ready(res[0])  # <-- REQUIRED: flushes pending GPU IO callbacks
```

### Automated Metadata & Mesh Storage
`solve_fiber_mechanics_bvp` automatically populates the HDF5 file:
* **Root attributes (`file.attrs`)**: solver options, contact parameters, strain formulation.
* **Datasets under `/mesh/`**: `points`, `fiber_offsets` (avoids HDF5's 64KB attribute header overflow limit).

---

## 5. Canonical Execution Recipe

Here is how a clean, modular benchmark function (e.g. `19Tow_beam.py`) is structured:

```python
import jax
import numpy as np
from fe_jax.helper import *
from experiments.common import (
    create_fiber_bundle,
    pin_fiber_ends,
    create_bc_schedule,
    resolve_solver,
    resolve_contact_model,
    resolve_strain_measure,
    create_debug_info,
)

def run_simulation(
    pseudoT: int = 10,
    linear_solver: str = "cg_damp_0p1",
    contact_model: str = "piecewise_quadratic",
    strain_measure: str = "green_lagrange",
    debug_flags = None,
):
    # 1. Resolve parameters
    (linear_solve_type, damp_diag), solver_name = resolve_solver(linear_solver)
    contact_fn, contact_name = resolve_contact_model(contact_model)
    strain_enum, strain_name = resolve_strain_measure(strain_measure)

    # 2. Geometry
    fabric = create_fiber_bundle(...)

    # 3. Boundary Conditions
    dyn_bcs, _ = create_bc_schedule(...)

    # 4. Debug path (auto-nulls if debug_flags is None)
    filepath = f"beam/{solver_name}/{contact_name}/{pseudoT}steps"
    debug_path = f"output/{filepath}_debug.h5" if debug_flags is not None else None

    # 5. Execute with debug context manager (NULL_DEBUG_INFO no-ops safely if debug_path is None)
    with create_debug_info(debug_path, flags=debug_flags or ()) as deb:
        u, res, batches = solve_fiber_mechanics_bvp(
            fabric=fabric,
            boundary_conditions=dyn_bcs,
            materials=[VTMSFiberMaterial(id=0, E=1e9, A=0.01)],
            solver_options=SolverOptions(
                linear_solve_type=linear_solve_type,
                damp_Newton_diag=damp_diag,
            ),
            contact_options=ContactParams(
                contact_constitutive_model=contact_fn,
            ),
            debug_info=deb,
            strain_measure=strain_enum,
        )
        jax.block_until_ready(u)

    return u
```
