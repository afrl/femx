from fe_jax.helper import *
import matplotlib.pyplot as plt
import numpy as np
from experiments.common import create_fiber_bundle, pin_fiber_ends
# jax.config.update("jax_disable_jit", True)


def run_1D(
    n_elements: list[int] | int,
    X: list[tuple] | tuple,
    pseudoT: int,
    filename_base: str | None,
    pre_strain: float,
    contact_params: ContactParams | None = None,
):
    """ """
    if isinstance(X, list) and len(X) > 0 and isinstance(X[0], (list, tuple)):
        X0 = [x[0] for x in X]
        XN = [x[1] for x in X]
    else:
        X0 = [X[0]]
        XN = [X[1]]

    fabric = create_fiber_bundle(n_elements=n_elements, X0=X0, XN=XN)
    dyn_bcs = [pin_fiber_ends(fabric, ends="start")]

    E = 1e9
    A = 1
    u, _, _ = solve_fiber_mechanics_bvp(
        fabric=fabric,
        materials=[
            VTMSFiberMaterial(id=int(fabric.get_material_id(i)), E=E, A=A) for i in range(fabric.get_n_bundles())
        ],
        boundary_conditions=dyn_bcs,
        contact_options=contact_params,
        solver_options=SolverOptions(
            linear_solve_type=LinearSolverType.CG_JAX_SCIPY_W_INFO,
            nonlinear_max_iter=20,
            linear_max_iter=500,
        ),
        pseudotime_iters=pseudoT,
        filename_base=filename_base,
        blow_up_threshold=1e6,
        plot_convergence=False,
        pre_strain=pre_strain,
    )
    return u, fabric

args = {
    'n_elements': [1],
    'X': [[[0], [1]]],
    'pseudoT': 1,
    'filename_base': None,
    'pre_strain': 0.01,
}

if __name__ == "__main__":
    run_1D(
        n_elements=args['n_elements'],
        X=args['X'],
        pseudoT=args['pseudoT'],
        filename_base=args['filename_base'],
        pre_strain=args['pre_strain'],
    )
