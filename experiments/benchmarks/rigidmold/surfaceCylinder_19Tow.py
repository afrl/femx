from fe_jax.helper import *
import matplotlib.pyplot as plt
import numpy as np
import scipy as sp

from experiments.common import (
    build_custom_hex,
    create_fiber_bundle,
    pin_fiber_ends,
    create_bc_schedule,
)
# jax.config.update("jax_disable_jit", True)


def make_cyl_mold(xy_center, R, L, dx):
    d_theta = 2 * np.arcsin(dx / (2 * R))
    theta = np.linspace(0, 2 * np.pi, int(2 * np.pi / d_theta))
    X = xy_center[0] + R * np.cos(theta[:-1])
    Y = xy_center[1] + R * np.sin(theta[:-1])
    Z = np.linspace(-L / 2, L / 2, int(L / dx))
    P = np.vstack([np.vstack([X, Y, np.full((Y.shape[0],), z)]).T for z in Z])

    kd_tree = sp.spatial.cKDTree(P)
    C = np.array(list(kd_tree.query_pairs(r=1.1 * dx)))
    if C.shape[0] == 0:
        C = np.zeros((0, 2), dtype=np.int32)
    return P, C


def run_mold(
    fabric: VTMSBundle | VTMSFabric,
    contact_params: ContactParams,
    pseudoT: int,
    dir_step: float,
    filename_base=None,
    rigid_mold_params: list | None = None,
    pre_strain: float | None = None,
):
    """ """
    fabric_n = fabric.points.shape[0]
    rigid_mold_id = np.sum([fabric.get_n_fibers_in_bundle(i) for i in range(fabric.get_n_bundles())]) + 1

    d = np.linalg.norm(fabric.points[None, :, :] - fabric.points[:, None, :], axis=-1)
    min_dist = d[d.nonzero()].min()
    if rigid_mold_params:
        mold_points, mold_connections = make_cyl_mold(*rigid_mold_params)
        rigid_mold = RigidMold(
            points=mold_points,
            point_ids=np.full((mold_points.shape[0],), rigid_mold_id),
            connections=mold_connections,
        )
    else:
        rigid_mold = None

    def build_step_bcs(step_factor):
        step_bcs = pin_fiber_ends(fabric)
        if rigid_mold is not None:
            step_bcs += [DirichletBC(index=i, component=0, value=0.0, bc_type=BCType.NODE) for i in range(fabric_n, fabric_n + rigid_mold.points.shape[0])]
            step_bcs += [DirichletBC(index=i, component=1, value=dir_step * step_factor, bc_type=BCType.NODE) for i in range(fabric_n, fabric_n + rigid_mold.points.shape[0])]
            step_bcs += [DirichletBC(index=i, component=2, value=0.0, bc_type=BCType.NODE) for i in range(fabric_n, fabric_n + rigid_mold.points.shape[0])]
        return step_bcs

    dyn_bcs, _ = create_bc_schedule(build_step_bcs, parameter_steps=[ii + 1 for ii in range(pseudoT)])
    print('dynamic boundary conditions generated!')

    E = 0.5
    diameter = fabric.diameters[0] if hasattr(fabric, 'diameters') else fabric.diameter
    A = (diameter / 2) ** 2 * np.pi
    u, _, _ = solve_fiber_mechanics_bvp(
        fabric=fabric,
        rigid_mold=rigid_mold,
        materials=[VTMSFiberMaterial(id=0, E=E, A=A)],
        boundary_conditions=dyn_bcs,
        contact_options=contact_params,
        solver_options=SolverOptions(
            linear_solve_type=LinearSolverType.SPSOLVE_PYPARDISO,
            nonlinear_max_iter=1000,
            linear_max_iter=500,
        ),
        plot_convergence=False,
        filename_base=filename_base,
        pseudotime_iters=len(dyn_bcs),
        blow_up_threshold=5,
        pre_strain=pre_strain,
    )
    u = u.reshape((-1, 3))
    return u, fabric, rigid_mold


args = {
    'fabric': read_fib('experiments/benchmarks/rigidmold/pin_and_bundle.bdb'),
    'filename_base': 'rigid_mold/EZ_Jul27/CYL_19Tow_D0p02_M0p001_MDratio1p05_piecewise_',
    'pseudoT': 30,
    'rigid_mold_params': ((5.0, 0.86), 0.4, 4.0, 0.2),
    'dir_step': -0.0,
    'pre_strain': -0.141373887,
    'contact_params': ContactParams(
        self_adjacency_block=10000,
        contact_constitutive_model=elastic_contact_truss_piecewise_linear,
        D_stiffness_to_E_ratio=1.0,
        M_stiffness_to_E_ratio=0.0000,
        M_to_D_ratio=1.05,
        C_to_D_ratio=0.5,
        contact_search_alpha=4.0,
    ),
}

if __name__ == "__main__":
    test_args = dict(args)
    test_args['pseudoT'] = 2
    u, fabric, mold = run_mold(**test_args)

