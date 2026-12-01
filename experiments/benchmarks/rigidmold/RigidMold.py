from copy import deepcopy
import scipy as sp
from fe_jax.helper import *
import matplotlib.pyplot as plt
import numpy as np

from experiments.common import (
    build_custom_hex,
    create_fiber_bundle,
    pin_fiber_ends,
    create_bc_schedule,
)
# jax.config.update("jax_disable_jit", True)


def make_cyl_mold(yz_center, R, L, dx):
    d_theta = 2 * np.arcsin(dx / (2 * R))
    theta = np.linspace(0, 2 * np.pi, int(2 * np.pi / d_theta))
    X = np.linspace(-L / 2, L / 2, int(L / dx))
    Y = yz_center[0] + R * np.cos(theta[:-1])
    Z = yz_center[1] + R * np.sin(theta[:-1])
    P = np.vstack([np.vstack([np.full((Y.shape[0],), x), Y, Z]).T for x in X])

    kd_tree = sp.spatial.cKDTree(P)
    C = np.array(list(kd_tree.query_pairs(r=1.1 * dx)))
    if C.shape[0] == 0:
        C = np.zeros((0, 2), dtype=np.int32)
    return P, C


def run_mold(
    n_elements: list[int],
    X0: list[tuple],
    XN: list[tuple],
    contact_params: ContactParams,
    diameter: float,
    pseudoT: int,
    dir_step: float,
    filename_base: str | None = None,
    rigid_mold_params: list | tuple | None = None,
):
    """ """
    fabric = create_fiber_bundle(
        n_elements=n_elements,
        X0=X0,
        XN=XN,
        diameters=diameter,
    )
    bcs = pin_fiber_ends(fabric)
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

    E = 1e9
    A = (fabric.diameters[0] / 2) ** 2 * np.pi
    print(f"{min(min_dist / 2, fabric.diameters[0] / 2)}")
    u, _, _ = solve_fiber_mechanics_bvp(
        fabric=fabric,
        rigid_mold=rigid_mold,
        materials=[VTMSFiberMaterial(id=0, E=E, A=A)],
        boundary_conditions=dyn_bcs,
        contact_options=contact_params,
        solver_options=SolverOptions(
            linear_solve_type=LinearSolverType.SPSOLVE_PYPARDISO,
            nonlinear_max_iter=20,
            linear_max_iter=500,
        ),
        plot_convergence=False,
        filename_base=filename_base,
        pseudotime_iters=len(dyn_bcs),
        blow_up_threshold=1e3,
    )
    u = u.reshape((-1, 3))
    return u, fabric, rigid_mold

# u,f = run_threeFiberTow(
#     n_elements=[10, 10, 10],
#     X0=[[0, 0, -1], [0.1, 0, -1], [0.5 * 0.1, np.sqrt(3) / 2 * 0.1, -1]],
#     XN=[[0, 0, 1], [0.1, 0, 1], [0.5 * 0.1, np.sqrt(3) / 2 * 0.1, 1]],
#     contact_search_radius=0.25,
#     NeumannForce = 1E5
# )
args = {
    'n_elements': [40] * 3,
    'X0': [[-0.05, 0, -1], [0.05, 0, -1], [0, np.sqrt(3) / 2 * 0.1, -1]],
    'XN': [[-0.05, 0, 1], [0.05, 0, 1], [0, np.sqrt(3) / 2 * 0.1, 1]],
    'filename_base': 'rigid_mold/pypardiso_NEW',
    'pseudoT': 5,
    'diameter': 0.1,
    'rigid_mold_params': ((-0.5, 0), 0.25, 1.0, 0.025),
    'dir_step': 0.005,
    'contact_params': ContactParams(
        self_adjacency_block=10000,
        contact_constitutive_model=elastic_contact_truss_exponential,
        D_stiffness_to_E_ratio=0.25,
        M_to_D_ratio=1.25,
        C_to_D_ratio=1.0,
        M_stiffness_to_E_ratio=1.0 / 100.0,
        contact_search_alpha=4.0,
    ),
}

args31 = {
    'n_elements': [80] * 31,
    'X0': [[i[0], i[1], 2] for i in build_custom_hex([2, 5, 6, 5, 6, 5, 2], 0.1)],
    'XN': [[i[0], i[1], -2] for i in build_custom_hex([2, 5, 6, 5, 6, 5, 2], 0.1)],
    'filename_base': 'ThirtyOneFiberTow/ThirtyOneFiberTow_LessStiffContact',
    'pseudoT': 100,
    'diameter': 0.1,
    'rigid_mold_params': ((0.75, 0), 0.3, 4.0, 0.025),
    'dir_step': -0.005,
    'contact_params': ContactParams(
        self_adjacency_block=10000,
        contact_constitutive_model=elastic_contact_truss_exponential,
        D_stiffness_to_E_ratio=0.25,
        M_to_D_ratio=1.25,
        C_to_D_ratio=1.0,
        M_stiffness_to_E_ratio=1.0 / 100.0,
        contact_search_alpha=2.0,
    ),
}


def get_min(fabric, i, j):
    fi = fabric.get_fiber_points(0, i)
    fj = fabric.get_fiber_points(0, j)
    D = np.linalg.norm(fi[None, :, :] - fj[:, None, :], axis=-1)
    return D[D.nonzero()].min()


def get_mins(fabric):
    n = fabric.get_n_fibers_in_bundle(0)
    M = []
    for i in range(n):
        for j in range(i + 1, n):
            print(f"({i},{j}) - {get_min(fabric, i, j)}")
            M.append(get_min(fabric, i, j))
    return np.array(M).min()


def contact_test_case():
    H = build_custom_hex([2, 5, 6, 5, 6, 5, 2], 0.1)
    fabric = create_fiber_bundle(
        n_elements=[80] * 31,
        X0=[[i[0], i[1], 2] for i in H],
        XN=[[i[0], i[1], -2] for i in H],
        diameters=0.1,
    )
    point_fiber_ids = np.concatenate(
        [
            np.full((fabric.fiber_offsets[i + 1] - fabric.fiber_offsets[i],), i)
            for i in range(fabric.fiber_offsets.shape[0] - 1)
        ]
    )
    mold_points, mold_connections = make_cyl_mold(*((-0.65, 0), 0.3, 4.0, 0.025))
    mold = RigidMold(
        points=mold_points,
        point_ids=np.full((mold_points.shape[0],), point_fiber_ids.max() + 1),
        connections=mold_connections,
    )
    points = np.vstack([fabric.points, mold.points])
    ids = np.concatenate([point_fiber_ids, mold.point_ids])
    return fabric, mold, points, ids


if __name__ == "__main__":
    u, fabric, mold = run_mold(**args)

