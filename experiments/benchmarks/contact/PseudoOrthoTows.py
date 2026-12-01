from copy import deepcopy
from fe_jax.helper import *
import matplotlib.pyplot as plt
import numpy as np

from experiments.common import create_fiber_bundle, pin_fiber_ends, create_bc_schedule
# jax.config.update("jax_disable_jit", True)


def run_orthogonalTows(
    n_elements: list[int],
    X: list[tuple],
    DirichletBC_ends: list[tuple],
    pseudoT: int,
    filename_base: str | None,
    contact_params: ContactParams,
):
    """ """
    fabric = create_fiber_bundle(
        n_elements=n_elements,
        X0=[x[0] for x in X],
        XN=[x[1] for x in X],
        bundle_offsets=[0, 3, 6],
        material_ids=[0, 1],
        diameters=[0.1, 0.1],
    )

    def build_step_bcs(step_factor):
        bcs = []
        # Bundle 0: fibers 0..2
        bcs.extend(pin_fiber_ends(fabric, bundle_ids=0, components=(0,), value=DirichletBC_ends[0][0] * step_factor))
        bcs.extend(pin_fiber_ends(fabric, bundle_ids=0, components=(1, 2), value=0.0))
        # Bundle 1: fibers 3..5
        bcs.extend(pin_fiber_ends(fabric, bundle_ids=1, components=(0,), value=DirichletBC_ends[3][0] * step_factor))
        bcs.extend(pin_fiber_ends(fabric, bundle_ids=1, components=(1, 2), value=0.0))
        return bcs

    dyn_bcs, _ = create_bc_schedule(build_step_bcs, parameter_steps=[i + 1 for i in range(pseudoT)])

    E = 1e9
    A = (fabric.diameters[0] / 2) ** 2 * np.pi
    u, _, _ = solve_fiber_mechanics_bvp(
        fabric=fabric,
        materials=[
            VTMSFiberMaterial(id=int(fabric.get_material_id(i)), E=E, A=A) for i in range(fabric.get_n_bundles())
        ],
        boundary_conditions=dyn_bcs,
        contact_options=contact_params,
        solver_options=SolverOptions(
            linear_solve_type=LinearSolverType.SPSOLVE_PYPARDISO,
            nonlinear_max_iter=20,
            linear_max_iter=500,
        ),
        pseudotime_iters=pseudoT,
        filename_base=filename_base,
        blow_up_threshold=1e6,
        plot_convergence=False,
    )
    return u, fabric


args = {
    'n_elements': [40] * 6,
    'X': [
        [[0.05, -1, 0.05], [0.05, 1, 0.05]],
        [[0.05, -1, -0.05], [0.05, 1, -0.05]],
        [[0.05 + 0.1 * np.sqrt(3) / 2, -1, 0.0], [0.05 + 0.1 * np.sqrt(3) / 2, 1, 0.0]],
        [[-0.05 - 0.1 * np.sqrt(3) / 2, 0, -1], [-0.05 - 0.1 * np.sqrt(3) / 2, 0, 1]],
        [[-0.05, 0.05, -1], [-0.05, 0.05, 1]],
        [[-0.05, -0.05, -1], [-0.05, -0.05, 1]],
    ],
    'DirichletBC_ends': [
        *[[-0.005, 0, 0]] * 3,
        *[[0.005, 0, 0]] * 3,
    ],
    'contact_params': ContactParams(
        self_adjacency_block=10000,
        contact_constitutive_model=elastic_contact_truss_exponential,
        D_stiffness_to_E_ratio=0.25,
        contact_search_alpha=1.4,
        M_to_D_ratio=1.25,
        C_to_D_ratio=1.0,
        M_stiffness_to_E_ratio=1.0 / 100.0,
    ),
    'pseudoT': 5,
    'filename_base': None,
}


if __name__ == "__main__":
    run_orthogonalTows(**args)
# args['filename_base'] = 'ContactStiffnessModel/Linear_DirichletTest'
# args['contact_stiffness_model'] = contact_stiffness_linear
# ul_whole,fl_whole = run_orthogonalTows(**args)
# args['filename_base'] = 'ContactStiffnessModel/Piecewise_DirichletTest'
# args['contact_stiffness_model'] = contact_stiffness_piecewise_linear
# up_whole,fp_whole = run_orthogonalTows(**args)
# args['filename_base'] = 'ContactStiffnessModel/Exponential_DirichletTest'
# args['contact_stiffness_model'] = contact_stiffness_exponential
# ue_whole,fe_whole = run_orthogonalTows(**args)

# args['contact_search_radius'] = 0.25
# args['filename_base'] = 'ContactStiffnessModel/Linear_HalfS_DirichletTest'
# args['contact_stiffness_model'] = contact_stiffness_linear
# ul_half,fl_half = run_orthogonalTows(**args)
# args['filename_base'] = 'ContactStiffnessModel/Piecewise_HalfS_DirichletTest'
# args['contact_stiffness_model'] = contact_stiffness_piecewise_linear
# up_half,fp_half = run_orthogonalTows(**args)
# args['filename_base'] = 'ContactStiffnessModel/Exponential_HalfS_DirichletTest'
# args['contact_stiffness_model'] = contact_stiffness_exponential
# ue_half,fe_half = run_orthogonalTows(**args)

def get_min(fabric,i,j):
    fi = fabric.get_fiber_points(0,i)
    fj = fabric.get_fiber_points(0,j)
    D = np.linalg.norm(fi[None,:,:] - fj[:,None,:],axis=-1)
    return D[D.nonzero()].min()

def get_mins(fabric):
    n = fabric.get_n_fibers_in_bundle(0)
    M = []
    for i in range(n):
        for j in range(i+1,n):
            print(f"({i},{j}) - {get_min(fabric,i,j)}")
            M.append(get_min(fabric,i,j))
    return np.array(M).min()

# print(f"{get_mins(fl_whole):0.6f}")
# print(f"{get_mins(fp_whole):0.6f}")
# print(f"{get_mins(fe_whole):0.6f}")
# print(f"{get_mins(fl_half):0.6f}")
# print(f"{get_mins(fp_half):0.6f}")
# print(f"{get_mins(fe_half):0.6f}")
