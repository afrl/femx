from fe_jax.helper import *
import pytest
import matplotlib.pyplot as plt
import numpy as np
from copy import deepcopy
# jax.config.update("jax_disable_jit", True)
import jax.extend

from fe_jax.fiber_mechanics import create_fiber_bundle, pin_fiber_ends


if __name__ == '__main__':
    print(jax.extend.backend.get_backend().platform)


def make_bundle(n_elements: list[int], X0: list[tuple], XN: list[tuple], NeumannForce):
    fabric = create_fiber_bundle(
        n_elements=n_elements,
        X0=X0,
        XN=XN,
        diameters=0.1,
    )

    bcs = pin_fiber_ends(fabric, ends="both", components=(0, 1, 2))

    for fiber_id, n_el in enumerate(n_elements):
        start_idx = fabric.fiber_offsets[fiber_id]
        mid_idx = start_idx + int(n_el / 2)
        for s in (-1, 0, 1):
            bcs.append(
                NeumannBC(
                    bc_type=BCType.NODE,
                    component=1,
                    index=mid_idx + s,
                    value=NeumannForce,
                )
            )

    return fabric, bcs

def run_threeFiberTow(
    n_elements: list[int],
    X0: list[tuple],
    XN: list[tuple],
    contact_params: ContactParams,
    NeumannForce,
    filename_base = 'PseudoTimeNeumann_in_y/incrementalLoad',
    pre_strain = None,
):
    """ """
    fabric, bcs = make_bundle(n_elements=n_elements, X0=X0, XN=XN,NeumannForce=NeumannForce)
    dyn_bcs = []
    for nf in NeumannForce:
        print(nf)
        temp_bcs =deepcopy(bcs)
        for bc in temp_bcs:
            if isinstance(bc,NeumannBC):
                bc.value = nf
        dyn_bcs.append(temp_bcs)

    d = np.linalg.norm(fabric.points[None,:,:]-fabric.points[:,None,:],axis=-1)
    min_dist = d[d.nonzero()].min()
    E = 1e9
    A = (fabric.diameters[0]/2)**2*np.pi
    print(f"EA/N = {E*A/NeumannForce}")
    print(f"{min(min_dist/2,fabric.diameters[0]/2)}")
    u, _, _ = solve_fiber_mechanics_bvp(
        fabric=fabric,
        materials=[VTMSFiberMaterial(id=0, E=E, A=A)],
        boundary_conditions=dyn_bcs,
        contact_options=contact_params,
        solver_options=SolverOptions(
            # linear_solve_type=LinearSolverType.CG_JAX_SCIPY_W_INFO,
            # linear_precond_type=PreconditionerType.JACOBI,
            linear_solve_type=LinearSolverType.SPSOLVE_PYPARDISO,
            nonlinear_max_iter=100,
            linear_max_iter=500,
            max_linear_displacement=min(min_dist,fabric.diameters[0])/2,
        ),
        plot_convergence=False,
        filename_base=filename_base,
        pseudotime_iters=len(dyn_bcs),
        debug_info = None,
        pre_strain=pre_strain,
        # debug_info=make_debug_info(
        #     flags = [
        #         (DebugOutputQuantities.NODE_SOLUTION,DebugOutputStage.TIME_STEP),
        #         (DebugOutputQuantities.NODE_RESIDUAL,DebugOutputStage.TIME_STEP),
        #         (DebugOutputQuantities.ELEMENT_JACOBIAN,DebugOutputStage.NONLINEAR_SOLVE),
        #         (DebugOutputQuantities.ELEMENT_RESIDUAL,DebugOutputStage.NONLINEAR_SOLVE),
        #     ],
        #     filename = 'test_hdf5/PseudoThreeFiberTow.h5'
        # )
    )
    u = u.reshape((-1,3))
    fabric.points = fabric.points + u

    D_D = np.linalg.norm(fabric.points[None,:,:]-fabric.points[:,None,:],axis=-1)
    min_d = D_D[D_D.nonzero()].min()
    return u,fabric,min_d

def get_args():
    args = {
        'n_elements':[40]*3,
        'X0':[[0, 0, -1], [0.1, 0, -1], [0.5 * 0.1, np.sqrt(3) / 2 * 0.1, -1]],
        'XN':[[0, 0, 1], [0.1, 0, 1], [0.5 * 0.1, np.sqrt(3) / 2 * 0.1, 1]],
        'NeumannForce':[(i+1)*1e5 for i in range(10)],
        # 'NeumannForce':[i*1e4 for i in range(10,101)],
        # 'filename_base':'ContactStiffnessModel/Linear_NeumannTest',
        'filename_base': None,
        'contact_params': ContactParams(
            self_adjacency_block       = 10000,
            contact_constitutive_model = elastic_contact_truss_piecewise_quadratic,
            D_stiffness_to_E_ratio     = 0.25,
            M_to_D_ratio               = 1.0,
            C_to_D_ratio               = 0.75,
            M_stiffness_to_E_ratio     = 0.0000001,
            contact_search_alpha       = 3,
        ),
        'pre_strain':0.0,
    }
    return args

@pytest.mark.slow
@pytest.mark.pseudotime
def test_PseudoThreeFiberTow():
    args = get_args()
    args['filename_base']=None
    X = []
    N = [10,20,40,80]
    for i in N:
        args['NeumannForce'] = np.linspace(1e5,1e6,i)
        X.append(run_threeFiberTow(**args))
    for i in range(len(X)):
        for j in range(i+1,len(X)):
            assert jnp.allclose(X[i][0],X[j][0], rtol=1e-11, atol=1e-12), (
                f"Solutions with {N[i]} and {N[j]} loading steps do not match."
            )
