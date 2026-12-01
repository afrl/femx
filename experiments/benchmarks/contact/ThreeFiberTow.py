import matplotlib.pyplot as plt
import numpy as np
from fe_jax.helper import *
from experiments.common.generators import create_fiber_bundle
from experiments.common.bcs import pin_fiber_ends, apply_point_load


def run_threeFiberTow(
    n_elements: list[int],
    X0: list[tuple],
    XN: list[tuple],
    contact_search_radius: float,
    NeumannForce,
    filename_base: str | None = None,
):
    """ """
    fabric = create_fiber_bundle(n_elements=n_elements, X0=X0, XN=XN)
    bcs = [
        *pin_fiber_ends(fabric, components=(0, 1, 2)),
        *apply_point_load(fabric, value=NeumannForce, component=0, node_fraction=0.5, span=3),
    ]
    write_vtk(fabric,get_output(filename="contact/threeFiberTow_pre.vtk"))

    d = np.linalg.norm(fabric.points[None,:,:]-fabric.points[:,None,:],axis=-1)
    min_dist = d[d.nonzero()].min()
    E = 1e9
    A = (fabric.diameters[0]/2)**2*np.pi
    print(f"EA/N = {E*A/NeumannForce}")
    print(f"{min(min_dist/2,fabric.diameters[0]/2)}")
    u, _, _ = solve_fiber_mechanics_bvp(
        fabric=fabric,
        materials=[VTMSFiberMaterial(id=0, E=E, A=A)],
        boundary_conditions=bcs,
        contact_options= ContactParams(
            self_adjacency_block       = 10000,
            contact_constitutive_model = elastic_contact_truss_exponential,
            D_stiffness_to_E_ratio     = 0.25,
            # contact_search_radius   = contact_search_radius,
            contact_search_alpha       = 2.5,
            M_to_D_ratio            = 1.25,
            C_to_D_ratio               = 1.0,
            M_stiffness_to_E_ratio  = 1.0/100.0,
            contact_backend = ContactBackend.SCIPY_KDTREE,
        ),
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
    )
    u = u.reshape((-1,3))

    return u,fabric

if __name__ == '__main__':
    u,f = run_threeFiberTow(
        n_elements=[10, 10, 10],
        X0=[[0, 0, -1], [0.1, 0, -1], [0.5 * 0.1, np.sqrt(3) / 2 * 0.1, -1]],
        XN=[[0, 0, 1], [0.1, 0, 1], [0.5 * 0.1, np.sqrt(3) / 2 * 0.1, 1]],
        contact_search_radius=0.25,
        NeumannForce = 1E5,
        filename_base = 'test_ThreeFiberTow'
    )
    u_saved = np.load('output/experimentDirUpdate/ThreeFiberTow.npy')
    assert np.allclose(u,u_saved,atol=1e-14), 'something went wrong in ThreeFiberTow'
    print('ThreeFiberTow PASSED!')
