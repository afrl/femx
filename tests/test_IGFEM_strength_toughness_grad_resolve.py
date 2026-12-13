import meshio
import numpy as np

from helper import *
from fe_jax.igfem_mesh import *

import os
import sys
import pyvista as pv
import time
jax.config.update("jax_enable_x64", True)   #   True or comment out both works. False cause incorrect result
from fe_jax.write_vtk import *
from fe_jax.plot_results import plot_comparison, plot_grad_table, PARAM_NAMES
from fe_jax.linear_elasticity_dmg import *
from fe_jax.linear_elasticity_dmg_resolved import damage_elastic_isotropic_resolved_vmap, N_ISV_RESOLVED

# jax.config.update("jax_disable_jit", True)
# jax.config.update("jax_log_compiles", True)
 

def test_fea_solve_dmg(t_total=500):
    args = {}
    num_fib = 1    # 1, 2, 4, 9, 16, 23, 33, 36, 46, 49, 60, 64
    args['t_total']  = t_total    # number of load steps; 500 matches IGFEM_ref
    # args['dir_path'] = "debug"
    args['dir_path'] = f"strength_toughness_grad_resolve/t{args['t_total']}_{num_fib}fib"
    # args['dir_path'] = f"test_IGFEM_strength_toughness_grad_resolve"
    args['strain_max'] = 0.012
    dt = 10/args['t_total']

    # Create the directory (and any necessary parent directories)
    args['out_dir'] = os.path.join("tests/output",args['dir_path'])
    args['vtk_dir'] = os.path.join(args['out_dir'],"vtks")
    args['ref_dir'] = os.path.join("tests/IGFEM_ref",f"{num_fib}fib_t{args['t_total']}")
    os.makedirs(args['out_dir'], exist_ok=True)
    os.makedirs(args['vtk_dir'], exist_ok=True)

    # Read in the mesh (IGFEM)
    mesh     = pv.read(f'tests/meshes/IGFEM_{num_fib}fib.vtk')
    vtk_mesh = mesh.copy()
    vtk_mesh.save(args['vtk_dir'] + f"/fea_solve_out_{0}.vtk")

    points = np.array(mesh.points, dtype=np.float64)[:,0:2]
    cells  = np.array(mesh.cells, dtype=np.uint64)
    print("# DoFs = ", 2 * points.shape[0])

    num_cells = len(mesh.celltypes)
    # {material: {shape: (cells, cell_ids)}} with only the shapes present in the mesh (tri, quad, polygon5, ...)
    cell_groups = sort_cells_by_material(mesh)

    length = (np.max(mesh.points[:,0]) - np.min(mesh.points[:,0]))

    # Sizes of arrays
    U = 2  # number of solution components


    dx_increment = args['strain_max'] * length / args['t_total']

    # Define Dirichlet boundary conditions
    '''
    this BC locks the dx AND dy on both lhs and rhs 
    '''
    # 1. Create an array of strains for every time step: [strain*1, strain*2, ..., strain*t_total]
    steps = jnp.arange(1, args['t_total'] + 1, dtype=jnp.float64)
    dxs = dx_increment * steps

    # LHS and RHS
    LHS = np.where(points[:,0]==np.min(points[:,0]))[0]
    RHS = np.where(points[:,0]==np.max(points[:,0]))[0]
    boundary_points = np.concatenate((LHS,RHS))
    
    # An array that is (# of constrainted DoFs, 2) with structure [point index][component of solution]
    dirichlet_bcs = []
    for j in range(U):
        for i in boundary_points:
            # Set value to 0.0 by default
            val = 0.0
            # If it's x-displacement (j=0) and on the RHS, use time-varying dxs
            if j == 0 and i in RHS:
                val = dxs
            dirichlet_bcs.append(DirichletBC(index=i, component=j, value=val))

    '''    
    # An array that is (# of constrainted DoFs, 2) with structure [point index][component of solution]
    dirichlet_bcs = np.zeros((U * boundary_points.shape[0], 2), dtype=np.uint64)
    for i,bp in enumerate(boundary_points):
        for j in range(U):
            dirichlet_bcs[U * i + j, 0] = bp
            dirichlet_bcs[U * i + j, 1] = j
    # Values of the Dirichlet boundary conditions matching 'dirichlet_bcs'
    dirichlet_values_init = np.zeros((boundary_points.shape[0], 2))
    '''    

    # Set material properties
    @partial(jax.jit, static_argnames=('Q',))
    def matrix_properties(cells, Q: int):
        # Neat 5220 Epoxy
        matrix_mat_params_eqm = jnp.zeros(shape=(cells.shape[0], Q, 11))
        matrix_mat_params_eqm = matrix_mat_params_eqm.at[:, :, 0].set(3900)     # E   MPa
        matrix_mat_params_eqm = matrix_mat_params_eqm.at[:, :, 1].set(0.39)     # nu
        # Epoxy damage properties
        matrix_mat_params_eqm = matrix_mat_params_eqm.at[:, :, 2].set(0.95)     # P1, A
        matrix_mat_params_eqm = matrix_mat_params_eqm.at[:, :, 3].set(2.0)      # P2, B
        matrix_mat_params_eqm = matrix_mat_params_eqm.at[:, :, 4].set(10.0)     # mu_visc
        matrix_mat_params_eqm = matrix_mat_params_eqm.at[:, :, 5].set(0.35)     # eps_c
        matrix_mat_params_eqm = matrix_mat_params_eqm.at[:, :, 6].set(0.04)     # eps_t
        # Epoxy hardening properties
        matrix_mat_params_eqm = matrix_mat_params_eqm.at[:, :, 7].set(79)       # sigmay_c  MPa
        matrix_mat_params_eqm = matrix_mat_params_eqm.at[:, :, 8].set(62)       # sigmay_t  MPa
        matrix_mat_params_eqm = matrix_mat_params_eqm.at[:, :, 9].set(2e4)      # H_ro, a
        matrix_mat_params_eqm = matrix_mat_params_eqm.at[:, :, 10].set(12)      # n_ro, b
        return matrix_mat_params_eqm

    @partial(jax.jit, static_argnames=('Q',))
    def fiber_properties(cells, Q: int):
        # IM7 Fiber
        fiber_mat_params_eqm = jnp.zeros(shape=(cells.shape[0], Q, 5))
        fiber_mat_params_eqm = fiber_mat_params_eqm.at[:, :, 0].set(233e3)      # E_xx
        fiber_mat_params_eqm = fiber_mat_params_eqm.at[:, :, 1].set(23.1e3)     # E_yy
        fiber_mat_params_eqm = fiber_mat_params_eqm.at[:, :, 2].set(0.2)        # nu_xy
        fiber_mat_params_eqm = fiber_mat_params_eqm.at[:, :, 3].set(8.96e3)     # G_xy
        fiber_mat_params_eqm = fiber_mat_params_eqm.at[:, :, 4].set(8.27e3)     # G_yz
        return fiber_mat_params_eqm

    # Intialize internal_state_eqi
    @partial(jax.jit, static_argnames=('Q',))
    def matrix_ISV(cells, Q: int):
        matrix_internal_state_eqi = jnp.zeros(shape=(cells.shape[0], Q, N_ISV_RESOLVED))
        matrix_internal_state_eqi = matrix_internal_state_eqi.at[...,0:3].set(0)    # e11, e22, e12
        matrix_internal_state_eqi = matrix_internal_state_eqi.at[...,3:6].set(0)    # s11, s22, s12
        matrix_internal_state_eqi = matrix_internal_state_eqi.at[...,6]  .set(0)    # D
        matrix_internal_state_eqi = matrix_internal_state_eqi.at[...,7]  .set(0)    # Y
        matrix_internal_state_eqi = matrix_internal_state_eqi.at[...,8]  .set(0)    # tau0
        matrix_internal_state_eqi = matrix_internal_state_eqi.at[...,9]  .set(0)    # vM0
        matrix_internal_state_eqi = matrix_internal_state_eqi.at[...,10] .set(dt)   # dt
        matrix_internal_state_eqi = matrix_internal_state_eqi.at[...,11:14].set(0)  # e11, e22, e12 of the previous step
        matrix_internal_state_eqi = matrix_internal_state_eqi.at[...,14:17].set(0)  # s11, s22, s12 of the previous step
        return matrix_internal_state_eqi

    @partial(jax.jit, static_argnames=('Q',))
    def fiber_ISV(cells, Q: int):
        fiber_internal_state_eqi = jnp.zeros(shape=(cells.shape[0], Q, 7))
        fiber_internal_state_eqi = fiber_internal_state_eqi.at[...,0:3].set(0)     # e11
        fiber_internal_state_eqi = fiber_internal_state_eqi.at[...,3:6].set(0)     # e22
        fiber_internal_state_eqi = fiber_internal_state_eqi.at[...,6]  .set(0)  # D
        return fiber_internal_state_eqi

    # (constitutive model, material parameters, initial ISV) of each material group
    materials = {
        "matrix": (damage_elastic_isotropic_resolved_vmap, matrix_properties, matrix_ISV),
        "fiber":  (elastic_orthotropic,           fiber_properties,  fiber_ISV),
    }

    # One element batch per (material, cell shape) present in the mesh
    element_batches = []
    batch_cell_ids = []     # mesh cell index of each element, per batch
    for name, shapes in cell_groups.items():
        constitutive_model, get_properties, init_ISV = materials[name]
        for shape, (cells_en, cell_ids) in shapes.items():
            fe_type = igfem_element_type(shape)
            Q = get_quadrature(fe_type=fe_type)[0].shape[0]    # number of quadrature points
            element_batches.append(ElementBatch(
                fe_type=fe_type,
                connectivity_en=cells_en,
                constitutive_model=constitutive_model,
                material_params=get_properties(cells_en, Q),
                internal_state=init_ISV(cells_en, Q),
                n_dofs_per_basis=2,
            ))
            batch_cell_ids.append(cell_ids)
            print(f"{name} {shape}: {cells_en.shape[0]} cells, Q = {Q}")

    print('Start Deformation Loop')

    # The 11 matrix parameters set by matrix_properties, the same in every matrix element and quad point
    is_matrix = [b.constitutive_model is damage_elastic_isotropic_resolved_vmap for b in element_batches]
    theta = next(b.material_params[0, 0] for b, m in zip(element_batches, is_matrix) if m)

    def run(theta):
        """[strength, toughness] with the matrix parameters theta, and the forward solution as aux."""
        batches = [b.replace(material_params=jnp.broadcast_to(theta, b.material_params.shape)) if m else b
                   for b, m in zip(element_batches, is_matrix)]
        u_history, ISV_be_history = solve_bvp_quasi(
            element_residual_func=linear_elasticity_residual,
            vertices_vd=points,
            element_batches=batches,
            boundary_conditions=dirichlet_bcs,
            solver_options=SolverOptions(
                # linear_solve_type=LinearSolverType.DENSE_INVERSE_JNP,
                linear_precond_type=PreconditionerType.JACOBI,
                linear_solve_type=LinearSolverType.CG_JAX_SCIPY,#_W_INFO,
                # linear_solve_type=LinearSolverType.SPSOLVE_CUPY,
                linear_max_iter=10000,
            ),
        )

        # Objective
        s11_global, _, _ = calculate_global_stress(ISV_be_history, batches, points)
        # Strength: the first peak of the s11 curve
        strength = calculate_strength(s11_global)
        # Toughness
        toughness = calculate_toughness(s11_global, args['strain_max'])
        J = jnp.stack([strength, toughness])
        return J, (J, s11_global, u_history, ISV_be_history)

    # d[strength, toughness]/dp, (2, 11), through the whole loading. Forward mode, since reverse mode cannot go
    # through the Newton while_loop of solve_bvp_quasi; has_aux returns the forward solution of the same pass.
    grad_om, (J, s11_global, u_history, ISV_be_history) = jax.jacfwd(run, has_aux=True)(theta)

    # grad: AD dJ/dp, unscaled, rows objective_names, columns param_names; multiply by theta for p * dJ/dp in MPa
    objective_names = ['strength', 'toughness']
    theta = np.asarray(theta)
    grad_om = np.asarray(grad_om)
    args['files_dir'] = os.path.join(args['out_dir'], "files")
    os.makedirs(args['files_dir'], exist_ok=True)
    out_path = os.path.join(args['files_dir'], f"grad_{num_fib}fib_t{args['t_total']}.npz")
    np.savez(out_path, grad=grad_om, J=np.asarray(J), objective_names=np.array(objective_names),
             s11=np.asarray(s11_global), applied_strain=np.asarray(dxs / length), theta=theta,
             param_names=np.array(PARAM_NAMES))
    print(f"Saved to {out_path}")

    # One table per objective
    for o, (name, symbol) in enumerate(zip(objective_names, ['S', 'G'])):
        plot_grad_table(PARAM_NAMES, theta, grad_om[o], symbol, f"{name} = {J[o]:.4g} MPa",
                        os.path.join(args['out_dir'], f"grad_table_{name}.png"))

    n_total_dofs = u_history.shape[1]

    # Post-process: write VTK files
    print('Post-process')
    for i, bc in enumerate(u_history):
        time_step = i + 1
        print("Time step =", i+1)
        
        # Extract the state at time i
        u_i = u_history[i]
        ISV_be_i = jax.tree_util.tree_map(lambda x: x[i], ISV_be_history)

        # write and save to vtk
        vtk_mesh = write2VTK_ISV(args,mesh,u_i,ISV_be_i,batch_cell_ids)
        vtk_mesh.save(args['vtk_dir'] + f"/fea_solve_out_{time_step}.vtk")
    # zip_folder(args['vtk_dir'], args['vtk_dir']+'.zip')

    return n_total_dofs, args, vtk_mesh

if __name__ == "__main__":
    t_start = time.perf_counter()

    # with jax.profiler.trace("./jax-trace_new", create_perfetto_trace=True):
    # Optional number of load steps, e.g. `python tests/test_IGFEM_strength_toughness_grad_resolve.py 2000`
    n_total_dofs, args, vtk_mesh = test_fea_solve_dmg(int(sys.argv[1]) if len(sys.argv) > 1 else 500)

    t_end = time.perf_counter()
    total_time = t_end - t_start
    print("Time used:", total_time)
    
    with open(os.path.join(args['out_dir'], "statistics.txt"), "w") as f:
        f.write(f"Number of dofs: {n_total_dofs}\n")
        f.write(f"Total Solver time: {total_time} seconds\n")

    # Plot against the IGFEM reference, outside the timed region
    plot_comparison(args, vtk_mesh)
