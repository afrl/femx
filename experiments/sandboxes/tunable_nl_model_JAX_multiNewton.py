"""JAX GMRES/ILU continuation through shared boundary-temperature stages."""
import sys, os
sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

from fe_jax import *

import jax
import jax.numpy as jnp
import meshio
import time
from fe_jax.sparse_linear_solve import cupy_factor_scope
from multinewton_comparison_settings import (
    COMMON_TOLERANCES, DETAILED_DIAGNOSTICS, JAX_GMRES_RESTART, TEMPERATURES,
)

outputVTU = False

def custom_nl_scalar_diffusion(nl_kernel):
    """
    Factory for defining arbitrary nonlinear diffusion consitutive relations.

    returns a jax.tree_util.Partial object, ready to be used in the ElementBatch based solver flow
    """
    @jax.jit
    def custom_constitutive_law(dT_dx_ud, T_u, material_params_m):
        k = material_params_m[0]
        df_dx_ud = jnp.einsum("u,ud->ud", nl_kernel(T_u), dT_dx_ud)

        return k * df_dx_ud

    return jax.tree_util.Partial(custom_constitutive_law)    



if __name__=="__main__":
    U = 1 # Solution dimensionality (always 1)

    constitutive_model=custom_nl_scalar_diffusion(
        lambda x: jnp.ones_like(x) #+60*x**2+5*x**4+1.4*x**6
    ) # Should be even, positive
   
    rng = np.random.default_rng() # for random BC and parameter vals

    mesh = meshio.read("microscale_2D_r1.vtk")
    points = np.array(mesh.points, dtype=np.float32)[:, 0:2]
    cells = np.array(mesh.cells[0].data, dtype=np.uint64)
    mesh.cell_data["DomainIDs"][0] = np.array(
        mesh.cell_data["DomainIDs"][0], dtype=np.int64
    )
    cell_domain_ids = mesh.cell_data["DomainIDs"][0].flatten()

    # Extract cells for each subdomain
    matrix_cells = cells[cell_domain_ids == 0]
    fiber_cells = cells[cell_domain_ids == 1]

    # Define node sets
    min_xy = np.min(points, axis=0)
    max_xy = np.max(points, axis=0)
    left_points = np.isclose(points[:, 0], min_xy[0], atol=1e-16).nonzero()[0]
    right_points = np.isclose(points[:, 0], max_xy[0], atol=1e-16).nonzero()[0]
    bottom_points = np.isclose(points[:, 1], min_xy[1], atol=1e-16).nonzero()[0]
    top_points = np.isclose(points[:, 1], max_xy[1], atol=1e-16).nonzero()[0]


    boundaryHeatValue = 25.0

    # Boundary conditions:
    # - Fix left nodes to 0
    # - Fix right nodes to 80 for the initial linear solve
    # - Leave bottom and top flux free
    bcs = (
        [
            DirichletBC(bc_type=BCType.NODE, index=i, component=0, value=0.0)
            for i in left_points
        ]
        + [
            DirichletBC(
                bc_type=BCType.NODE, index=i, component=0, value=boundaryHeatValue
            )
            for i in right_points
        ]
    )

    fe_type = FiniteElementType(
        cell_type=CellType.triangle,
        family=ElementFamily.P,
        basis_degree=2,
        lagrange_variant=LagrangeVariant.equispaced,
        quadrature_type=QuadratureType.default,
        quadrature_degree=3,
    )

    E = cells.shape[0]  # number of elements
    Q = get_quadrature(fe_type=fe_type)[0].shape[0]  # number of quadrature points
    element_batches = [
        ElementBatch(
            fe_type=fe_type,
            n_dofs_per_basis=U,
            connectivity_en=matrix_cells,
            constitutive_model=constitutive_model,
            material_params=0.148 * jnp.ones((matrix_cells.shape[0],Q,1)),
        ),
        ElementBatch(
            fe_type=fe_type,
            n_dofs_per_basis=U,
            connectivity_en=fiber_cells,
            constitutive_model=constitutive_model,
            material_params=100 * jnp.ones((fiber_cells.shape[0],Q,1)),
        ),
    ]
    
    u_0_g = jnp.full(shape=(points.shape[0]*element_batches[0].n_dofs_per_basis),fill_value=0.0) 
    u, residual, element_batches = solve_bvp(
        element_residual_func=heat_conduction_residual,
        vertices_vd=points,
        element_batches=element_batches,
        u_0_g=u_0_g,
        boundary_conditions=bcs,
        plot_convergence=False,
        solver_options=SolverOptions(
            linear_solve_type=LinearSolverType.CG_JAX_SCIPY_CSR,
            nonlinear_max_iter=5,
            linear_relative_tol=1e-12,
            nonlinear_absolute_tol=1e-10,
            linear_max_iter=5000,
            linear_precond_type=PreconditionerType.JACOBI,
            gmres_solve_method="incremental",
            linear_diagnostics=DETAILED_DIAGNOSTICS,
        ),
    )
    print("Final residual norm:", float(jnp.linalg.norm(residual)))
    print("Solution finite:", bool(jnp.isfinite(u).all()))

    if outputVTU == True:
        # Write output
        mesh.point_data["u"] = np.array(u)
        mesh.write("test_tunable_nl_model_JAX_80_to_100_linear_80.vtk")
    
    print("Solution range:", float(jnp.min(u)), float(jnp.max(u)))

    ###############################################################################################################
    ## Nonlinear
    ###############################################################################################################

    constitutive_model=custom_nl_scalar_diffusion(
        lambda x: 1 + 1e-3*x**2
    ) # Should be even, positive
    
    for i in range(len(element_batches)):
        element_batches[i] = element_batches[i].replace(
            constitutive_model = constitutive_model
        )

    # Keep both material conductivities fixed. Only change the right-boundary
    # temperature; the second stage starts from the nonlinear 80 solution.
    if DETAILED_DIAGNOSTICS:
        from multinewton_runtime_diagnostics import install_runtime_diagnostics
        start_diagnostics_stage = install_runtime_diagnostics()
    print("JAX GMRES/CuPy ILU settings:", COMMON_TOLERANCES,
          "restart:", JAX_GMRES_RESTART, "temperatures:", TEMPERATURES,
          "diagnostics:", DETAILED_DIAGNOSTICS, flush=True)
    total_solve_seconds = 0.0
    for boundary_temperature in TEMPERATURES:
        stage_start = time.perf_counter()
        bcs = (
            [DirichletBC(bc_type=BCType.NODE, index=i, component=0, value=0.0)
             for i in left_points]
            + [DirichletBC(bc_type=BCType.NODE, index=i, component=0,
                           value=boundary_temperature)
               for i in right_points]
        )
        print(f"solving nonlinear with JAX: right boundary = {boundary_temperature}", flush=True)
        u_initial = u
        ebc, maps, constraints, nnz, element_residual, force = preprocess_bvp(
            vertices_vd=points, element_batches=element_batches,
            element_residual_func=heat_conduction_residual, boundary_conditions=bcs,
        )
        options = SolverOptions(
            linear_solve_type=LinearSolverType.GMRES_JAX_SCIPY_CSR,
            linear_precond_type=PreconditionerType.ILU_CUPY,
            **COMMON_TOLERANCES,
            gmres_solve_method="incremental",
            gmres_restart=JAX_GMRES_RESTART,
            gmres_stopping_test="true_residual",
            ilu_synchronize=True,
            linear_diagnostics=DETAILED_DIAGNOSTICS,
        )
        if DETAILED_DIAGNOSTICS:
            start_diagnostics_stage(boundary_temperature, options)
        inner_solve = jax.jit(
            solve_nonlinear_step,
            static_argnames=["solver_options", "jacobian_nnz"],
        )
        jax.block_until_ready((u_initial, ebc))

        # Forward-only: no derivative or later step may retain an older factor.
        with cupy_factor_scope(retain_latest=True) as resource_owner:
            u, internal_states, residual, relative_error, info = inner_solve(
                element_residual_func=element_residual, ebc=ebc,
                assembly_map_b=maps, jacobian_nnz=nnz, u_0_g=u_initial,
                constraints=constraints, solver_options=options, f_ext=force,
                resource_owner=resource_owner,
            )
            element_batches = [
                batch.replace(internal_state=state)
                for batch, state in zip(element_batches, internal_states, strict=True)
            ]
            jax.block_until_ready((u, residual, internal_states, relative_error, info))
            jax.effects_barrier()
            stage_seconds = time.perf_counter() - stage_start
        total_solve_seconds += stage_seconds

        residual_norm = float(jnp.linalg.norm(residual))
        relative_norm = float(relative_error)
        finite = bool(jnp.isfinite(u).all()) and bool(np.isfinite(residual_norm)) and bool(np.isfinite(relative_norm))
        converged = finite and (
            residual_norm <= options.nonlinear_absolute_tol
            or relative_norm <= options.nonlinear_relative_tol
        )
        print("Nonlinear final residual norm:", residual_norm, flush=True)
        print("Nonlinear relative residual norm:", relative_norm, flush=True)
        print("Newton iterations:", int(info.nonlinear_iterations), flush=True)
        print("Nonlinear solution finite:", finite, flush=True)
        print("Nonlinear solution range:", float(u.min()), float(u.max()), flush=True)
        print("Nonlinear converged:", converged, flush=True)
        print(f"JAX GMRES/ILU stage {boundary_temperature:g}: {stage_seconds:.6f} s", flush=True)
        if not converged:
            raise RuntimeError(f"JAX nonlinear stage at {boundary_temperature} did not converge; refusing to continue or compare its runtime.")
        

        if outputVTU == True:
            # Write output
            mesh.point_data["u"] = np.array(u)
            mesh.write(f"test_tunable_nl_model_JAX_80_to_100_nonlinear_{boundary_temperature:g}.vtk")
    print("Took", total_solve_seconds, "seconds across", len(TEMPERATURES), "stages")
    print("First-call timings include compilation, preprocessing and blocked solves; "
          "validation, output and final factor cleanup are excluded. "
          "Runs with detailed diagnostics enabled are not benchmark timings.")
