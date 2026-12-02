"""JetSCI LGMRES/ILU continuation through shared boundary-temperature stages."""
import sys, os
sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

from fe_jax import *

import jax
import jetsci
from jetsci.conversions.vec_func_conversions import assign_petsc_vec_from_jax
import jax.numpy as jnp
import meshio
import time
from multinewton_comparison_settings import (
    COMMON_TOLERANCES, DETAILED_DIAGNOSTICS, TEMPERATURES,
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
        mesh.write("test_tunable_nl_model_JetSCI_multiNewton_nonlinear_.vtk")
    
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

    print("JetSCI LGMRES/ILU settings:", COMMON_TOLERANCES,
          "temperatures:", TEMPERATURES, "diagnostics:", DETAILED_DIAGNOSTICS, flush=True)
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
        print(f"solving nonlinear with JetSci: right boundary = {boundary_temperature}", flush=True)
        u_initial = u
        ebc, maps, constraints, nnz, element_residual, force = preprocess_bvp(
            vertices_vd=points, element_batches=element_batches,
            element_residual_func=heat_conduction_residual, boundary_conditions=bcs,
        )
        residual_fn, jacobian_fn, residual_isv_fn = build_nonlinear_objects(
            element_residual_func=element_residual, ebc=ebc, assembly_map_b=maps,
            jacobian_nnz=nnz, u_0_g=u_initial, constraints=constraints, f_ext=force,
        )
        options = jetsci.SolverOptions(
            nonlinear_solver_type=jetsci.NonlinearSolverType.PETSC_SNES,
            linear_solver_type=jetsci.LinearSolverType.PETSC_LGMRES,
            linear_preconditioner_type=jetsci.PreconditionerType.PETSC_ILU,
            **COMMON_TOLERANCES,
        )
        try:
            phi = ebc.material_params
            solver, options = jetsci.build_solver_with_reuse(
                options,
                jax.tree_util.Partial(residual_fn, phi),
                jax.tree_util.Partial(jacobian_fn, phi),
                u_initial,
            )
            # Match JAX's initial *linear correction*, not the nonlinear field.
            # JAX solves J delta = -R and adds delta; SNES solves J Y = R
            # and subtracts Y. Therefore SNES must start from -delta_guess.
            snes_correction_guess = -constraints.apply_to_solution(jnp.zeros_like(u_initial))
            snes_correction_guess.block_until_ready()

            def initialize_correction(ksp, rhs, correction, guess=snes_correction_guess):
                assign_petsc_vec_from_jax(correction, guess)
                ksp.setInitialGuessNonzero(True)

            solver.snes.getKSP().setInitialGuessNonzero(True)
            solver.snes.getKSP().setPreSolve(initialize_correction)
            u, options = jetsci.differentiable_solve(
                options, residual_fn, jacobian_fn, u_initial, phi,
            )
            residual, internal_states = residual_isv_fn(phi, u)
            element_batches = [
                batch.replace(internal_state=state)
                for batch, state in zip(element_batches, internal_states, strict=True)
            ]
            jax.block_until_ready((u, residual, internal_states))
            jax.effects_barrier()
            stage_seconds = time.perf_counter() - stage_start
            total_solve_seconds += stage_seconds
            solver, _ = jetsci.petsc_snes.solver_lifecycle.get_petsc_solver_objects_from_key(
                options.solver_key
            )
            snes = solver.snes
            ksp = snes.getKSP()
            reason = int(snes.getConvergedReason())
            print("Nonlinear final residual norm:", float(jnp.linalg.norm(residual)), flush=True)
            print("SNES convergence reason:", reason, flush=True)
            print("Newton iterations:", snes.getIterationNumber(), flush=True)
            print("KSP convergence reason:", int(ksp.getConvergedReason()), flush=True)
            print("KSP iterations:", ksp.getIterationNumber(), flush=True)
            print("KSP reported residual:", ksp.getResidualNorm(), flush=True)
            print("KSP tolerances:", ksp.getTolerances(), flush=True)
            print("Nonlinear solution finite:", bool(jnp.isfinite(u).all()), flush=True)
            print("Nonlinear solution range:", float(u.min()), float(u.max()), flush=True)
            initial_norm = float(jnp.linalg.norm(residual_fn(phi, u_initial)))
            final_norm = float(jnp.linalg.norm(residual))
            bound = max(options.nonlinear_absolute_tol,
                        options.nonlinear_relative_tol * initial_norm)
            accepted = bool(jnp.isfinite(u).all()) and np.isfinite(final_norm) and final_norm <= bound
            print("Nonlinear residual bound:", bound, "accepted:", accepted, flush=True)
            print(f"JetSCI LGMRES/ILU stage {boundary_temperature:g}: {stage_seconds:.6f} s", flush=True)
            if not accepted:
                raise RuntimeError("JetSCI stage failed the common residual/finite-solution check; reject runtime comparison.")
            if reason <= 0:
                ksp.view()
                raise RuntimeError(f"Nonlinear JetSci solve failed: SNES reason {reason}. See KSP diagnostics above.")
        finally:
            if options.solver_key is not None:
                jetsci.petsc_snes.solver_lifecycle.destroy_petsc_solver(options.solver_key)

        

        if outputVTU == True:
            # Write output
            mesh.point_data["u"] = np.array(u)
            mesh.write(f"test_tunable_nl_model_JetSCI_multiNewton_nonlinear_{boundary_temperature:g}.vtk")
    print("Took", total_solve_seconds, "seconds across", len(TEMPERATURES), "stages")
    print("First-call timings include compilation, preprocessing and blocked solves; "
          "validation, output and final solver destruction are excluded.")
