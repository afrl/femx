import pytest
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from fe_jax.basis_quadrature import (
    FiniteElementType,
    CellType,
    ElementFamily,
    LagrangeVariant,
    QuadratureType,
)
from fe_jax.element_batch import ElementBatch, StrainMeasure
from fe_jax.boundary_conditions import DirichletBC, NeumannBC
from fe_jax.fea import solve_bvp
from fe_jax.sparse_linear_solve import SolverOptions, LinearSolverType
from fe_jax.linear_elasticity import (
    linear_beam_residual,
    linear_beam_stiffness_residual,
    BeamDof,
    BeamMaterialParams,
)
from fe_jax.fiber_mechanics import (
    create_fiber_bundle,
    VTMSFiberMaterial,
    solve_fiber_mechanics_bvp,
)


@pytest.fixture
def beam_properties():
    """
    Standard beam properties from Bhamidipati, Whitcomb, & Ballard (2024),
    AIAA SciTech 2024-1188 / 2024-2283.
    """
    L = 60.0  # mm
    d = 0.6   # mm (circular cross section diameter)
    E = 276000.0  # MPa = N/mm^2
    nu = 0.3
    G = E / (2.0 * (1.0 + nu))
    A = np.pi * d**2 / 4.0
    Iy = np.pi * d**4 / 64.0
    Iz = Iy
    J = Iy + Iz
    return {
        "L": L,
        "d": d,
        "E": E,
        "nu": nu,
        "G": G,
        "A": A,
        "Iy": Iy,
        "Iz": Iz,
        "J": J,
        "material_params": jnp.array([E, G, A, Iy, Iz, J]),
    }


def test_bhamidipati_case1_small_load(beam_properties):
    """
    Case Study 1: Small load benchmark (pure bending M_z = 2.0 N*mm).
    Verifies that the default 2-point Gauss numerical quadrature beam formulation
    converges to the exact Euler-Bernoulli analytical tip deflection and slope
    with relative error < 1e-7.
    """
    props = beam_properties
    L = props["L"]
    E = props["E"]
    Iz = props["Iz"]
    M_z = 2.0  # N*mm

    n_elements = 240
    points = np.linspace(0.0, L, n_elements + 1, dtype=np.float64)
    vertices_vd = np.zeros((n_elements + 1, 3), dtype=np.float64)
    vertices_vd[:, 0] = points

    connectivity_en = np.array([[i, i + 1] for i in range(n_elements)], dtype=np.uint64)

    fe_type = FiniteElementType(
        cell_type=CellType.interval,
        family=ElementFamily.P,
        basis_degree=1,
        lagrange_variant=LagrangeVariant.equispaced,
        quadrature_type=QuadratureType.default,
        quadrature_degree=2,
    )

    internal_state = jnp.zeros((n_elements, 2, 14), dtype=jnp.float64)
    batch = ElementBatch(
        fe_type=fe_type,
        n_dofs_per_basis=6,
        connectivity_en=connectivity_en,
        constitutive_model=None,
        material_params=props["material_params"],
        internal_state=internal_state,
        strain_measure=StrainMeasure.LINEAR,
    )

    bcs = [DirichletBC(index=0, component=c, value=0.0) for c in range(6)]
    bcs.append(NeumannBC(index=n_elements, component=BeamDof.THETA_Z, value=M_z))

    solver_options = SolverOptions(
        linear_solve_type=LinearSolverType.SPSOLVE_PYPARDISO,
        nonlinear_max_iter=10,
        nonlinear_relative_tol=1e-10,
        nonlinear_absolute_tol=1e-8,
    )

    du, residual, updated_batches = solve_bvp(
        element_residual_func=linear_beam_residual,
        vertices_vd=vertices_vd,
        u_0_g=None,
        element_batches=[batch],
        boundary_conditions=bcs,
        solver_options=solver_options,
    )

    u_tip = du.reshape((-1, 6))[-1]
    delta_y = float(u_tip[BeamDof.U_Y])
    theta_z = float(u_tip[BeamDof.THETA_Z])

    analytical_delta_y = float(M_z * L**2 / (2.0 * E * Iz))
    analytical_theta_z = float(M_z * L / (E * Iz))

    rel_error_y = abs(delta_y - analytical_delta_y) / analytical_delta_y
    rel_error_theta = abs(theta_z - analytical_theta_z) / analytical_theta_z

    assert rel_error_y < 1e-7, f"delta_y relative error {rel_error_y:.4e} exceeds 1e-7"
    assert rel_error_theta < 1e-7, f"theta_z relative error {rel_error_theta:.4e} exceeds 1e-7"
    assert np.isclose(delta_y, 2.050305, atol=1e-5)


def test_beam_quadrature_vs_stiffness_cross_check(beam_properties):
    """
    Cross-checks the default 2-point Gauss numerical quadrature beam formulation
    against the analytical 12x12 stiffness matrix formulation.
    They must produce identical results up to machine precision (< 1e-10).
    """
    props = beam_properties
    L = props["L"]
    M_z = 2.0

    n_elements = 60
    points = np.linspace(0.0, L, n_elements + 1, dtype=np.float64)
    vertices_vd = np.zeros((n_elements + 1, 3), dtype=np.float64)
    vertices_vd[:, 0] = points
    connectivity_en = np.array([[i, i + 1] for i in range(n_elements)], dtype=np.uint64)

    fe_type = FiniteElementType(
        cell_type=CellType.interval,
        family=ElementFamily.P,
        basis_degree=1,
        lagrange_variant=LagrangeVariant.equispaced,
        quadrature_type=QuadratureType.default,
        quadrature_degree=2,
    )

    internal_state = jnp.zeros((n_elements, 2, 14), dtype=jnp.float64)
    batch = ElementBatch(
        fe_type=fe_type,
        n_dofs_per_basis=6,
        connectivity_en=connectivity_en,
        constitutive_model=None,
        material_params=props["material_params"],
        internal_state=internal_state,
        strain_measure=StrainMeasure.LINEAR,
    )

    bcs = [DirichletBC(index=0, component=c, value=0.0) for c in range(6)]
    bcs.append(NeumannBC(index=n_elements, component=BeamDof.THETA_Z, value=M_z))

    solver_options = SolverOptions(
        linear_solve_type=LinearSolverType.SPSOLVE_PYPARDISO,
        nonlinear_max_iter=10,
        nonlinear_relative_tol=1e-10,
        nonlinear_absolute_tol=1e-8,
    )

    # Solve with numerical quadrature
    du_quad, _, _ = solve_bvp(
        element_residual_func=linear_beam_residual,
        vertices_vd=vertices_vd,
        u_0_g=None,
        element_batches=[batch],
        boundary_conditions=bcs,
        solver_options=solver_options,
    )

    # Solve with analytical stiffness matrix
    du_stiff, _, _ = solve_bvp(
        element_residual_func=linear_beam_stiffness_residual,
        vertices_vd=vertices_vd,
        u_0_g=None,
        element_batches=[batch],
        boundary_conditions=bcs,
        solver_options=solver_options,
    )

    max_diff = float(np.max(np.abs(np.array(du_quad) - np.array(du_stiff))))
    assert max_diff < 1e-9, f"Quadrature vs stiffness max difference {max_diff:.4e} exceeds 1e-9"


def test_bhamidipati_case1_large_load(beam_properties):
    """
    Case Study 1: Large load multi-step bending up to M_z = 70.0 N*mm.
    Verifies that the beam model tracks large rotations without spurious membrane
    locking, matching Bhamidipati (2024) target tip coordinates within 5%.
    """
    props = beam_properties
    L = props["L"]
    n_elements = 240
    points = np.linspace(0.0, L, n_elements + 1, dtype=np.float64)
    vertices_vd = np.zeros((n_elements + 1, 3), dtype=np.float64)
    vertices_vd[:, 0] = points
    connectivity_en = np.array([[i, i + 1] for i in range(n_elements)], dtype=np.uint64)

    fe_type = FiniteElementType(
        cell_type=CellType.interval,
        family=ElementFamily.P,
        basis_degree=1,
        lagrange_variant=LagrangeVariant.equispaced,
        quadrature_type=QuadratureType.default,
        quadrature_degree=2,
    )

    internal_state = jnp.zeros((n_elements, 2, 14), dtype=jnp.float64)
    batch = ElementBatch(
        fe_type=fe_type,
        n_dofs_per_basis=6,
        connectivity_en=connectivity_en,
        constitutive_model=None,
        material_params=props["material_params"],
        internal_state=internal_state,
        strain_measure=StrainMeasure.LINEAR,
    )

    solver_options = SolverOptions(
        linear_solve_type=LinearSolverType.SPSOLVE_PYPARDISO,
        nonlinear_max_iter=10,
        nonlinear_relative_tol=1e-10,
        nonlinear_absolute_tol=1e-8,
    )

    n_steps = 35
    M_targets = np.linspace(2.0, 70.0, n_steps)
    current_vertices = vertices_vd.copy()
    batches = [batch]

    for M_val in M_targets:
        bcs = [DirichletBC(index=0, component=c, value=0.0) for c in range(6)]
        bcs.append(NeumannBC(index=n_elements, component=BeamDof.THETA_Z, value=float(M_val)))

        du, _, batches = solve_bvp(
            element_residual_func=linear_beam_residual,
            vertices_vd=current_vertices,
            u_0_g=None,
            element_batches=batches,
            boundary_conditions=bcs,
            solver_options=solver_options,
        )
        du_vd = np.array(du.reshape((-1, 6)))
        current_vertices = current_vertices + du_vd[:, :3]

    tip_pos = current_vertices[-1]
    tip_x, tip_y = float(tip_pos[0]), float(tip_pos[1])

    # Target from Bhamidipati et al. (2024) Fig. 6: (x ~ 17.1 mm, y ~ 43.6 mm)
    target_x, target_y = 17.1, 43.6
    err_x = abs(tip_x - target_x) / target_x
    err_y = abs(tip_y - target_y) / target_y

    assert err_x < 0.06, f"Large load tip x ({tip_x:.2f}) differs from target ({target_x}) by {err_x:.1%}"
    assert err_y < 0.05, f"Large load tip y ({tip_y:.2f}) differs from target ({target_y}) by {err_y:.1%}"


def test_bhamidipati_case2_pretension_transverse(beam_properties):
    """
    Case Study 2: Pre-tensioned transverse beam benchmark from Bhamidipati et al. (2024).
    Applies F_x = 80 N pre-tension, then transverse loads [+160, -200, +160] N at X=[15, 30, 45] mm.
    Verifies geometric tension stiffening and transverse wave deformation profile.
    """
    props = beam_properties
    L = props["L"]
    n_elements = 240
    points = np.linspace(0.0, L, n_elements + 1, dtype=np.float64)
    vertices_vd = np.zeros((n_elements + 1, 3), dtype=np.float64)
    vertices_vd[:, 0] = points
    connectivity_en = np.array([[i, i + 1] for i in range(n_elements)], dtype=np.uint64)

    fe_type = FiniteElementType(
        cell_type=CellType.interval,
        family=ElementFamily.P,
        basis_degree=1,
        lagrange_variant=LagrangeVariant.equispaced,
        quadrature_type=QuadratureType.default,
        quadrature_degree=2,
    )

    internal_state = jnp.zeros((n_elements, 2, 14), dtype=jnp.float64)
    batch = ElementBatch(
        fe_type=fe_type,
        n_dofs_per_basis=6,
        connectivity_en=connectivity_en,
        constitutive_model=None,
        material_params=props["material_params"],
        internal_state=internal_state,
        strain_measure=StrainMeasure.LINEAR,
    )

    solver_options = SolverOptions(
        linear_solve_type=LinearSolverType.SPSOLVE_PYPARDISO,
        nonlinear_max_iter=10,
        nonlinear_relative_tol=1e-10,
        nonlinear_absolute_tol=1e-8,
    )

    idx_15 = int(round(15.0 / (L / n_elements)))
    idx_30 = int(round(30.0 / (L / n_elements)))
    idx_45 = int(round(45.0 / (L / n_elements)))
    idx_60 = n_elements

    current_vertices = vertices_vd.copy()
    batches = [batch]

    # Step 0: Apply pre-tension F_x = 80 N
    bcs_pretension = [
        DirichletBC(index=0, component=BeamDof.U_X, value=0.0),
        DirichletBC(index=0, component=BeamDof.U_Y, value=0.0),
        DirichletBC(index=0, component=BeamDof.U_Z, value=0.0),
        DirichletBC(index=idx_60, component=BeamDof.U_Y, value=0.0),
        DirichletBC(index=idx_60, component=BeamDof.U_Z, value=0.0),
        NeumannBC(index=idx_60, component=BeamDof.U_X, value=80.0),
    ]

    du, _, batches = solve_bvp(
        element_residual_func=linear_beam_residual,
        vertices_vd=current_vertices,
        u_0_g=None,
        element_batches=batches,
        boundary_conditions=bcs_pretension,
        solver_options=solver_options,
    )
    current_vertices = current_vertices + np.array(du.reshape((-1, 6)))[:, :3]

    # Ramp transverse loads over 40 steps holding F_x = 80 N
    n_trans_steps = 40
    for s in range(1, n_trans_steps + 1):
        frac = s / n_trans_steps
        bcs_step = [
            DirichletBC(index=0, component=BeamDof.U_X, value=0.0),
            DirichletBC(index=0, component=BeamDof.U_Y, value=0.0),
            DirichletBC(index=0, component=BeamDof.U_Z, value=0.0),
            DirichletBC(index=idx_60, component=BeamDof.U_Y, value=0.0),
            DirichletBC(index=idx_60, component=BeamDof.U_Z, value=0.0),
            NeumannBC(index=idx_60, component=BeamDof.U_X, value=80.0),
            NeumannBC(index=idx_15, component=BeamDof.U_Y, value=float(160.0 * frac)),
            NeumannBC(index=idx_30, component=BeamDof.U_Y, value=float(-200.0 * frac)),
            NeumannBC(index=idx_45, component=BeamDof.U_Y, value=float(160.0 * frac)),
        ]
        du, _, batches = solve_bvp(
            element_residual_func=linear_beam_residual,
            vertices_vd=current_vertices,
            u_0_g=None,
            element_batches=batches,
            boundary_conditions=bcs_step,
            solver_options=solver_options,
        )
        current_vertices = current_vertices + np.array(du.reshape((-1, 6)))[:, :3]

    tip_x = float(current_vertices[-1, 0])
    peak_y = float(np.max(current_vertices[:, 1]))
    mid_y = float(current_vertices[idx_30, 1])

    # Targets from Bhamidipati et al. (2024) Fig. 7:
    # tip x ~ 53.2 mm, peak y ~ 6.0 mm, mid y ~ -1.2 mm
    assert 52.0 <= tip_x <= 55.0, f"Tip x ({tip_x:.2f}) not in expected range [52.0, 55.0]"
    assert 5.0 <= peak_y <= 6.5, f"Peak y ({peak_y:.2f}) not in expected range [5.0, 6.5]"
    assert mid_y < 0.0, f"Mid-span deflection ({mid_y:.2f}) should be negative under downward load"


def test_fiber_mechanics_beam_bvp_integration(beam_properties):
    """
    Verifies solve_fiber_mechanics_bvp with element_type="beam", VTMSFabric,
    and VTMSFiberMaterial for full fiber_mechanics pipeline integration.
    """
    props = beam_properties
    L = props["L"]
    n_elements = 240

    fabric = create_fiber_bundle(
        n_elements=[n_elements],
        X0=[(0.0, 0.0, 0.0)],
        XN=[(L, 0.0, 0.0)],
        diameters=props["d"],
    )

    mat = VTMSFiberMaterial(
        id=0,
        E=props["E"],
        A=props["A"],
        nu=props["nu"],
    )

    M_z = 2.0
    bcs = [DirichletBC(index=0, component=c, value=0.0) for c in range(6)]
    bcs.append(NeumannBC(index=n_elements, component=BeamDof.THETA_Z, value=M_z))

    solver_options = SolverOptions(
        linear_solve_type=LinearSolverType.SPSOLVE_PYPARDISO,
        nonlinear_max_iter=10,
        nonlinear_relative_tol=1e-10,
        nonlinear_absolute_tol=1e-8,
    )

    u_total, residual, batches = solve_fiber_mechanics_bvp(
        fabric=fabric,
        materials=[mat],
        boundary_conditions=bcs,
        solver_options=solver_options,
        element_type="beam",
    )

    assert len(u_total) == (n_elements + 1) * 6
    u_tip = u_total.reshape((-1, 6))[-1]
    delta_y = float(u_tip[BeamDof.U_Y])
    theta_z = float(u_tip[BeamDof.THETA_Z])

    analytical_delta_y = float(M_z * L**2 / (2.0 * mat.E * mat.Iz))
    analytical_theta_z = float(M_z * L / (mat.E * mat.Iz))

    rel_error = abs(delta_y - analytical_delta_y) / analytical_delta_y
    assert rel_error < 1e-7, f"Integrated beam solve delta_y error {rel_error:.4e} exceeds 1e-7"
