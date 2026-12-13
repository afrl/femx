"""Independent end-to-end black-box acceptance & cross-module integration suite.

Verifies all production acceptance criteria from ``ORIGINAL_REQUEST.md`` and ``SPEC.md``:
1. ``jetsci`` solver boundary contract and public subpackage / top-level export integrity.
2. Cross-feature multiphysics / multi-module integration:
   ``HeterogeneousPhysics`` + ``halpin_tsai_orthotropic`` / ``evaluate_spatial_field`` /
   ``simp_penalized_modulus`` + Petrov-Galerkin ``MockLearnedBasis`` solve +
   ``compute_derived`` & VTU round-trip I/O.
3. All 4 wrapped mock ML components verified end-to-end in ``Problem`` solves against
   their exact analytical or standard physics counterparts within tight tolerances,
   including AD sensitivities and Newton iteration reduction.
4. Composite plasticity (``SunChenCompositePlasticity`` fiber-elasticity ``d_eps_p_11 == 0``,
   ``TsaiWuPlasticity`` tension-compression asymmetry & non-associative GMRES) and
   continuum damage (``ChennieMatrixDamage`` event-resolved AD vs central FD across
   threshold crossings + ``RegionPhysics`` BVP, ``CompositeContinuumDamage``,
   ``IsotropicContinuumDamage``) AD/tangent consistency vs central finite differences.
5. Cohesive zone interface patch & progressive delamination across ``BilinearCohesiveLaw``,
   ``ExponentialCohesiveLaw``, ``TrapezoidalCohesiveLaw``, and
   ``MockMLTractionSeparationLaw`` (``insert_cohesive_interface`` + ``CohesiveInterface``
   loading, fracture energy, softening, irreversible secant unloading, compression penalty,
   and AD sensitivities).
6. Fiber mechanics end-to-end (``Beam3DPhysics`` Euler-Bernoulli, Timoshenko, Bhamidipati,
   and finite-rotation corotational elastica; ``TrussPhysics`` across strain measures and
   pre-strain; ``jax_hash_contact_batch`` vs exact brute-force pairs + ``ContactCapacityError``
   + ``solve_fiber_contact_bvp`` beam & truss contact).
"""

from __future__ import annotations

import importlib
import math
from pathlib import Path
import sys
from typing import Any

import jax
import jax.numpy as jnp
import jetsci.jax_linear as jl
import jetsci.jax_newton_raph as jnr
import numpy as np
import pytest

import femx as fx
from femx.cohesive import (
    BilinearCohesiveLaw,
    CohesiveInterface,
    ExponentialCohesiveLaw,
    MLTractionSeparationLaw,
    MockMLTractionSeparationLaw,
    TrapezoidalCohesiveLaw,
    insert_cohesive_interface,
)
from femx.fem.assembly import assemble_element_stiffness, assemble_internal_residual
from femx.fiber import (
    Beam3DPhysics,
    BeamDof,
    BeamSection,
    ContactCapacityError,
    TrussPhysics,
    create_crossed_fibers,
    create_fiber_bundle,
    create_straight_fiber,
    hex_pack,
    jax_hash_contact_batch,
    raise_if_jax_hash_contact_capacity_exhausted,
    solve_fiber_contact_bvp,
)
from femx.ml import (
    MLConstitutiveModel,
    MLSolverInitializer,
    MockMLConstitutiveModel,
    MockMLSolverInitializer,
)
from femx.physics.composite_plasticity import SunChenCompositePlasticity, TsaiWuPlasticity
from femx.physics.damage import (
    ChennieMatrixDamage,
    CompositeContinuumDamage,
    IsotropicContinuumDamage,
)
from femx.physics.heterogeneous import (
    HeterogeneousPhysics,
    evaluate_spatial_field,
    halpin_tsai_orthotropic,
    simp_penalized_modulus,
)


# ---------------------------------------------------------------------------
# Shared finite-difference helpers
# ---------------------------------------------------------------------------


def _rel_err(a: np.ndarray | jax.Array | float, b: np.ndarray | jax.Array | float) -> float:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    denom = max(float(np.linalg.norm(bb)), 1.0e-12)
    return float(np.linalg.norm(aa - bb)) / denom


def _check_constitutive_tangent_vs_fd(
    physics: fx.PhysicsModel,
    grad_u_q: jax.Array,
    state_old: Any = None,
    eps: float = 1.0e-6,
) -> float:
    """Compare constitutive_update algorithmic tangent (jacfwd) against central FD at (1, 1, D, D)."""
    dim = physics.dim
    u_z = jnp.zeros((1, 1, dim), dtype=jnp.float64)
    x_z = jnp.zeros((1, 1, dim), dtype=jnp.float64)
    p = physics.default_params()

    @jax.jit
    def _sig_fn(g_flat: jax.Array) -> jax.Array:
        g_4d = g_flat.reshape(1, 1, dim, dim)
        if physics.is_stateful:
            _, sig, _ = physics.constitutive_update(u_z, g_4d, x_z, state_old, p)
        else:
            _, sig = physics.residual_integrand(u_z, g_4d, x_z, p)
        return sig.reshape(dim * dim)

    g0 = grad_u_q.reshape(dim * dim)
    J_ad = np.asarray(jax.jit(jax.jacfwd(_sig_fn))(g0), dtype=np.float64)
    n_c = dim * dim
    J_fd = np.zeros((n_c, n_c), dtype=np.float64)
    for j in range(n_c):
        dg = jnp.zeros_like(g0).at[j].set(eps)
        J_fd[:, j] = np.asarray(_sig_fn(g0 + dg) - _sig_fn(g0 - dg)) / (2.0 * eps)
    return _rel_err(J_ad, J_fd)


def _fd_element_stiffness(
    space: fx.FunctionSpace,
    physics: fx.PhysicsModel,
    u_flat: jax.Array,
    params: Any = None,
    state: Any = None,
    eps: float = 1.0e-6,
) -> np.ndarray:
    """Compute vectorized central finite-difference element tangent on a single-element patch."""
    assert space.n_elements == 1, "_fd_element_stiffness expects a single-element patch (E == 1)."
    edofs = jnp.asarray(space.dof_index(space.mesh.cells[0]), dtype=jnp.int32).ravel()
    eye = jnp.eye(u_flat.shape[0], dtype=jnp.float64)[edofs] * eps

    @jax.jit
    def _eval_fd(u0: jax.Array) -> jax.Array:
        rp = jax.vmap(
            lambda du: assemble_internal_residual(space, physics, u0 + du, params, state=state)[edofs]
        )(eye)
        rm = jax.vmap(
            lambda du: assemble_internal_residual(space, physics, u0 - du, params, state=state)[edofs]
        )(eye)
        return jnp.swapaxes(rp - rm, 0, 1) / (2.0 * eps)

    return np.asarray(_eval_fd(u_flat), dtype=np.float64)


# ===========================================================================
# 0. Solver Boundary Contract & Public Subpackage Integrity
# ===========================================================================


def test_jetsci_solver_boundary_and_subpackages_importable() -> None:
    """Confirm jetsci exports all required solver primitives and all femx subpackages/exports align."""
    for lin_sym in (
        "CSRMatrix",
        "solve_cg",
        "solve_gmres",
        "solve_direct",
        "solve_batched_direct",
        "solve_linear",
    ):
        assert getattr(jl, lin_sym, None) is not None, f"jetsci.jax_linear.{lin_sym} missing"

    for nl_sym in (
        "newton_solve",
        "picard_solve",
        "NonlinearSolverConfig",
        "PicardSolverConfig",
    ):
        assert getattr(jnr, nl_sym, None) is not None, f"jetsci.jax_newton_raph.{nl_sym} missing"

    subpackages = (
        "femx",
        "femx.reference",
        "femx.mesh",
        "femx.fem",
        "femx.physics",
        "femx.physics.heterogeneous",
        "femx.physics.composite_plasticity",
        "femx.physics.damage",
        "femx.ml",
        "femx.cohesive",
        "femx.fiber",
        "femx.problem",
    )
    for mod_name in subpackages:
        mod = importlib.import_module(mod_name)
        exported = getattr(mod, "__all__", ())
        for sym in exported:
            obj = getattr(mod, sym, None)
            assert obj is not None, f"{mod_name}.__all__ symbol {sym!r} is missing or None"
            if mod_name != "femx" and hasattr(fx, sym):
                assert getattr(fx, sym) is obj, f"Top-level femx.{sym} diverges from {mod_name}.{sym}"

    required_top_level = (
        "TrialBasis",
        "LagrangeBasis",
        "HierarchicalTestBasis",
        "BubbleMLPBasis",
        "PartitionOfUnityMLPBasis",
        "CustomTrialBasis",
        "MockLearnedBasis",
        "BasisValidationReport",
        "validate_learned_basis",
        "ElementContribution",
        "evaluate_spatial_field",
        "simp_penalized_modulus",
        "halpin_tsai_orthotropic",
        "HeterogeneousPhysics",
        "MLConstitutiveModel",
        "MockMLConstitutiveModel",
        "SolverInitializer",
        "MLSolverInitializer",
        "MockMLSolverInitializer",
        "SunChenCompositePlasticity",
        "TsaiWuPlasticity",
        "ChennieMatrixDamage",
        "CompositeContinuumDamage",
        "IsotropicContinuumDamage",
        "TractionSeparationLaw",
        "BilinearCohesiveLaw",
        "ExponentialCohesiveLaw",
        "TrapezoidalCohesiveLaw",
        "MLTractionSeparationLaw",
        "MockMLTractionSeparationLaw",
        "CohesiveInterface",
        "insert_cohesive_interface",
        "TrussPhysics",
        "BeamDof",
        "BeamSection",
        "Beam3DPhysics",
        "ContactCapacityError",
        "jax_hash_contact_batch",
        "jax_hash_search",
        "JaxHashContactContribution",
        "solve_fiber_contact_bvp",
        "FiberBundleMesh",
        "create_straight_fiber",
        "create_fiber_bundle",
        "create_crossed_fibers",
        "hex_pack",
    )
    for sym in required_top_level:
        assert sym in fx.__all__, f"Required symbol {sym!r} missing from femx.__all__"
        assert getattr(fx, sym, None) is not None, f"femx.{sym} is missing or None"


# ===========================================================================
# 1. Cross-Feature Multiphysics / Multi-Module Integration
# ===========================================================================


def test_heterogeneous_halpin_tsai_petrov_galerkin_mock_basis_and_vtu(tmp_path: Path) -> None:
    """End-to-end solve combining HeterogeneousPhysics, Halpin-Tsai grading, Petrov-Galerkin MockLearnedBasis, and VTU."""
    mesh = fx.unit_square_quad(2, 1)

    # Verify evaluate_spatial_field across scalar, cell, quad, nodal (with AD), and callable forms
    std_space = fx.FunctionSpace(mesh, n_components=2)
    e_cnt, q_cnt, _ = std_space.geometry.x_q.shape
    v_cnt = mesh.n_vertices

    f_scalar = evaluate_spatial_field(std_space, 2.5)
    f_cell = evaluate_spatial_field(std_space, np.linspace(1.0, 2.0, e_cnt))
    f_quad = evaluate_spatial_field(std_space, np.ones((e_cnt, q_cnt)) * 3.0)
    nodal_rho = jnp.asarray(0.2 + 0.7 * mesh.vertices[:, 0], dtype=jnp.float64)
    f_nodal = evaluate_spatial_field(std_space, nodal_rho)
    f_call = evaluate_spatial_field(std_space, lambda xq, p: p["c0"] + p["c1"] * xq[..., 0], {"c0": 0.2, "c1": 0.7})
    assert f_scalar.shape == (e_cnt, q_cnt)
    assert f_cell.shape == (e_cnt, q_cnt)
    assert f_quad.shape == (e_cnt, q_cnt)
    np.testing.assert_allclose(np.asarray(f_nodal), np.asarray(f_call), rtol=1e-12, atol=1e-12)

    # Verify SIMP penalization & AD through nodal Lagrange spatial interpolation
    grad_rho = jax.grad(lambda r: jnp.sum(simp_penalized_modulus(evaluate_spatial_field(std_space, r), 100.0) * std_space.geometry.JxW))(nodal_rho)
    assert grad_rho.shape == (v_cnt,) and bool(jnp.all(grad_rho > 0.0))

    # Verify Halpin-Tsai micromechanics exact endpoints & physical ordering
    ht_0 = halpin_tsai_orthotropic(0.0, E_f=230e3, nu_f=0.20, E_m=3.5e3, nu_m=0.35, dim=2)
    ht_1 = halpin_tsai_orthotropic(1.0, E_f=230e3, nu_f=0.20, E_m=3.5e3, nu_m=0.35, dim=2)
    ht_mid = halpin_tsai_orthotropic(0.55, E_f=230e3, nu_f=0.20, E_m=3.5e3, nu_m=0.35, dim=3)
    np.testing.assert_allclose(float(ht_0["E_x"]), 3.5e3, rtol=1e-12)
    np.testing.assert_allclose(float(ht_0["E_y"]), 3.5e3, rtol=1e-12)
    np.testing.assert_allclose(float(ht_1["E_x"]), 230e3, rtol=1e-12)
    np.testing.assert_allclose(float(ht_mid["E_x"]), 0.55 * 230e3 + 0.45 * 3.5e3, rtol=1e-12)
    assert 3.5e3 < float(ht_mid["E_y"]) < float(ht_mid["E_x"]) < 230e3

    # Coupled Petrov-Galerkin enriched space + HeterogeneousPhysics (vectorized Halpin-Tsai modulus grading)
    trial_basis = fx.MockLearnedBasis.quadratic_bubble(fx.CellType.QUAD, scale=0.75)
    report = fx.validate_learned_basis(trial_basis)
    assert report.passed

    test_basis = fx.HierarchicalTestBasis.matching(trial_basis)
    pg_space = fx.FunctionSpace(
        mesh,
        n_components=2,
        quadrature_degree=2,
        trial_basis=trial_basis,
        test_basis=test_basis,
        condense_interior=True,
    )
    assert pg_space.is_petrov_galerkin and pg_space.has_condensed_interior

    def graded_elastic_props(x_q: jax.Array, p: dict[str, jax.Array]) -> dict[str, jax.Array]:
        vf = p["vf_min"] + (p["vf_max"] - p["vf_min"]) * x_q[..., 0]
        ht = halpin_tsai_orthotropic(
            vf, E_f=220e3, nu_f=0.22, E_m=3.8e3, nu_m=0.36, dim=2, angle_deg=30.0 * x_q[..., 1]
        )
        return {"E": ht["E_x"], "nu": ht["nu_xy"]}

    het_pg_phys = HeterogeneousPhysics(
        fx.LinearElasticity(E=1.0, nu=0.3, dim=2, formulation="plane_stress"),
        graded_elastic_props,
        space=pg_space,
        default_params={"vf_min": jnp.asarray(0.25), "vf_max": jnp.asarray(0.65)},
    )
    bcs = [
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.0),
        fx.DirichletBC.from_predicate(
            mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=0.012, component=0
        ),
        fx.DirichletBC.from_predicate(
            mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=0.008, component=1
        ),
    ]
    sol = fx.Problem(pg_space, het_pg_phys, dirichlet_bcs=bcs).solve(fx.SolverConfig(method="direct"))
    assert sol.u_interior is not None
    assert sol.u_interior.shape == (mesh.n_cells, 1, 2)

    ex_fo = sol.compute_derived("material_E")
    assert float(jnp.max(ex_fo.quadrature_values)) > float(jnp.min(ex_fo.quadrature_values)) + 50e3

    # Also verify HeterogeneousPhysics point-wise vmap dispatch wrapping 0D-leaf SunChenCompositePlasticity
    base_sc = SunChenCompositePlasticity(
        E_x=130e3, E_y=9e3, nu_xy=0.30, G_xy=4.5e3, sigma_y0=55.0, H_iso=2.5e3, a_66=1.8, dim=2
    )
    het_sc = HeterogeneousPhysics(
        base_sc,
        lambda x_q: {
            **halpin_tsai_orthotropic(
                0.25 + 0.40 * x_q[..., 0],
                E_f=220e3,
                nu_f=0.22,
                E_m=3.8e3,
                nu_m=0.36,
                dim=2,
                angle_deg=30.0 * x_q[..., 1],
            ),
            "sigma_y0": 45.0 + 20.0 * x_q[..., 0],
        },
        space=std_space,
    )
    assert het_sc.is_stateful
    xq_s = std_space.geometry.x_q
    gu_s = jnp.broadcast_to(jnp.array([[0.012, 0.008], [0.008, -0.005]], dtype=jnp.float64), (*xq_s.shape[:2], 2, 2))
    _, sig_s, st_s = het_sc.constitutive_update(jnp.zeros_like(xq_s), gu_s, xq_s, None, None)
    assert sig_s.shape == (*xq_s.shape[:2], 2, 2) and float(jnp.max(st_s["epbar"])) > 1e-4

    vtu_path = tmp_path / "graded_pg_composite.vtu"
    pre_meshio = {k for k in sys.modules if k == "meshio" or k.startswith("meshio.")}
    try:
        sol.export_vtu(vtu_path, derived=("von_mises", "material_E"))
        assert vtu_path.exists()
        m_round = fx.read_mesh(vtu_path)
        assert m_round.n_vertices == mesh.n_vertices and m_round.n_cells == mesh.n_cells
    finally:
        if not pre_meshio:
            for mod_key in [k for k in sys.modules if k == "meshio" or k.startswith("meshio.")]:
                sys.modules.pop(mod_key, None)


# ===========================================================================
# 2. All 4 Wrapped Mock ML Components Verified Against Analytical / Standard
# ===========================================================================


def test_mock_learned_basis_matches_exact_p2_and_analytical_pde() -> None:
    """Verify MockLearnedBasis reproduces exact P2 / analytical PDE solutions to <= 1e-11 and AD wrt basis_params."""
    mesh_p1 = fx.unit_interval(5)
    mesh_p2 = mesh_p1.to_quadratic()

    phys_1d = fx.HeatDiffusion(conductivity=1.7, dim=1)
    # 1) Exact quadratic solution u(x) = x*(1 - x), -k u'' = 2*k
    u_quad_ex = lambda x: x[:, 0] * (1.0 - x[:, 0])
    du_quad_ex = lambda x: (1.0 - 2.0 * x[:, 0])[:, None]
    f_quad = lambda x: jnp.full((x.shape[0],), 2.0 * 1.7, dtype=jnp.float64)

    mock_b = fx.MockLearnedBasis.quadratic_bubble(fx.CellType.INTERVAL, scale=1.4)
    assert fx.validate_learned_basis(mock_b).passed

    # Reference standard P2 solve
    sp_p2 = fx.FunctionSpace(mesh_p2, n_components=1, quadrature_degree=4)
    sol_p2_quad = fx.Problem(
        sp_p2,
        phys_1d,
        dirichlet_bcs=[fx.DirichletBC.on_boundary(mesh_p2, 0.0)],
        body_force=f_quad,
    ).solve(fx.SolverConfig(method="direct"))

    for condense, use_pg_test in ((False, False), (True, True)):
        tb = fx.HierarchicalTestBasis.matching(mock_b) if use_pg_test else None
        sp_m = fx.FunctionSpace(
            mesh_p1,
            n_components=1,
            quadrature_degree=4,
            trial_basis=mock_b,
            test_basis=tb,
            condense_interior=condense,
        )
        sol_m = fx.Problem(
            sp_m,
            phys_1d,
            dirichlet_bcs=[fx.DirichletBC.on_boundary(mesh_p1, 0.0)],
            body_force=f_quad,
        ).solve(fx.SolverConfig(method="direct"))
        assert sol_m.l2_error(u_quad_ex) <= 1e-11
        assert sol_m.h1_seminorm_error(du_quad_ex) <= 1e-11
        assert abs(sol_m.l2_error(u_quad_ex) - sol_p2_quad.l2_error(u_quad_ex)) <= 1e-11

    # 2) General oscillatory forcing: coarse P1 + MockLearnedBasis spans identical space to P2
    f_osc = lambda x: jnp.sin(math.pi * x[:, 0]) + 0.5 * jnp.sin(2.0 * math.pi * x[:, 0])
    sol_p2_osc = fx.Problem(
        sp_p2,
        phys_1d,
        dirichlet_bcs=[fx.DirichletBC.on_boundary(mesh_p2, 0.0)],
        body_force=f_osc,
    ).solve(fx.SolverConfig(method="direct"))

    sp_mock = sp_m
    prob_mock = fx.Problem(
        sp_mock,
        phys_1d,
        dirichlet_bcs=[fx.DirichletBC.on_boundary(mesh_p1, 0.0)],
        body_force=f_osc,
    )
    sol_mock_osc = prob_mock.solve(fx.SolverConfig(method="direct"))
    # Compare quadrature-point solution fields (identical quadrature grid on mesh_p1 & mesh_p2)
    uq_p2, guq_p2 = sol_p2_osc._quadrature_primary_fields()
    uq_mk, guq_mk = sol_mock_osc._quadrature_primary_fields()
    np.testing.assert_allclose(np.asarray(uq_mk), np.asarray(uq_p2), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(np.asarray(guq_mk), np.asarray(guq_p2), rtol=1e-11, atol=1e-11)

    # 3) Differentiable solve wrt basis_params on nodal-PU MockLearnedBasis matches central FD
    pu_basis = fx.MockLearnedBasis(
        fx.CellType.INTERVAL,
        degree=1,
        n_nodal_enrichments=1,
        n_interior_bubbles=0,
        scale=0.6,
    )
    sp_pu = fx.FunctionSpace(
        mesh_p1, n_components=1, quadrature_degree=3, trial_basis=pu_basis
    )
    prob_pu = fx.Problem(
        sp_pu,
        phys_1d,
        dirichlet_bcs=[fx.DirichletBC.on_boundary(mesh_p1, 0.0)],
        body_force=f_osc,
    )
    solve_b = prob_pu.differentiable_solve(fx.SolverConfig(method="direct"), wrt="basis")
    theta0 = jnp.array([0.6], dtype=jnp.float64)
    loss_fn = jax.jit(lambda th: jnp.sum(solve_b({"theta": th}) ** 2))
    g_ad = float(jax.grad(loss_fn)(theta0)[0])
    h = 1e-6
    g_fd = float((loss_fn(theta0 + h) - loss_fn(theta0 - h)) / (2.0 * h))
    assert abs(g_ad - g_fd) / max(abs(g_fd), 1e-12) < 1e-6


def test_mock_ml_constitutive_matches_linear_hyperelastic_and_stateful_plasticity() -> None:
    """Verify MockMLConstitutiveModel reproduces LinearElasticity, Hyperelasticity (+ AD), and OrthotropicPlasticity to <= 1e-10."""
    mesh = fx.unit_square_quad(1, 1)
    space = fx.FunctionSpace(mesh, n_components=2)

    bcs_lin = [
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.0),
        fx.DirichletBC.from_predicate(
            mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=0.02, component=0
        ),
        fx.DirichletBC.from_predicate(
            mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=-0.01, component=1
        ),
    ]

    # 1) LinearElasticity vs MockMLConstitutiveModel.from_linear_elastic
    E0, nu0 = 125.0, 0.28
    phys_le = fx.LinearElasticity(E=E0, nu=nu0, dim=2, formulation="plane_strain")
    mock_le = MockMLConstitutiveModel.from_linear_elastic(
        E=E0, nu=nu0, dim=2, formulation="plane_strain"
    )
    sol_le = fx.Problem(space, phys_le, dirichlet_bcs=bcs_lin).solve(
        fx.SolverConfig(method="direct")
    )
    sol_mle = fx.Problem(
        space, mock_le, dirichlet_bcs=bcs_lin
    ).solve(fx.SolverConfig(method="direct", nonlinear_rtol=1e-12, nonlinear_atol=1e-13))
    np.testing.assert_allclose(
        np.asarray(sol_mle.u_flat), np.asarray(sol_le.u_flat), rtol=1e-10, atol=1e-11
    )
    np.testing.assert_allclose(
        np.asarray(sol_mle.compute_derived("stress").quadrature_values),
        np.asarray(sol_le.compute_derived("stress").quadrature_values),
        rtol=1e-10,
        atol=1e-10,
    )

    # 2) Hyperelasticity vs MockMLConstitutiveModel.from_hyperelastic + differentiable_solve sensitivity
    bcs_nh = [
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.0),
        fx.DirichletBC.from_predicate(
            mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=0.16, component=0
        ),
        fx.DirichletBC.from_predicate(
            mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=0.10, component=1
        ),
    ]
    phys_nh = fx.Hyperelasticity(E=90.0, nu=0.31, dim=2, model="neo_hookean")
    mock_nh = MockMLConstitutiveModel.from_hyperelastic(
        E=90.0, nu=0.31, dim=2, model="neo_hookean"
    )
    cfg_nl = fx.SolverConfig(method="direct", nonlinear_rtol=1e-11, nonlinear_atol=1e-12)
    prob_nh = fx.Problem(space, phys_nh, dirichlet_bcs=bcs_nh)
    prob_mnh = fx.Problem(space, mock_nh, dirichlet_bcs=bcs_nh)
    sol_nh = prob_nh.solve(cfg_nl)
    sol_mnh = prob_mnh.solve(cfg_nl)
    np.testing.assert_allclose(
        np.asarray(sol_mnh.u_flat), np.asarray(sol_nh.u_flat), rtol=1e-10, atol=1e-11
    )
    np.testing.assert_allclose(
        np.asarray(sol_mnh.compute_derived("cauchy_stress").quadrature_values),
        np.asarray(sol_nh.compute_derived("cauchy_stress").quadrature_values),
        rtol=1e-10,
        atol=1e-10,
    )

    # Compare IFT parameter sensitivities d(||u||^2)/d(E, nu) between Hyperelasticity and MockMLConstitutiveModel
    dsolve_nh = prob_nh.differentiable_solve(cfg_nl)
    dsolve_mnh = prob_mnh.differentiable_solve(cfg_nl)

    def _theta_from_enu(enu: jax.Array) -> dict[str, jax.Array]:
        e_v, nu_v = enu[0], enu[1]
        mu_v = e_v / (2.0 * (1.0 + nu_v))
        lam_v = e_v * nu_v / ((1.0 + nu_v) * (1.0 - 2.0 * nu_v))
        return {"log_mu": jnp.log(mu_v), "log_lam": jnp.log(lam_v)}

    enu0 = jnp.array([90.0, 0.31], dtype=jnp.float64)
    g_std = jax.grad(lambda z: jnp.sum(dsolve_nh({"E": z[0], "nu": z[1]}) ** 2))(enu0)
    g_mck = jax.grad(lambda z: jnp.sum(dsolve_mnh(_theta_from_enu(z)) ** 2))(enu0)
    np.testing.assert_allclose(np.asarray(g_mck), np.asarray(g_std), rtol=1e-7, atol=1e-9)

    # Also verify pure-JAX ICNN strain_energy_mlp satisfies exact zero energy & zero stress at F = I
    mlp_nh = MLConstitutiveModel.strain_energy_mlp(
        dim=2, hidden_dims=(16, 16), finite_strain=True, seed=3
    )
    zero_grad = jnp.zeros((1, 1, 2, 2), dtype=jnp.float64)
    zero_x = jnp.zeros((1, 1, 2), dtype=jnp.float64)
    _, P_zero = mlp_nh.residual_integrand(jnp.zeros((1, 1, 2)), zero_grad, zero_x, None)
    w_zero = mlp_nh.derived_quantities()["strain_energy_density"].evaluate(
        jnp.zeros((1, 1, 2)), zero_grad, zero_x, mlp_nh.default_params()
    )
    assert float(jnp.max(jnp.abs(P_zero))) <= 1e-14
    assert float(jnp.max(jnp.abs(w_zero))) <= 1e-14

    # 3) Stateful OrthotropicPlasticity vs MockMLConstitutiveModel.from_physics_model across multi-step loading
    ortho = fx.OrthotropicPlasticity(
        E_x=120e3,
        E_y=10e3,
        E_z=10e3,
        nu_xy=0.28,
        nu_yz=0.35,
        nu_xz=0.28,
        G_xy=5e3,
        G_yz=3.7e3,
        G_xz=5e3,
        sigma_y0=40.0,
        H_iso=2e3,
        angle_deg=25.0,
        dim=2,
    )
    mock_ortho = MockMLConstitutiveModel.from_physics_model(ortho)
    sols_o = fx.Problem(space, ortho, dirichlet_bcs=bcs_lin).solve_load_steps([0.5, 1.0], cfg_nl)
    sols_mo = fx.Problem(space, mock_ortho, dirichlet_bcs=bcs_lin).solve_load_steps(
        [0.5, 1.0], cfg_nl
    )
    assert float(jnp.max(sols_o[-1].compute_derived("equivalent_plastic_strain").quadrature_values)) > 1e-4
    np.testing.assert_allclose(
        np.asarray(sols_mo[-1].u_flat), np.asarray(sols_o[-1].u_flat), rtol=1e-10, atol=1e-11
    )
    np.testing.assert_allclose(
        np.asarray(sols_mo[-1].compute_derived("stress").quadrature_values),
        np.asarray(sols_o[-1].compute_derived("stress").quadrature_values),
        rtol=1e-10,
        atol=1e-10,
    )


def test_mock_ml_solver_initializer_surrogate_and_analytical_speedup() -> None:
    """Verify MockMLSolverInitializer matches surrogate/analytical predictors (<= 1e-10), matches nonlinear equilibrium (<= 1e-9), and cuts Newton iterations."""
    mesh = fx.rectangle_quad(4, 1, bounds=((0.0, 2.5), (0.0, 1.0)))
    space = fx.FunctionSpace(mesh, n_components=2)

    E_val, nu_val = 100.0, 0.30
    phys_nl = fx.Hyperelasticity(E=E_val, nu=nu_val, dim=2, model="neo_hookean")
    phys_lin = fx.LinearElasticity(
        E=E_val, nu=nu_val, dim=2, formulation="plane_strain"
    )

    bcs = [fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.0)]
    right_nodes = mesh.locate_vertices(lambda x: x[:, 0] >= 2.5 - 1e-12)
    tip_load = [
        fx.NeumannBC.nodal(nodes=right_nodes, value=-0.55 / len(right_nodes), component=1)
    ]

    cfg = fx.SolverConfig(method="direct", nonlinear_rtol=1e-10, nonlinear_atol=1e-11, nonlinear_max_iter=30)
    prob_zero = fx.Problem(space, phys_nl, dirichlet_bcs=bcs, neumann_bcs=tip_load)

    init_surr = MockMLSolverInitializer.from_linear_surrogate(
        phys_lin, solver=fx.SolverConfig(method="direct")
    )
    prob_init = fx.Problem(
        space, phys_nl, dirichlet_bcs=bcs, neumann_bcs=tip_load, initializer=init_surr
    )

    # 1) Verify predict_u0 reproduces standalone linear-elastic surrogate solve to <= 1e-10
    sol_lin_ref = fx.Problem(
        space, phys_lin, dirichlet_bcs=bcs, neumann_bcs=tip_load
    ).solve(fx.SolverConfig(method="direct"))
    u0_surr = init_surr.predict_u0(prob_init)
    np.testing.assert_allclose(
        np.asarray(u0_surr), np.asarray(sol_lin_ref.u_flat), rtol=1e-11, atol=1e-12
    )

    # 2) Verify analytical initializer reproduces exact analytical predictor + BC projection to <= 1e-10
    analytic_fn = lambda x, s, w: jnp.stack(
        [w["a"] * s * (x[:, 0] ** 2), -w["b"] * s * (x[:, 0] ** 2)], axis=-1
    )
    init_ana = MockMLSolverInitializer.from_analytical(
        analytic_fn, default_init_params={"a": jnp.asarray(0.01), "b": jnp.asarray(0.05)}
    )
    u0_ana = init_ana.predict_u0(prob_zero, load_scale=0.8)
    raw_expected = analytic_fn(
        jnp.asarray(mesh.vertices), 0.8, {"a": 0.01, "b": 0.05}
    ).ravel()
    proj_expected = jnp.where(
        prob_zero.compiled_dirichlet.constrained_mask,
        prob_zero.compiled_dirichlet.full_values,
        raw_expected,
    )
    np.testing.assert_allclose(
        np.asarray(u0_ana), np.asarray(proj_expected), rtol=1e-12, atol=1e-12
    )

    # 3) Solve nonlinear BVP: identical equilibrium (<= 1e-9) in strictly fewer Newton iterations
    sol_zero = prob_zero.solve(cfg)
    sol_warm = prob_init.solve(cfg)
    np.testing.assert_allclose(
        np.asarray(sol_warm.u_flat), np.asarray(sol_zero.u_flat), rtol=1e-9, atol=1e-10
    )
    assert sol_warm.solver_info.iterations < sol_zero.solver_info.iterations

    # 4) Verify MLSolverInitializer.mlp train_step decreases residual loss & matches central FD gradient
    mlp_init = MLSolverInitializer.mlp(space, hidden_dims=(12, 12), seed=7)
    w0 = mlp_init.default_params()
    w1, loss0, grads = mlp_init.train_step(
        w0, prob_zero, lr=1e-3, objective="residual", return_grads=True
    )
    loss1 = mlp_init.compute_loss(w1, prob_zero, objective="residual")
    assert float(loss1) < float(loss0)

    # Check scalar directional derivative of compute_loss wrt output bias against central FD
    b_idx = 0
    eps = 1e-6

    def _loss_with_b0(delta: float) -> float:
        w_p = {
            **w0,
            "b_out": w0["b_out"].at[b_idx].add(delta),
        }
        return float(mlp_init.compute_loss(w_p, prob_zero, objective="residual"))

    fd_b0 = (_loss_with_b0(eps) - _loss_with_b0(-eps)) / (2.0 * eps)
    ad_b0 = float(grads["b_out"][b_idx])
    assert abs(ad_b0 - fd_b0) / max(abs(fd_b0), 1e-12) < 1e-5


def test_mock_ml_traction_separation_law_matches_exponential_and_bilinear() -> None:
    """Verify MockMLTractionSeparationLaw matches Exponential & Bilinear TSLs (<= 1e-10) and end-to-end cohesive solves (<= 1e-9)."""
    # 1) Direct constitutive traction & tangent verification (<= 1e-10)
    exp_std = ExponentialCohesiveLaw(
        sigma_c=28.0, delta_c=0.008, beta=0.85, dim=2, irreversible=False
    )
    exp_mck = MockMLTractionSeparationLaw.from_exponential(
        sigma_c=28.0, delta_c=0.008, beta=0.85, dim=2, irreversible=False
    )
    deltas = jnp.array(
        [
            [[0.0, 0.0], [0.003, 0.002], [0.012, -0.005], [-0.002, 0.004]],
        ],
        dtype=jnp.float64,
    )
    t_std, _ = exp_std.evaluate(deltas)
    t_mck, _ = exp_mck.evaluate(deltas)
    K_std = exp_std.tangent(deltas)
    K_mck = exp_mck.tangent(deltas)
    np.testing.assert_allclose(np.asarray(t_mck), np.asarray(t_std), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(np.asarray(K_mck), np.asarray(K_std), rtol=1e-10, atol=1e-10)

    bil_std = BilinearCohesiveLaw(
        K_n=8.0e4, K_t=6.0e4, sigma_max=25.0, tau_max=35.0, G_Ic=0.25, G_IIc=0.60, dim=2
    )
    bil_mck = MockMLTractionSeparationLaw.from_law(bil_std)
    st_s = bil_std.init_state(1, 2)
    st_m = bil_mck.init_state(1, 2)
    for step_d in (
        jnp.array([[[0.0002, 0.0001], [0.0010, 0.0008]]], dtype=jnp.float64),
        jnp.array([[[0.0040, 0.0020], [0.0005, 0.0004]]], dtype=jnp.float64),
        jnp.array([[[-0.0003, 0.0015], [0.0050, 0.0025]]], dtype=jnp.float64),
    ):
        ts, st_s = bil_std.evaluate(step_d, st_s)
        tm, st_m = bil_mck.evaluate(step_d, st_m)
        Ks = bil_std.tangent(step_d, st_s)
        Km = bil_mck.tangent(step_d, st_m)
        np.testing.assert_allclose(np.asarray(tm), np.asarray(ts), rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(np.asarray(Km), np.asarray(Ks), rtol=1e-11, atol=1e-11)

    # 2) End-to-end cohesive interface DCB solve comparison (<= 1e-9 across loading, softening, unloading)
    base = fx.unit_square_quad(1, 2)
    tagged = base.with_regions(
        {"bot": [0], "top": [1]}
    )
    split_mesh, icells = insert_cohesive_interface(tagged, "bot", "top")
    sp = fx.FunctionSpace(split_mesh, n_components=2)
    bulk = fx.LinearElasticity(E=5.0e4, nu=0.25, dim=2, formulation="plane_strain")

    bcs = [fx.DirichletBC.from_predicate(split_mesh, lambda x: x[:, 0] <= 1e-12, value=0.0)]
    top_right = split_mesh.locate_vertices(
        lambda x: (x[:, 0] >= 1.0 - 1e-12) & (x[:, 1] >= 1.0 - 1e-12)
    )
    peel_nbc = [fx.NeumannBC.nodal(nodes=top_right, value=35.0, component=1)]
    cfg = fx.SolverConfig(method="direct", nonlinear_rtol=1e-10, nonlinear_atol=1e-11)
    scales = [0.05, 1.0, 0.5]  # pre-peak -> post-peak softening -> secant unloading

    for law_a, law_b in (
        (
            ExponentialCohesiveLaw(sigma_c=20.0, delta_c=0.003, dim=2, irreversible=True),
            MockMLTractionSeparationLaw.from_exponential(
                sigma_c=20.0, delta_c=0.003, dim=2, irreversible=True
            ),
        ),
        (bil_std, bil_mck),
    ):
        if_a = CohesiveInterface(split_mesh, icells, law_a)
        if_b = CohesiveInterface(split_mesh, icells, law_b)
        sols_a = fx.Problem(
            sp, bulk, dirichlet_bcs=bcs, neumann_bcs=peel_nbc, contributions=[if_a]
        ).solve_load_steps(scales, cfg)
        sols_b = fx.Problem(
            sp, bulk, dirichlet_bcs=bcs, neumann_bcs=peel_nbc, contributions=[if_b]
        ).solve_load_steps(scales, cfg)
        for sa, sb in zip(sols_a, sols_b):
            np.testing.assert_allclose(
                np.asarray(sb.u_flat), np.asarray(sa.u_flat), rtol=1e-9, atol=1e-10
            )
            fa = if_a.evaluate_fields(sa.u_flat, state=sa.contrib_states[0])
            fb = if_b.evaluate_fields(sb.u_flat, state=sb.contrib_states[0])
            np.testing.assert_allclose(
                np.asarray(fb["traction_local"]),
                np.asarray(fa["traction_local"]),
                rtol=1e-9,
                atol=1e-9,
            )


# ===========================================================================
# 3. Composite Plasticity & Continuum Damage + AD/Tangent Consistency
# ===========================================================================


def test_composite_plasticity_sun_chen_and_tsai_wu_physics_and_ad() -> None:
    """Verify Sun-Chen fiber-elasticity (d_eps_p_11 == 0), Tsai-Wu T/C asymmetry, and AD vs FD tangents."""
    # 1) SunChenCompositePlasticity: exact zero fiber-axis plastic strain in 2D (rotated ply) and 3D
    angle = 35.0
    sc2 = SunChenCompositePlasticity(
        E_x=140e3,
        E_y=10e3,
        nu_xy=0.30,
        G_xy=5e3,
        sigma_y0=50.0,
        H_iso=2.0e3,
        a_66=2.0,
        angle_deg=angle,
        dim=2,
    )
    grad_2d = jnp.array([[[[0.015, 0.012], [0.008, -0.010]]]], dtype=jnp.float64)
    _, sig2, st2 = sc2.constitutive_update(
        jnp.zeros((1, 1, 2)), grad_2d, jnp.zeros((1, 1, 2)), None, None
    )
    assert float(st2["epbar"][0, 0]) > 1e-3
    # Rotate plastic strain tensor back to ply material axes (1, 2)
    ep_glob = sc2.derived_quantities()["plastic_strain"].stateful_evaluator(
        jnp.zeros((1, 1, 2)), grad_2d, jnp.zeros((1, 1, 2)), st2, sc2.default_params()
    )[0, 0]
    th = math.radians(angle)
    R2 = np.array([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]])
    ep_ply = R2 @ np.asarray(ep_glob) @ R2.T
    assert abs(float(ep_ply[0, 0])) <= 1e-13
    assert abs(float(ep_ply[1, 1])) > 1e-4 or abs(float(ep_ply[0, 1])) > 1e-4

    sc3 = SunChenCompositePlasticity(
        E_x=140e3,
        E_y=10e3,
        nu_xy=0.30,
        G_xy=5e3,
        sigma_y0=50.0,
        H_iso=2.0e3,
        a_66=1.8,
        a_44=1.6,
        beta_22=0.2,
        dim=3,
    )
    grad_3d = jnp.array(
        [[[[0.020, 0.010, 0.006], [0.010, 0.012, 0.008], [0.006, 0.008, -0.009]]]],
        dtype=jnp.float64,
    )
    _, _, st3 = sc3.constitutive_update(
        jnp.zeros((1, 1, 3)), grad_3d, jnp.zeros((1, 1, 3)), None, None
    )
    assert float(st3["epbar"][0, 0]) > 1e-3
    assert abs(float(st3["eps_p"][0, 0, 0])) <= 1e-13

    # Constitutive + element-level consistent tangent vs central FD + differentiable_step sensitivity
    assert _check_constitutive_tangent_vs_fd(sc2, grad_2d) < 1e-6
    assert _check_constitutive_tangent_vs_fd(sc3, grad_3d) < 1e-6

    m1 = fx.unit_square_quad(1, 1)
    sp1 = fx.FunctionSpace(m1, n_components=2)
    u_trial = jnp.array(
        [0.0, 0.0, 0.014, 0.003, 0.004, 0.011, 0.018, 0.015], dtype=jnp.float64
    )
    K_ad_sc = np.asarray(assemble_element_stiffness(sp1, sc2, u_trial, sc2.default_params()))[0]
    K_fd_sc = _fd_element_stiffness(sp1, sc2, u_trial, sc2.default_params())
    assert _rel_err(K_ad_sc, K_fd_sc) < 1e-6

    bcs1 = [
        fx.DirichletBC.from_predicate(m1, lambda x: x[:, 0] <= 1e-12, value=0.0),
        fx.DirichletBC.from_predicate(
            m1, lambda x: x[:, 0] >= 1.0 - 1e-12, value=0.012, component=0
        ),
        fx.DirichletBC.from_predicate(
            m1, lambda x: x[:, 0] >= 1.0 - 1e-12, value=0.010, component=1
        ),
    ]
    prob_sc = fx.Problem(sp1, sc2, dirichlet_bcs=bcs1)
    dstep_sc = prob_sc.differentiable_step(
        fx.SolverConfig(method="direct", nonlinear_rtol=1e-11, nonlinear_atol=1e-12)
    )
    st0_sc = sc2.init_state(sp1.n_elements, sp1.geometry.x_q.shape[1])
    p0_sc = sc2.default_params()

    @jax.jit
    def _sc_obj(sy0_val: jax.Array) -> jax.Array:
        u_out, st_out = dstep_sc({**p0_sc, "sigma_y0": sy0_val}, st0_sc, 1.0)
        return jnp.sum(u_out**2) + jnp.sum(st_out["epbar"] ** 2)

    sy0 = jnp.asarray(50.0, dtype=jnp.float64)
    g_ad = float(jax.grad(_sc_obj)(sy0))
    h = 1e-5
    g_fd = float((_sc_obj(sy0 + h) - _sc_obj(sy0 - h)) / (2.0 * h))
    assert abs(g_ad - g_fd) / max(abs(g_fd), 1e-12) < 1e-5

    # 2) TsaiWuPlasticity: tension/compression asymmetry + associative & non-associative AD tangents
    tw_assoc = TsaiWuPlasticity(
        E_x=80e3,
        E_y=12e3,
        nu_xy=0.30,
        G_xy=4.5e3,
        X_t=60.0,
        X_c=140.0,
        Y_t=35.0,
        Y_c=110.0,
        S_12=45.0,
        H_iso=1.5e3,
        associative=True,
        dim=2,
    )
    tw_nonassoc = TsaiWuPlasticity(
        E_x=80e3,
        E_y=12e3,
        nu_xy=0.30,
        G_xy=4.5e3,
        X_t=60.0,
        X_c=140.0,
        Y_t=35.0,
        Y_c=110.0,
        S_12=45.0,
        H_iso=1.5e3,
        associative=False,
        dim=2,
    )
    assert tw_assoc.is_symmetric is True and tw_nonassoc.is_symmetric is False

    # Transverse strain +/-0.005: exceeds Y_t/E_y (~0.0029) in tension, stays below Y_c/E_y (~0.0092) in compression
    g_tens = jnp.array([[[[0.0, 0.0], [0.0, 0.0055]]]], dtype=jnp.float64)
    g_comp = -g_tens
    _, _, st_t = tw_assoc.constitutive_update(
        jnp.zeros((1, 1, 2)), g_tens, jnp.zeros((1, 1, 2)), None, None
    )
    _, _, st_c = tw_assoc.constitutive_update(
        jnp.zeros((1, 1, 2)), g_comp, jnp.zeros((1, 1, 2)), None, None
    )
    assert float(st_t["epbar"][0, 0]) > 1e-3
    assert float(st_c["epbar"][0, 0]) <= 1e-12

    g_tw = jnp.array([[[[0.012, 0.007], [0.005, 0.009]]]], dtype=jnp.float64)
    for tw_m in (tw_assoc, tw_nonassoc):
        assert _check_constitutive_tangent_vs_fd(tw_m, g_tw) < 1e-6

    # End-to-end non-associative solve via GMRES
    sol_na = fx.Problem(sp1, tw_nonassoc, dirichlet_bcs=bcs1).solve(
        fx.SolverConfig(method="gmres", preconditioner="none", nonlinear_rtol=1e-10, nonlinear_atol=1e-11)
    )
    assert float(jnp.max(sol_na.compute_derived("equivalent_plastic_strain").quadrature_values)) > 1e-4


def test_continuum_damage_chennie_resolved_ad_and_composite_isotropic_tangents() -> None:
    """Verify ChennieMatrixDamage event-resolved AD vs central FD across threshold crossings, RegionPhysics BVP, and Hashin/Simo-Ju damage tangents."""
    # 1) ChennieMatrixDamage: multi-step rollout crossing yield & damage thresholds mid-step
    chen_res = ChennieMatrixDamage(event_resolved=True, dim=2, formulation="plane_strain")
    chen_plain = ChennieMatrixDamage(event_resolved=False, dim=2, formulation="plane_strain")

    # 28 steps ramping uniaxial/biaxial tensile strain past both sigmay_t/E (~0.016) and eps_t (0.04)
    t_steps = jnp.linspace(0.0, 1.0, 28, dtype=jnp.float64)
    eps_path = t_steps[:, None, None] * jnp.array([[0.065, 0.012], [0.012, -0.015]], dtype=jnp.float64)

    sig_t, st_t = chen_res.rollout_strain_path(eps_path)
    _, st_c = chen_res.rollout_strain_path(-eps_path)
    assert 0.05 < float(st_t["d"][-1]) < 0.999
    # Raghava pressure asymmetry: tensile path accumulates far more damage than equal-magnitude compressive path
    assert float(st_t["d"][-1]) > float(st_c["d"][-1]) + 0.05

    p0 = chen_res.default_params()

    def _rollout_loss(model: ChennieMatrixDamage, vec: jax.Array) -> jax.Array:
        p = {**p0, "E": vec[0], "eps_t": vec[1], "sigmay_t": vec[2]}
        sig_h, st_h = model.rollout_strain_path(eps_path, p)
        return jnp.sum(sig_h[-1] ** 2) + 1.0e3 * st_h["d"][-1]

    v0 = jnp.array([3900.0, 0.04, 62.0], dtype=jnp.float64)
    g_ad_res = np.asarray(jax.grad(lambda v: _rollout_loss(chen_res, v))(v0))
    steps_fd = np.array([1.0e-2, 1.0e-6, 1.0e-3], dtype=np.float64)
    g_fd_res = np.zeros(3, dtype=np.float64)
    for k in range(3):
        dv = jnp.zeros(3, dtype=jnp.float64).at[k].set(steps_fd[k])
        lp = float(_rollout_loss(chen_res, v0 + dv))
        lm = float(_rollout_loss(chen_res, v0 - dv))
        g_fd_res[k] = (lp - lm) / (2.0 * steps_fd[k])
    assert _rel_err(g_ad_res, g_fd_res) < 2e-4
    # Confirm plain model also runs cleanly on identical history
    sig_pl, _ = chen_plain.rollout_strain_path(eps_path)
    assert sig_pl.shape == sig_t.shape

    # Fiber-matrix two-region BVP with ChennieMatrixDamage
    m_bi = fx.unit_square_quad(2, 1).with_regions(
        {"fiber": [0], "matrix": [1]}
    )
    sp_bi = fx.FunctionSpace(m_bi, n_components=2)
    reg_phys = fx.RegionPhysics(
        m_bi,
        {
            "fiber": fx.LinearElasticity(E=70e3, nu=0.22, dim=2, formulation="plane_strain"),
            "matrix": chen_res,
        },
    )
    bcs_bi = [
        fx.DirichletBC.from_predicate(m_bi, lambda x: x[:, 0] <= 1e-12, value=0.0),
        fx.DirichletBC.from_predicate(
            m_bi, lambda x: x[:, 0] >= 1.0 - 1e-12, value=0.05, component=0
        ),
    ]
    prob_bi = fx.Problem(sp_bi, reg_phys, dirichlet_bcs=bcs_bi)
    sols_bi = prob_bi.solve_load_steps([0.35, 0.70, 1.0], fx.SolverConfig(method="direct"))
    dmg_mat = sols_bi[-1].compute_derived("damage", region="matrix").quadrature_values
    assert float(jnp.max(dmg_mat)) > 0.0

    # 2) CompositeContinuumDamage & IsotropicContinuumDamage: softening, unloading, closure, AD vs FD
    ccd = CompositeContinuumDamage(
        E_x=130e3,
        E_y=9e3,
        nu_xy=0.30,
        G_xy=4.5e3,
        X_t=1500.0,
        X_c=1200.0,
        Y_t=50.0,
        Y_c=180.0,
        S_12=70.0,
        G_f1t=40.0,
        G_f1c=35.0,
        G_f2t=0.4,
        G_f2c=1.2,
        l_char=1.0,
        dim=2,
    )
    assert ccd.is_symmetric is False

    # Transverse tension causes matrix damage d_2t > 0 while fiber damage d_1t == 0;
    # subsequent transverse compression recovers normal stiffness via crack closure
    g_m_tens = jnp.array([[[[0.0, 0.0], [0.0, 0.012]]]], dtype=jnp.float64)
    _, sig_mt, st_ccd = ccd.constitutive_update(
        jnp.zeros((1, 1, 2)), g_m_tens, jnp.zeros((1, 1, 2)), None, None
    )
    assert float(st_ccd["d_2t"][0, 0]) > 0.2 and float(st_ccd["d_1t"][0, 0]) <= 1e-8
    # Unload to half strain: damage stays strictly constant (irreversible)
    _, _, st_ccd_unl = ccd.constitutive_update(
        jnp.zeros((1, 1, 2)), 0.5 * g_m_tens, jnp.zeros((1, 1, 2)), st_ccd, None
    )
    np.testing.assert_allclose(
        np.asarray(st_ccd_unl["d_2t"]), np.asarray(st_ccd["d_2t"]), rtol=1e-12, atol=1e-12
    )
    # Reverse into transverse compression (-0.004): compressive normal stress exceeds degraded tensile secant
    g_m_comp = jnp.array([[[[0.0, 0.0], [0.0, -0.004]]]], dtype=jnp.float64)
    _, sig_mc, _ = ccd.constitutive_update(
        jnp.zeros((1, 1, 2)), g_m_comp, jnp.zeros((1, 1, 2)), st_ccd, None
    )
    _, sig_mt_small, _ = ccd.constitutive_update(
        jnp.zeros((1, 1, 2)), -g_m_comp, jnp.zeros((1, 1, 2)), st_ccd, None
    )
    assert abs(float(sig_mc[0, 0, 1, 1])) > abs(float(sig_mt_small[0, 0, 1, 1])) * 1.25

    g_dmg = jnp.array([[[[0.016, 0.005], [0.004, 0.014]]]], dtype=jnp.float64)
    assert _check_constitutive_tangent_vs_fd(ccd, g_dmg) < 1e-6

    for soft_kind in ("exponential", "linear"):
        iso_d = IsotropicContinuumDamage.from_strength(
            E=3000.0,
            nu=0.30,
            sigma_0=20.0,
            softening=soft_kind,
            B_soft=1.5,
            kappa_f=2.5 * (20.0 / math.sqrt(3000.0)),
            dim=2,
        )
        assert iso_d.is_symmetric is False
        assert _check_constitutive_tangent_vs_fd(iso_d, g_dmg) < 1e-6


# ===========================================================================
# 4. Cohesive Zone Patch & Progressive Delamination Across All Laws
# ===========================================================================


def test_cohesive_interface_patch_delamination_unloading_compression_and_ad() -> None:
    """Verify 2D/3D mesh splitting, rigid-motion invariance, fracture energy, softening/unloading/compression, and AD across all TSLs."""
    # 1) 2D & 3D insert_cohesive_interface point-wise node pairing & zero-jump rigid motion
    for mesh_in in (fx.unit_square_quad(2, 2), fx.unit_cube_hex(1, 1, 2)):
        dim = mesh_in.dim
        m_reg = mesh_in.with_regions(
            {
                "lower": lambda c, d=dim: c[:, d - 1] < 0.5,
                "upper": lambda c, d=dim: c[:, d - 1] >= 0.5,
            }
        )
        m_split, icells = insert_cohesive_interface(m_reg, "lower", "upper")
        nf = icells.shape[1] // 2
        np.testing.assert_allclose(
            m_split.vertices[icells[:, :nf]],
            m_split.vertices[icells[:, nf:]],
            rtol=0.0,
            atol=1e-14,
        )
        law_chk = BilinearCohesiveLaw(dim=dim)
        iface_chk = CohesiveInterface(m_split, icells, law_chk, corotational=True)
        # Apply finite rigid-body translation + rotation to all vertices
        ang = 0.35
        c, s = math.cos(ang), math.sin(ang)
        R_rig = np.eye(dim, dtype=np.float64)
        R_rig[:2, :2] = [[c, -s], [s, c]]
        shift = np.full((dim,), 0.42, dtype=np.float64)
        u_rigid = jnp.asarray(
            (m_split.vertices @ (R_rig.T - np.eye(dim)) + shift).ravel(), dtype=jnp.float64
        )
        r_rig = iface_chk.assemble_residual(
            u_rigid, iface_chk.default_params(), n_dofs=m_split.n_vertices * dim
        )
        assert float(jnp.max(jnp.abs(r_rig))) <= 1e-13

    # 2) Constitutive Mode-I / BK mixed-mode fracture energy & AD tangent vs FD across all 4 laws
    laws_2d = [
        (
            "bilinear",
            BilinearCohesiveLaw(
                K_n=1.0e5, K_t=1.0e5, sigma_max=30.0, tau_max=45.0, G_Ic=0.30, G_IIc=0.80, dim=2
            ),
            0.30,
            0.030,
        ),
        (
            "exponential",
            ExponentialCohesiveLaw.from_fracture_energy(sigma_c=30.0, G_c=0.30, dim=2),
            0.30,
            0.045,
        ),
        (
            "trapezoidal",
            TrapezoidalCohesiveLaw(
                sigma_max=30.0, delta_1=0.001, delta_2=0.006, delta_f=0.015, smooth_eps=1e-5, dim=2
            ),
            0.5 * 30.0 * (0.015 + 0.006 - 0.001),
            0.020,
        ),
    ]
    laws_2d.append(("mock_ml", MockMLTractionSeparationLaw.from_law(laws_2d[0][1]), 0.30, 0.030))

    d_probe = jnp.array([[[0.0035, 0.0018]]], dtype=jnp.float64)
    eps_fd = 1e-7
    for name, law, g_ic_exact, d_max_int in laws_2d:
        # Tangent vs central FD
        st0 = law.init_state(1, 1)
        K_ad = np.asarray(law.tangent(d_probe, st0))[0, 0]
        K_fd = np.zeros((2, 2), dtype=np.float64)
        for j in range(2):
            dd = jnp.zeros_like(d_probe).at[0, 0, j].set(eps_fd)
            tp, _ = law.evaluate(d_probe + dd, st0)
            tm, _ = law.evaluate(d_probe - dd, st0)
            K_fd[:, j] = np.asarray(tp[0, 0] - tm[0, 0]) / (2.0 * eps_fd)
        assert _rel_err(K_ad, K_fd) < 1e-6, f"Tangent FD mismatch on {name}"

        # Mode-I fracture energy numerical integration
        dn_grid = np.linspace(0.0, d_max_int, 600)
        d_vec = jnp.stack([jnp.asarray(dn_grid), jnp.zeros_like(jnp.asarray(dn_grid))], axis=-1)[
            None, :, :
        ]
        tn_vals, _ = law.evaluate(d_vec, law.init_state(1, len(dn_grid)))
        g_num = float(np.trapezoid(np.asarray(tn_vals[0, :, 0]), dn_grid))
        assert abs(g_num - g_ic_exact) / g_ic_exact < 0.01, f"G_Ic mismatch on {name}: {g_num} vs {g_ic_exact}"

    # Verify BK mixed-mode fracture energy at 45-degree opening/shear mixity on BilinearCohesiveLaw
    bil_law = laws_2d[0][1]
    ds_grid = np.linspace(0.0, 0.045, 700)
    d_mix = jnp.stack([jnp.asarray(ds_grid), jnp.asarray(ds_grid)], axis=-1)[None, :, :]
    t_mix, _ = bil_law.evaluate(d_mix, bil_law.init_state(1, len(ds_grid)))
    g_mix_num = float(
        np.trapezoid(np.asarray(t_mix[0, :, 0]), ds_grid)
        + np.trapezoid(np.asarray(t_mix[0, :, 1]), ds_grid)
    )
    g_mix_bk = 0.30 + (0.80 - 0.30) * (0.5**1.45)
    assert abs(g_mix_num - g_mix_bk) / g_mix_bk < 0.01

    # 3) End-to-end DCB cohesive delamination across all 4 laws:
    #    elastic loading -> post-peak softening -> irreversible secant unloading -> compression closure
    m_patch = fx.unit_square_quad(1, 2).with_regions(
        {"bot": [0], "top": [1]}
    )
    m_sp, ic_sp = insert_cohesive_interface(m_patch, "bot", "top")
    sp_coh = fx.FunctionSpace(m_sp, n_components=2)
    bulk_dcb = fx.LinearElasticity(E=5.0e4, nu=0.25, dim=2, formulation="plane_strain")
    bcs_coh = [fx.DirichletBC.from_predicate(m_sp, lambda x: x[:, 0] <= 1e-12, value=0.0)]
    mouth_top = m_sp.locate_vertices(
        lambda x: (x[:, 0] >= 1.0 - 1e-12) & (x[:, 1] >= 1.0 - 1e-12)
    )
    peel_coh = [fx.NeumannBC.nodal(nodes=mouth_top, value=55.0, component=1)]

    for idx, (name, law, _, _) in enumerate(laws_2d):
        cfg_step = fx.SolverConfig(
            method="gmres" if idx == 0 else "direct",
            nonlinear_rtol=1e-10,
            nonlinear_atol=1e-11,
        )
        iface = CohesiveInterface(m_sp, ic_sp, law)
        prob_c = fx.Problem(
            sp_coh, bulk_dcb, dirichlet_bcs=bcs_coh, neumann_bcs=peel_coh, contributions=[iface]
        )
        sols = prob_c.solve_load_steps([0.02, 1.0, 0.5, -0.25], cfg_step)
        fields = [
            iface.evaluate_fields(s.u_flat, state=s.contrib_states[0])
            for s in sols
        ]
        xq_x = np.asarray(fields[0]["quadrature_coords"][0, :, 0])
        m_q = int(np.argmax(xq_x))
        t_el = float(fields[0]["traction_local"][0, m_q, 0])
        d_soft = float(fields[1]["delta_local"][0, m_q, 0])
        t_soft = float(fields[1]["traction_local"][0, m_q, 0])
        t_unl = float(fields[2]["traction_local"][0, m_q, 0])
        d_comp = float(fields[3]["delta_local"][0, m_q, 0])
        t_comp = float(fields[3]["traction_local"][0, m_q, 0])

        assert t_el > 0.0, f"{name}: expected positive pre-peak traction"
        assert d_soft > 0.0065 and 0.0 < t_soft < 30.0, (
            f"{name}: expected crack mouth in post-peak softening (d_soft={d_soft}, t_soft={t_soft})"
        )
        np.testing.assert_allclose(
            np.asarray(sols[2].u_flat), 0.5 * np.asarray(sols[1].u_flat), rtol=1e-8, atol=1e-9
        )
        assert abs(t_unl - 0.5 * t_soft) / max(t_soft, 1e-8) < 1e-7, (
            f"{name}: expected exact secant unloading t_unl == 0.5 * t_soft, got {t_unl} vs {t_soft}"
        )
        assert d_comp < 0.0 and t_comp < -1.0, (
            f"{name}: expected compression interpenetration penalty, got d={d_comp}, t={t_comp}"
        )

    # Verify differentiable_solve(wrt="contributions") matches central FD
    exp_rev = ExponentialCohesiveLaw(sigma_c=25.0, delta_c=0.005, dim=2, irreversible=False)
    if_rev = CohesiveInterface(m_sp, ic_sp, exp_rev)
    prob_rev = fx.Problem(
        sp_coh,
        fx.LinearElasticity(E=2.0e4, nu=0.25, dim=2, formulation="plane_strain"),
        dirichlet_bcs=bcs_coh,
        neumann_bcs=[fx.NeumannBC.nodal(nodes=mouth_top, value=5.0, component=1)],
        contributions=[if_rev],
    )
    dsolve_c = prob_rev.differentiable_solve(
        fx.SolverConfig(method="direct", nonlinear_rtol=1e-10, nonlinear_atol=1e-11),
        wrt="contributions",
    )
    cp0 = if_rev.default_params()
    loss_c = jax.jit(lambda sc: jnp.sum(dsolve_c([{**cp0, "sigma_c": sc}]) ** 2))
    sc0 = jnp.asarray(25.0, dtype=jnp.float64)
    g_ad_c = float(jax.grad(loss_c)(sc0))
    h_c = 1e-4
    g_fd_c = float((loss_c(sc0 + h_c) - loss_c(sc0 - h_c)) / (2.0 * h_c))
    assert abs(g_ad_c - g_fd_c) / max(abs(g_fd_c), 1e-12) < 1e-5


# ===========================================================================
# 5. Fiber Mechanics End-to-End (Beams, Trusses, & Jaxhash Contact)
# ===========================================================================


def test_beam3d_euler_bernoulli_timoshenko_and_corotational_elastica() -> None:
    """Verify Beam3DPhysics Euler-Bernoulli, Timoshenko shear, Bhamidipati, and large-rotation corotational elastica."""
    L = 2.0
    sec = BeamSection.circular(0.10)
    E_b, nu_b = 2.0e5, 0.30
    G_b = E_b / (2.0 * (1.0 + nu_b))
    P_tip = 5.0

    fib = create_straight_fiber(8, [0.0, 0.0, 0.0], [L, 0.0, 0.0], diameter=0.10)
    mesh = fib.mesh
    sp_beam = fx.FunctionSpace(mesh, n_components=6)
    clamp = [fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.0)]
    tip_node = mesh.locate_vertices(lambda x: x[:, 0] >= L - 1e-12)
    tip_f = [fx.NeumannBC.nodal(nodes=tip_node, value=P_tip, component=int(BeamDof.U_Y))]

    # 1) Euler-Bernoulli linear cantilever: exact tip deflection & tip rotation
    eb_phys = Beam3DPhysics(E=E_b, nu=nu_b, section=sec, kappa_shear=None, formulation="linear")
    sol_eb = fx.Problem(sp_beam, eb_phys, dirichlet_bcs=clamp, neumann_bcs=tip_f).solve(
        fx.SolverConfig(method="direct")
    )
    w_eb_exact = P_tip * (L**3) / (3.0 * E_b * sec.Iz)
    th_eb_exact = P_tip * (L**2) / (2.0 * E_b * sec.Iz)
    u_tip_eb = np.asarray(sol_eb.u[int(tip_node[0])])
    np.testing.assert_allclose(u_tip_eb[BeamDof.U_Y], w_eb_exact, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(u_tip_eb[BeamDof.THETA_Z], th_eb_exact, rtol=1e-10, atol=1e-12)
    # Total strain energy == 0.5 * P * w_tip
    se_total = float(
        jnp.sum(sol_eb.compute_derived("strain_energy").quadrature_values * sp_beam.geometry.JxW)
    )
    np.testing.assert_allclose(se_total, 0.5 * P_tip * w_eb_exact, rtol=1e-10, atol=1e-12)

    # 2) Timoshenko shear-deformable beam: exact tip deflection P L^3 / (3 E I) + P L / (kappa G A)
    kappa = 5.0 / 6.0
    timo_phys = Beam3DPhysics(
        E=E_b, nu=nu_b, section=sec, kappa_shear=kappa, formulation="linear"
    )
    sol_tm = fx.Problem(sp_beam, timo_phys, dirichlet_bcs=clamp, neumann_bcs=tip_f).solve(
        fx.SolverConfig(method="direct")
    )
    w_tm_exact = w_eb_exact + (P_tip * L) / (kappa * G_b * sec.A)
    np.testing.assert_allclose(
        float(sol_tm.u[int(tip_node[0]), BeamDof.U_Y]), w_tm_exact, rtol=1e-10, atol=1e-12
    )

    # 3) Bhamidipati frozen-frame small-load match & pre-strain tension stiffening
    bham_0 = Beam3DPhysics(
        E=E_b, nu=nu_b, section=sec, pre_strain=0.0, formulation="bhamidipati"
    )
    bham_pre = Beam3DPhysics(
        E=E_b, nu=nu_b, section=sec, pre_strain=0.005, formulation="bhamidipati"
    )
    p_inf = 1.0e-4
    small_f = [fx.NeumannBC.nodal(nodes=tip_node, value=p_inf, component=int(BeamDof.U_Y))]
    cfg_dir = fx.SolverConfig(method="direct", nonlinear_rtol=1e-11, nonlinear_atol=1e-13)
    sol_bh0 = fx.Problem(sp_beam, bham_0, dirichlet_bcs=clamp, neumann_bcs=small_f).solve(cfg_dir)
    sol_bhp = fx.Problem(sp_beam, bham_pre, dirichlet_bcs=clamp, neumann_bcs=small_f).solve(cfg_dir)
    w_small_exact = p_inf * (L**3) / (3.0 * E_b * sec.Iz)
    assert abs(float(sol_bh0.u[int(tip_node[0]), BeamDof.U_Y]) - w_small_exact) / w_small_exact < 1e-5
    assert float(sol_bhp.u[int(tip_node[0]), BeamDof.U_Y]) < float(sol_bh0.u[int(tip_node[0]), BeamDof.U_Y])

    # 4) Large-rotation 3D corotational cantilever elastica under end moment M = (2*pi/3) * E*I / L (120 deg roll-up)
    L_el = 10.0
    sec_el = BeamSection.circular(0.20)
    fib_el = create_straight_fiber(12, [0.0, 0.0, 0.0], [L_el, 0.0, 0.0], diameter=0.20)
    sp_el = fx.FunctionSpace(fib_el.mesh, n_components=6)
    corot_phys = Beam3DPhysics(
        E=1.0e5, nu=0.30, section=sec_el, formulation="corotational"
    )
    phi_target = (2.0 * math.pi) / 3.0  # 120 degrees (> 90 deg!)
    M_end = phi_target * 1.0e5 * sec_el.Iz / L_el
    tip_el = fib_el.mesh.locate_vertices(lambda x: x[:, 0] >= L_el - 1e-12)
    sols_el = fx.Problem(
        sp_el,
        corot_phys,
        dirichlet_bcs=[
            fx.DirichletBC.from_predicate(fib_el.mesh, lambda x: x[:, 0] <= 1e-12, value=0.0)
        ],
        neumann_bcs=[fx.NeumannBC.nodal(nodes=tip_el, value=M_end, component=int(BeamDof.THETA_Z))],
    ).solve_load_steps(
        [0.5, 1.0],
        fx.SolverConfig(
            method="direct",
            line_search=False,
            nonlinear_max_iter=25,
            nonlinear_rtol=1e-10,
            nonlinear_atol=1e-10,
        ),
    )
    assert bool(sols_el[-1].solver_info.converged)
    u_el_tip = np.asarray(sols_el[-1].u[int(tip_el[0])])
    ux_ex = L_el * ((math.sin(phi_target) / phi_target) - 1.0)
    uy_ex = L_el * ((1.0 - math.cos(phi_target)) / phi_target)
    assert abs(u_el_tip[BeamDof.U_X] - ux_ex) / L_el < 5e-3
    assert abs(u_el_tip[BeamDof.U_Y] - uy_ex) / uy_ex < 5e-3
    assert abs(u_el_tip[BeamDof.THETA_Z] - phi_target) / phi_target < 1e-3


def test_truss_linear_nonlinear_strains_and_jaxhash_contact_beam_and_truss() -> None:
    """Verify TrussPhysics across strain measures, jax_hash_contact_batch vs exact pairs, and solve_fiber_contact_bvp for beams & trusses."""
    # 1) 3D two-bar symmetric truss across all 4 strain measures + pre-strain + tangent FD check
    verts_tr = np.array(
        [[-1.0, 0.0, 0.0], [0.0, 0.0, 0.5], [1.0, 0.0, 0.0]], dtype=np.float64
    )
    cells_tr = np.array([[0, 1], [1, 2]], dtype=np.int32)
    mesh_tr = fx.Mesh(vertices=verts_tr, cells=cells_tr, cell_type=fx.CellType.INTERVAL, degree=1)
    sp_tr = fx.FunctionSpace(mesh_tr, n_components=3)
    bcs_tr = [
        fx.DirichletBC.from_predicate(
            mesh_tr, lambda x: np.abs(x[:, 0]) >= 1.0 - 1e-12, value=0.0
        ),
        fx.DirichletBC.from_predicate(mesh_tr, lambda x: np.ones(len(x), dtype=bool), value=0.0, component=1),
    ]
    apex_load = [fx.NeumannBC.nodal(nodes=[1], value=12.0, component=2)]

    for measure in ("linear", "green_lagrange"):
        tp = TrussPhysics(E=1.0e4, A=0.05, dim=3, pre_strain=0.002 if measure != "linear" else 0.0, strain_measure=measure)
        sol_t = fx.Problem(sp_tr, tp, dirichlet_bcs=bcs_tr, neumann_bcs=apex_load).solve(
            fx.SolverConfig(method="direct", nonlinear_rtol=1e-11, nonlinear_atol=1e-12)
        )
        assert float(sol_t.u[1, 2]) > 0.0
        ax_f = sol_t.compute_derived("axial_force").quadrature_values
        assert ax_f.shape[0] == 2 and bool(jnp.all(ax_f > 0.0))

    # Direct element residual & stiffness verification across engineering & logarithmic measures
    xe_chk = jnp.asarray(verts_tr[cells_tr[:1]], dtype=jnp.float64)
    ue_chk = jnp.array([[[0.0, 0.0, 0.0], [0.05, -0.02, 0.09]]], dtype=jnp.float64)
    for measure in ("engineering", "logarithmic"):
        tp_m = TrussPhysics(E=1.0e4, A=0.05, dim=3, pre_strain=0.002, strain_measure=measure)
        K_m = np.asarray(tp_m.element_stiffness(ue_chk, xe_chk, tp_m.default_params()))[0]
        np.testing.assert_allclose(K_m, K_m.T, atol=1e-12)

    # Single-element 3D truss analytical stiffness vs central FD
    m_bar = create_straight_fiber(1, [0.0, 0.0, 0.0], [1.2, 0.4, -0.3]).mesh
    sp_bar = fx.FunctionSpace(m_bar, n_components=3)
    tp_gl = TrussPhysics(E=5.0e3, A=0.08, dim=3, pre_strain=0.005, strain_measure="green_lagrange")
    u_bar = jnp.array([0.0, 0.0, 0.0, 0.08, -0.05, 0.06], dtype=jnp.float64)
    K_ad_bar = np.asarray(assemble_element_stiffness(sp_bar, tp_gl, u_bar, tp_gl.default_params()))[0]
    K_fd_bar = _fd_element_stiffness(sp_bar, tp_gl, u_bar, tp_gl.default_params())
    assert _rel_err(K_ad_bar, K_fd_bar) < 1e-7

    # 2) jax_hash_contact_batch exact pair-set match against brute-force search + ContactCapacityError
    centers_2d = hex_pack(radius_or_layers=0.14, pitch=0.125)
    assert centers_2d.shape[0] == 7
    x0s = np.column_stack([np.zeros(len(centers_2d)), centers_2d])
    x1s = np.column_stack([np.ones(len(centers_2d)), centers_2d])
    bundle = create_fiber_bundle(12, x0s, x1s, diameters=0.10)
    rng = np.random.default_rng(42)
    pts = bundle.mesh.vertices + rng.normal(scale=0.012, size=bundle.mesh.vertices.shape)
    fids = bundle.fiber_ids
    diams = bundle.diameters
    search_ratio = 1.45
    adj_blk = 2

    c_cells, c_active, c_count, c_exhausted = jax_hash_contact_batch(
        points=pts,
        point_fiber_ids=fids,
        adjacency_block=adj_blk,
        point_diameters=diams,
        search2radius_ratio=search_ratio,
    )
    assert not bool(c_exhausted)
    hash_pairs = {
        (int(row[0]), int(row[1]))
        for row in np.asarray(c_cells, dtype=np.int32)[np.asarray(c_active, dtype=bool)]
    }
    assert len(hash_pairs) == int(c_count) and len(hash_pairs) > 20

    # Exact brute-force pair set
    n_pts = pts.shape[0]
    radii = 0.5 * diams
    brute_pairs: set[tuple[int, int]] = set()
    for i in range(n_pts):
        for j in range(i + 1, n_pts):
            if fids[i] == fids[j] and abs(j - i) <= adj_blk:
                continue
            dist = float(np.linalg.norm(pts[i] - pts[j]))
            if dist <= search_ratio * (radii[i] + radii[j]):
                brute_pairs.add((i, j))
    assert hash_pairs == brute_pairs

    # Verify ContactCapacityError when rigid_contact_max is intentionally tiny
    _, _, cnt_small, exh_small = jax_hash_contact_batch(
        points=pts,
        point_fiber_ids=fids,
        adjacency_block=adj_blk,
        point_diameters=diams,
        search2radius_ratio=search_ratio,
        rigid_contact_max=2,
    )
    with pytest.raises(ContactCapacityError):
        raise_if_jax_hash_contact_capacity_exhausted(2, cnt_small, exh_small)

    # 3) End-to-end solve_fiber_contact_bvp: 3D crossed beams AND 3D pre-tensioned crossed trusses
    crossed = create_crossed_fibers(
        n_elements_per_fiber=8, length=1.6, diameter=0.12, gap=0.01, angle_deg=90.0
    )
    cmesh = crossed.mesh
    bot_mask = crossed.bundle_ids == 0
    top_mask = crossed.bundle_ids == 1
    bot_ends = np.flatnonzero(bot_mask & (np.abs(cmesh.vertices[:, 0]) >= 0.8 - 1e-12))
    top_ends = np.flatnonzero(top_mask & (np.abs(cmesh.vertices[:, 1]) >= 0.8 - 1e-12))

    # 3a) Crossed 3D beams: top beam ends driven downward by -0.18 (> initial center-to-center 0.13)
    beam_bcs = [
        fx.DirichletBC(nodes=bot_ends, value=0.0),
        fx.DirichletBC(nodes=top_ends, value=0.0, component=0),
        fx.DirichletBC(nodes=top_ends, value=0.0, component=1),
        fx.DirichletBC(nodes=top_ends, value=-0.18, component=2),
        fx.DirichletBC(nodes=top_ends, value=0.0, component=3),
        fx.DirichletBC(nodes=top_ends, value=0.0, component=4),
        fx.DirichletBC(nodes=top_ends, value=0.0, component=5),
    ]
    beam_contact_phys = Beam3DPhysics(
        E=2.0e4, nu=0.30, section=BeamSection.circular(0.12), formulation="corotational"
    )
    cfg_cnt = fx.SolverConfig(method="direct", nonlinear_max_iter=35, nonlinear_rtol=1e-8, nonlinear_atol=1e-9)
    sols_bc, diag_bc = solve_fiber_contact_bvp(
        cmesh,
        beam_contact_phys,
        point_diameters=crossed.diameters,
        point_fiber_ids=crossed.fiber_ids,
        dirichlet_bcs=beam_bcs,
        load_scales=(0.5, 1.0),
        contact_stiffness=2.5e3,
        rigid_contact_max=24,
        solver=cfg_cnt,
    )
    assert diag_bc["active_count"] >= 1
    assert diag_bc["max_contact_force"] > 0.0
    # Without contact min_gap would be ~ -0.17; contact keeps clearance bounded and deflects bottom beam downward
    assert diag_bc["min_gap"] > -0.025
    bot_mid_uz = float(np.min(np.asarray(sols_bc[-1].u)[bot_mask, 2]))
    assert bot_mid_uz < -0.02

    # 3b) Crossed 3D pre-tensioned trusses under transverse contact
    truss_bcs = [
        fx.DirichletBC(nodes=bot_ends, value=0.0),
        fx.DirichletBC(nodes=top_ends, value=0.0, component=0),
        fx.DirichletBC(nodes=top_ends, value=0.0, component=1),
        fx.DirichletBC(nodes=top_ends, value=-0.18, component=2),
    ]
    truss_contact_phys = TrussPhysics(
        E=2.0e4, A=math.pi * (0.06**2), dim=3, pre_strain=0.015, strain_measure="green_lagrange"
    )
    sols_tc, diag_tc = solve_fiber_contact_bvp(
        cmesh,
        truss_contact_phys,
        point_diameters=crossed.diameters,
        point_fiber_ids=crossed.fiber_ids,
        dirichlet_bcs=truss_bcs,
        load_scales=(0.5, 1.0),
        contact_stiffness=1.5e3,
        rigid_contact_max=24,
        solver=cfg_cnt,
    )
    assert diag_tc["active_count"] >= 1
    assert diag_tc["max_contact_force"] > 0.0
    assert diag_tc["min_gap"] > -0.03
    assert float(np.min(np.asarray(sols_tc[-1].u)[bot_mask, 2])) < -0.01
