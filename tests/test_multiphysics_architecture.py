"""Multi-physics architecture, extensibility, API completeness, and integrity tests.

Covers:
- Shared multi-physics infrastructure executing LinearElasticity, HeatDiffusion,
  Hyperelasticity, AND a custom user-defined ReactionDiffusion (Screened Poisson)
  model through identical FunctionSpace, Problem, fem.assembly, solvers, and
  FieldOutput classes, with convergence verification for ReactionDiffusion.
- AST / static inspection proving src/fe_jax/fem/*.py, src/fe_jax/problem.py,
  and src/fe_jax/solvers/*.py contain zero physics-specific imports or references.
- Complete public API exercise covering every symbol in fe_jax.__all__ and every
  public submodule, including PeriodicBC, MultiPointConstraint, ConstraintSystem,
  Problem.assemble_system, reuse_operator=True, matrix-free solves, and VTU I/O.
- Runtime backend & dependency integrity checks (CUDA GPU, float64, zero forbidden
  external FEA libraries in sys.modules).
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import sys
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import fe_jax as fj
import fe_jax.fem as fj_fem
import fe_jax.mesh as fj_mesh
import fe_jax.mesh.io as fj_mesh_io
import fe_jax.physics as fj_physics
import fe_jax.problem as fj_problem
import fe_jax.reference as fj_ref
import fe_jax.solvers as fj_solvers


# ---------------------------------------------------------------------------
# Custom 3rd Physics: Reaction-Diffusion / Screened Poisson
#   -div(D grad c) + r c = f
# ---------------------------------------------------------------------------

class ReactionDiffusion(fj.PhysicsModel):
    """User-defined 3rd physics: Screened Poisson -div(D grad c) + r c = f."""

    n_components: int = 1
    is_linear: bool = True
    is_symmetric: bool = True

    def __init__(self, diffusivity: float, reaction: float, dim: int = 2) -> None:
        self.dim = dim
        self.n_components = 1
        self._default_params = {
            "D": jnp.asarray(diffusivity, dtype=jnp.float64),
            "r": jnp.asarray(reaction, dtype=jnp.float64),
        }

    def default_params(self) -> dict[str, jax.Array]:
        return dict(self._default_params)

    def residual_integrand(
        self,
        u_q: jax.Array,
        grad_u_q: jax.Array,
        x_q: jax.Array,
        params: Any,
    ) -> tuple[jax.Array, jax.Array]:
        p = self._default_params if params is None else params
        return p["r"] * u_q, p["D"] * grad_u_q

    def material_tangent(self, x_q: jax.Array, params: Any) -> jax.Array:
        p = self._default_params if params is None else params
        eye = jnp.eye(self.dim, dtype=jnp.float64)
        return (p["D"] * eye)[None, :, None, :]

    def reaction_tangent(self, x_q: jax.Array, params: Any) -> jax.Array:
        p = self._default_params if params is None else params
        return p["r"].reshape(1, 1)

    def derived_quantities(self) -> dict[str, fj.DerivedQuantitySpec]:
        def _diffusive_flux(u_q, grad_u_q, x_q, params):
            p = self._default_params if params is None else params
            return -p["D"] * grad_u_q[..., 0, :]

        def _reaction_rate(u_q, grad_u_q, x_q, params):
            p = self._default_params if params is None else params
            return p["r"] * u_q[..., 0]

        return {
            "diffusive_flux": fj.DerivedQuantitySpec(
                name="diffusive_flux",
                evaluator=_diffusive_flux,
                description="Fickian diffusive flux J = -D grad(c).",
            ),
            "reaction_rate": fj.DerivedQuantitySpec(
                name="reaction_rate",
                evaluator=_reaction_rate,
                description="Volumetric reaction consumption rate r * c.",
            ),
        }


# ---------------------------------------------------------------------------
# 1. Shared Multi-Physics Infrastructure & Custom 3rd Physics Verification
# ---------------------------------------------------------------------------

def test_shared_multiphysics_pipeline_all_four_models():
    """Run LinearElasticity, HeatDiffusion, Hyperelasticity, and custom ReactionDiffusion
    through the exact same FunctionSpace -> Problem -> Solution -> FieldOutput pipeline."""
    mesh = fj.rectangle_quad(6, 6)
    scalar_space = fj.FunctionSpace(mesh, n_components=1)
    vector_space = fj.FunctionSpace(mesh, n_components=2)

    cases = [
        (
            vector_space,
            fj.LinearElasticity(E=100.0, nu=0.3, dim=2, formulation="plane_stress"),
            [fj.DirichletBC.on_boundary(mesh, lambda x: np.stack([0.01 * x[:, 0], -0.003 * x[:, 1]], axis=-1))],
            None,
            ("strain", "stress", "von_mises", "strain_energy_density"),
        ),
        (
            scalar_space,
            fj.HeatDiffusion(conductivity=2.5, dim=2),
            [fj.DirichletBC.on_boundary(mesh, lambda x: 10.0 * x[:, 0] + 5.0 * x[:, 1])],
            None,
            ("temperature_gradient", "heat_flux", "heat_flux_magnitude"),
        ),
        (
            vector_space,
            fj.Hyperelasticity(E=100.0, nu=0.3, dim=2, model="neo_hookean"),
            [fj.DirichletBC.on_boundary(mesh, lambda x: np.stack([0.05 * x[:, 0], -0.02 * x[:, 1]], axis=-1))],
            None,
            ("deformation_gradient", "green_lagrange_strain", "first_piola_kirchhoff_stress", "cauchy_stress"),
        ),
        (
            scalar_space,
            ReactionDiffusion(diffusivity=1.5, reaction=4.0, dim=2),
            [fj.DirichletBC.on_boundary(mesh, 0.0)],
            lambda x: np.ones(x.shape[0]),
            ("diffusive_flux", "reaction_rate"),
        ),
    ]

    for space, physics, bcs, body_force, expected_derived in cases:
        prob = fj.Problem(space, physics, dirichlet_bcs=bcs, body_force=body_force)
        sol = prob.solve()
        assert type(sol) is fj.Solution
        assert bool(sol.solver_info.converged)
        assert sol.available_derived == expected_derived
        all_d = sol.compute_all_derived()
        assert tuple(all_d.keys()) == expected_derived
        for name, fo in all_d.items():
            assert type(fo) is fj.FieldOutput
            assert fo.name == name
            assert fo.cell_values.shape[0] == mesh.n_cells
            assert fo.nodal_values("lumped_l2").shape[0] == mesh.n_vertices
            assert fo.nodal_values("consistent_l2").shape[0] == mesh.n_vertices


def test_custom_reaction_diffusion_convergence_and_derived_quantities():
    """Verify optimal convergence rates and derived quantities for custom ReactionDiffusion."""
    D = 1.8
    r = 3.5
    pi = math.pi
    physics = ReactionDiffusion(diffusivity=D, reaction=r, dim=2)

    c_ex = lambda x: np.sin(pi * x[:, 0]) * np.sin(pi * x[:, 1])
    grad_ex = lambda x: np.stack(
        [
            pi * np.cos(pi * x[:, 0]) * np.sin(pi * x[:, 1]),
            pi * np.sin(pi * x[:, 0]) * np.cos(pi * x[:, 1]),
        ],
        axis=-1,
    )
    flux_ex = lambda x: -D * grad_ex(x)
    rxn_ex = lambda x: r * c_ex(x)
    f_fn = lambda x: (2.0 * D * pi**2 + r) * c_ex(x)

    hs, c_l2, c_h1, flx_l2, rxn_l2 = [], [], [], [], []
    for n in (8, 16, 32):
        mesh = fj.rectangle_quad(n, n)
        space = fj.FunctionSpace(mesh, n_components=1, quadrature_degree=4)
        sol = fj.Problem(
            space, physics, dirichlet_bcs=[fj.DirichletBC.on_boundary(mesh, 0.0)], body_force=f_fn
        ).solve(fj.SolverConfig(rtol=1e-12, atol=1e-14))
        hs.append(1.0 / n)
        c_l2.append(sol.l2_error(c_ex))
        c_h1.append(sol.h1_seminorm_error(grad_ex))
        flx_l2.append(sol.compute_derived("diffusive_flux").l2_error(flux_ex))
        rxn_l2.append(sol.compute_derived("reaction_rate").l2_error(rxn_ex))

    rate = lambda e: math.log(e[-2] / e[-1]) / math.log(hs[-2] / hs[-1])
    assert 1.85 <= rate(c_l2) <= 2.15
    assert 0.90 <= rate(c_h1) <= 1.15
    assert 0.90 <= rate(flx_l2) <= 1.15
    assert 1.85 <= rate(rxn_l2) <= 2.15


# ---------------------------------------------------------------------------
# 2. AST / Static Inspection: Zero Physics-Specific Duplication in Core FEA
# ---------------------------------------------------------------------------

def test_core_fea_has_zero_physics_specific_references():
    """AST scan verifying fem/, solvers/, and problem.py have zero references to concrete physics."""
    pkg_root = Path(fj.__file__).resolve().parent
    files_to_scan = (
        sorted((pkg_root / "fem").glob("*.py"))
        + sorted((pkg_root / "solvers").glob("*.py"))
        + [pkg_root / "problem.py"]
    )
    assert len(files_to_scan) >= 8

    forbidden = {
        "LinearElasticity",
        "HeatDiffusion",
        "Hyperelasticity",
        "elasticity",
        "heat",
    }

    violations: list[str] = []
    for path in files_to_scan:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for part in alias.name.split("."):
                        if part in forbidden:
                            violations.append(f"{path.name}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod_parts = (node.module or "").split(".")
                for part in mod_parts:
                    if part in forbidden:
                        violations.append(f"{path.name}:{node.lineno} from {node.module}")
                for alias in node.names:
                    if alias.name in forbidden:
                        violations.append(f"{path.name}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.Name):
                if node.id in forbidden:
                    violations.append(f"{path.name}:{node.lineno} Name {node.id}")
            elif isinstance(node, ast.Attribute):
                if node.attr in forbidden:
                    violations.append(f"{path.name}:{node.lineno} Attribute .{node.attr}")

    assert not violations, "Core FEA modules contain concrete physics references:\n" + "\n".join(violations)


# ---------------------------------------------------------------------------
# 3. Public API Completeness Test (all __all__ symbols & submodules)
# ---------------------------------------------------------------------------

def test_public_api_completeness_and_submodules(tmp_path: Path):
    """Exercise every symbol in fe_jax.__all__ and all public submodules."""
    # Verify every name in __all__ exists and is non-None
    assert isinstance(fj.__version__, str) and len(fj.__version__) > 0
    for sym in fj.__all__:
        assert hasattr(fj, sym), f"Missing exported symbol {sym} from fe_jax"
        assert getattr(fj, sym) is not None

    # Verify all public submodules are importable
    for mod in (fj_ref, fj_mesh, fj_mesh_io, fj_solvers, fj_fem, fj_physics, fj_problem):
        assert mod is not None

    # Reference elements & quadrature
    for ct in (
        fj.CellType.INTERVAL,
        fj.CellType.TRIANGLE,
        fj.CellType.QUAD,
        fj.CellType.TETRAHEDRON,
        fj.CellType.HEXAHEDRON,
    ):
        ref = fj.get_reference_element(ct, degree=1)
        assert isinstance(ref, fj.ReferenceElement)
        qr = fj.make_quadrature(ct, ref.default_quadrature_degree())
        assert isinstance(qr, fj.QuadratureRule)

    # All mesh constructors
    m_int = fj.unit_interval(4)
    m_tri = fj.rectangle_tri(3, 3)
    m_stri = fj.unit_square_tri(3, 3)
    m_quad = fj.rectangle_quad(4, 4)
    m_squad = fj.unit_square_quad(4, 4)
    m_tet = fj.box_tet(2, 2, 2)
    m_stet = fj.unit_cube_tet(2, 2, 2)
    m_hex = fj.box_hex(2, 2, 2)
    m_shex = fj.unit_cube_hex(2, 2, 2)
    for m in (m_int, m_tri, m_stri, m_quad, m_squad, m_tet, m_stet, m_hex, m_shex):
        assert isinstance(m, fj.Mesh)

    # FunctionSpace, ElementGeometry, FacetGeometry
    space = fj.FunctionSpace(m_quad, n_components=1)
    assert isinstance(space.geometry, fj.ElementGeometry)
    assert isinstance(space.sparsity_pattern, fj.SparsityPattern)
    fref = fj.get_reference_element(m_quad.cell_type.facet_cell_type, 1)
    fquad = fj.make_quadrature(m_quad.cell_type.facet_cell_type, 2)
    fg = fj_fem.compute_facet_geometry(m_quad.vertices, m_quad.boundary_facets(), fref, fquad)
    assert isinstance(fg, fj.FacetGeometry)

    # Problem.assemble_system, reuse_operator=True, matrix-free operator, solvers & preconditioners
    phys = fj.HeatDiffusion(conductivity=2.0, dim=2)
    bcs = [
        fj.DirichletBC.from_predicate(m_quad, lambda x: x[:, 0] <= 1e-12, value=0.0),
        fj.DirichletBC.from_predicate(m_quad, lambda x: x[:, 0] >= 1.0 - 1e-12, value=10.0),
    ]
    nbc = fj.NeumannBC.nodal(nodes=[0], value=0.0, component=0)
    prob = fj.Problem(space, phys, dirichlet_bcs=bcs, neumann_bcs=[nbc])

    K, rhs = prob.assemble_system()
    assert isinstance(K, fj.CSRMatrix)
    assert rhs.shape == (space.n_dofs,)

    # Reuse operator with AMG
    cfg_amg = fj.SolverConfig(method="cg", preconditioner="amg", rtol=1e-12, atol=1e-14)
    sol1 = prob.solve(cfg_amg, reuse_operator=True)
    sol2 = prob.solve(cfg_amg, reuse_operator=True)
    assert isinstance(sol1.solver_info, fj.LinearSolveInfo)
    np.testing.assert_allclose(np.asarray(sol1.u_flat), np.asarray(sol2.u_flat), rtol=1e-11, atol=1e-12)

    # Matrix-free operator
    sol_mf = prob.solve(
        fj.SolverConfig(method="cg", preconditioner="jacobi", operator="matrix_free", rtol=1e-12, atol=1e-14)
    )
    np.testing.assert_allclose(np.asarray(sol_mf.u_flat), np.asarray(sol1.u_flat), rtol=1e-10, atol=1e-11)

    # Direct, CG, GMRES, Preconditioners
    jac_p = fj.JacobiPreconditioner.from_csr(K)
    cheb_p = fj.ChebyshevPreconditioner.from_csr(K)
    amg_p = fj.SmoothedAggregationAMG.from_csr(K, block_size=1, constrained_mask=prob.compiled_dirichlet.constrained_mask)
    x_dir, _ = fj.solve_direct(K, rhs)
    x_cg, _ = fj.solve_cg(K.matvec, rhs, M=jac_p, rtol=1e-12, atol=1e-14)
    x_gm, _ = fj.solve_gmres(K.matvec, rhs, M=cheb_p, rtol=1e-12, atol=1e-14)
    x_amg, _ = fj.solve_cg(K.matvec, rhs, M=amg_p, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.asarray(x_cg), np.asarray(x_dir), rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(np.asarray(x_gm), np.asarray(x_dir), rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(np.asarray(x_amg), np.asarray(x_dir), rtol=1e-10, atol=1e-11)

    # BlockJacobiPreconditioner on 2-component vector CSR
    sp_vec = fj.FunctionSpace(m_quad, n_components=2)
    prob_vec = fj.Problem(
        sp_vec,
        fj.LinearElasticity(E=100.0, nu=0.3, dim=2),
        dirichlet_bcs=[fj.DirichletBC.on_boundary(m_quad, 0.0)],
    )
    K_vec, _ = prob_vec.assemble_system()
    bj_p = fj.BlockJacobiPreconditioner.from_csr(
        K_vec, block_size=2, constrained_mask=prob_vec.compiled_dirichlet.constrained_mask
    )
    assert bj_p(jnp.ones(sp_vec.n_dofs)).shape == (sp_vec.n_dofs,)

    # LinearSolverConfig, NonlinearSolverConfig, NonlinearSolveInfo, newton_solve
    lcfg = fj.LinearSolverConfig()
    nlcfg = fj.NonlinearSolverConfig(linear=lcfg)
    u_root, nl_info = fj.newton_solve(
        lambda u, p: u**2 - p,
        lambda u, p, rhs, transpose=False: (rhs / (2.0 * u), fj.LinearSolveInfo(1, 0.0, 0.0, True, "direct", "none")),
        jnp.array([1.5], dtype=jnp.float64),
        jnp.array([4.0], dtype=jnp.float64),
        nlcfg,
    )
    assert isinstance(nl_info, fj.NonlinearSolveInfo)
    np.testing.assert_allclose(np.asarray(u_root), np.array([2.0]), rtol=1e-9)

    # PeriodicBC, MultiPointConstraint, ConstraintSystem
    pbc = fj.PeriodicBC.from_matching_boundaries(
        m_quad,
        master_predicate=lambda x: x[:, 1] <= 1e-12,
        slave_predicate=lambda x: x[:, 1] >= 1.0 - 1e-12,
        shift=[0.0, 1.0],
        offset=0.0,
    )
    prob_per = fj.Problem(space, phys, dirichlet_bcs=bcs, constraints=[pbc])
    assert isinstance(prob_per.constraint_system, fj.ConstraintSystem)
    sol_per = prob_per.solve()
    # Exact 1D ramp T(x, y) = 10*x is periodic in y
    assert sol_per.l2_error(lambda x: 10.0 * x[:, 0]) < 1e-11

    # Explicit MultiPointConstraint tying an interior node to average of two neighbors
    mid_nodes = m_quad.locate_vertices(lambda x: (np.abs(x[:, 0] - 0.5) < 1e-12) & (np.abs(x[:, 1] - 0.5) < 1e-12))
    left_n = m_quad.locate_vertices(lambda x: (np.abs(x[:, 0] - 0.25) < 1e-12) & (np.abs(x[:, 1] - 0.5) < 1e-12))
    right_n = m_quad.locate_vertices(lambda x: (np.abs(x[:, 0] - 0.75) < 1e-12) & (np.abs(x[:, 1] - 0.5) < 1e-12))
    mpc = fj.MultiPointConstraint(
        dependent_dof=int(mid_nodes[0]),
        independent_dofs=(int(left_n[0]), int(right_n[0])),
        weights=(0.5, 0.5),
        offset=0.0,
    )
    sol_mpc = fj.Problem(space, phys, dirichlet_bcs=bcs, constraints=[mpc]).solve()
    assert sol_mpc.l2_error(lambda x: 10.0 * x[:, 0]) < 1e-11

    # VTU export & read_mesh round-trip in tmp_path
    vtu_path = tmp_path / "heat_solution.vtu"
    sol1.export_vtu(vtu_path, derived=("heat_flux", "heat_flux_magnitude"), nodal_projection="lumped_l2")
    assert vtu_path.exists()
    m_round = fj.read_mesh(vtu_path)
    assert isinstance(m_round, fj.Mesh)
    assert m_round.n_vertices == m_quad.n_vertices
    assert m_round.n_cells == m_quad.n_cells

    vtu_direct = tmp_path / "mesh_only.vtu"
    fj.write_vtu(vtu_direct, m_quad)
    assert vtu_direct.exists()


# ---------------------------------------------------------------------------
# 4. Integrity & Backend Verification
# ---------------------------------------------------------------------------

def test_cuda_backend_float64_and_zero_forbidden_dependencies():
    """Verify CUDA GPU backend, x64 precision, and zero pre-built FEA libraries in sys.modules."""
    assert jax.default_backend() == "gpu", f"Expected CUDA GPU backend, got {jax.default_backend()!r}"
    assert jax.config.jax_enable_x64 is True

    forbidden_prefixes = (
        "basix",
        "fenics_basix",
        "igl",
        "libigl",
        "jetsci",
        "petsc4py",
        "jaxopt",
        "flax",
        "numba",
        "cupy",
    )
    loaded_forbidden = [
        name
        for name in sys.modules
        if any(name == p or name.startswith(p + ".") for p in forbidden_prefixes)
    ]
    assert not loaded_forbidden, f"Forbidden external modules found in sys.modules: {loaded_forbidden}"
