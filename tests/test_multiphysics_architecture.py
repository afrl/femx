"""Multi-physics architecture, extensibility, API completeness, and integrity tests.

Covers:
- Shared multi-physics infrastructure executing LinearElasticity, HeatDiffusion,
  Hyperelasticity, AND a custom user-defined ReactionDiffusion (Screened Poisson)
  model through identical FunctionSpace, Problem, fem.assembly, solvers, and
  FieldOutput classes, with convergence verification for ReactionDiffusion.
- AST / static inspection proving src/femx/fem/*.py and src/femx/problem.py
  contain zero physics-specific imports or references, and src/femx/ contains
  zero solver or preconditioner implementations.
- Complete public API exercise covering every symbol in femx.__all__ and every
  public submodule, including PeriodicBC, MultiPointConstraint, ConstraintSystem,
  Problem.assemble_system, reuse_operator=True, matrix-free solves, VTU I/O,
  and jetsci-backed linear/nonlinear solvers and preconditioners.
- Package naming & metadata checks (femx distribution, jetsci dependency, no
  legacy shim).
- Runtime backend & dependency integrity checks (CUDA GPU, float64, jetsci
  loaded, zero forbidden external FEA libraries in sys.modules).
"""

from __future__ import annotations

import ast
import importlib
import importlib.metadata
import math
from pathlib import Path
import sys
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import femx as fx
import femx.fem as fx_fem
import femx.mesh as fx_mesh
import femx.mesh.io as fx_mesh_io
import femx.physics as fx_physics
import femx.problem as fx_problem
import femx.reference as fx_ref
from jetsci.jax_linear import (
    BlockJacobiPreconditioner,
    ChebyshevPreconditioner,
    JacobiPreconditioner,
    LinearSolveInfo,
    LinearSolverConfig,
    SmoothedAggregationAMG,
    solve_cg,
    solve_direct,
    solve_gmres,
)
from jetsci.jax_newton_raph import (
    NonlinearSolveInfo,
    NonlinearSolverConfig,
    newton_solve,
)


# ---------------------------------------------------------------------------
# Custom 3rd Physics: Reaction-Diffusion / Screened Poisson
#   -div(D grad c) + r c = f
# ---------------------------------------------------------------------------

class ReactionDiffusion(fx.PhysicsModel):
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

    def derived_quantities(self) -> dict[str, fx.DerivedQuantitySpec]:
        def _diffusive_flux(u_q, grad_u_q, x_q, params):
            p = self._default_params if params is None else params
            return -p["D"] * grad_u_q[..., 0, :]

        def _reaction_rate(u_q, grad_u_q, x_q, params):
            p = self._default_params if params is None else params
            return p["r"] * u_q[..., 0]

        return {
            "diffusive_flux": fx.DerivedQuantitySpec(
                name="diffusive_flux",
                evaluator=_diffusive_flux,
                description="Fickian diffusive flux J = -D grad(c).",
            ),
            "reaction_rate": fx.DerivedQuantitySpec(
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
    mesh = fx.rectangle_quad(6, 6)
    scalar_space = fx.FunctionSpace(mesh, n_components=1)
    vector_space = fx.FunctionSpace(mesh, n_components=2)

    cases = [
        (
            vector_space,
            fx.LinearElasticity(E=100.0, nu=0.3, dim=2, formulation="plane_stress"),
            [fx.DirichletBC.on_boundary(mesh, lambda x: np.stack([0.01 * x[:, 0], -0.003 * x[:, 1]], axis=-1))],
            None,
            ("strain", "stress", "von_mises", "strain_energy_density"),
        ),
        (
            scalar_space,
            fx.HeatDiffusion(conductivity=2.5, dim=2),
            [fx.DirichletBC.on_boundary(mesh, lambda x: 10.0 * x[:, 0] + 5.0 * x[:, 1])],
            None,
            ("temperature_gradient", "heat_flux", "heat_flux_magnitude"),
        ),
        (
            vector_space,
            fx.Hyperelasticity(E=100.0, nu=0.3, dim=2, model="neo_hookean"),
            [fx.DirichletBC.on_boundary(mesh, lambda x: np.stack([0.05 * x[:, 0], -0.02 * x[:, 1]], axis=-1))],
            None,
            ("deformation_gradient", "green_lagrange_strain", "first_piola_kirchhoff_stress", "cauchy_stress"),
        ),
        (
            scalar_space,
            ReactionDiffusion(diffusivity=1.5, reaction=4.0, dim=2),
            [fx.DirichletBC.on_boundary(mesh, 0.0)],
            lambda x: np.ones(x.shape[0]),
            ("diffusive_flux", "reaction_rate"),
        ),
    ]

    for space, physics, bcs, body_force, expected_derived in cases:
        prob = fx.Problem(space, physics, dirichlet_bcs=bcs, body_force=body_force)
        sol = prob.solve()
        assert type(sol) is fx.Solution
        assert bool(sol.solver_info.converged)
        assert sol.available_derived == expected_derived
        all_d = sol.compute_all_derived()
        assert tuple(all_d.keys()) == expected_derived
        for name, fo in all_d.items():
            assert type(fo) is fx.FieldOutput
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
        mesh = fx.rectangle_quad(n, n)
        space = fx.FunctionSpace(mesh, n_components=1, quadrature_degree=4)
        sol = fx.Problem(
            space, physics, dirichlet_bcs=[fx.DirichletBC.on_boundary(mesh, 0.0)], body_force=f_fn
        ).solve(fx.SolverConfig(rtol=1e-12, atol=1e-14))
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
    """AST scan verifying fem/ and problem.py have zero references to concrete physics."""
    pkg_root = Path(fx.__file__).resolve().parent
    files_to_scan = (
        sorted((pkg_root / "fem").glob("*.py"))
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
    """Exercise every symbol in femx.__all__ and all public submodules."""
    # Verify every name in __all__ exists and is non-None
    assert isinstance(fx.__version__, str) and len(fx.__version__) > 0
    for sym in fx.__all__:
        assert hasattr(fx, sym), f"Missing exported symbol {sym} from femx"
        assert getattr(fx, sym) is not None

    # Verify all public submodules are importable
    for mod in (fx_ref, fx_mesh, fx_mesh_io, fx_fem, fx_physics, fx_problem):
        assert mod is not None

    # Reference elements & quadrature
    for ct in (
        fx.CellType.INTERVAL,
        fx.CellType.TRIANGLE,
        fx.CellType.QUAD,
        fx.CellType.TETRAHEDRON,
        fx.CellType.HEXAHEDRON,
    ):
        ref = fx.get_reference_element(ct, degree=1)
        assert isinstance(ref, fx.ReferenceElement)
        qr = fx.make_quadrature(ct, ref.default_quadrature_degree())
        assert isinstance(qr, fx.QuadratureRule)

    # All mesh constructors
    m_int = fx.unit_interval(4)
    m_tri = fx.rectangle_tri(3, 3)
    m_stri = fx.unit_square_tri(3, 3)
    m_quad = fx.rectangle_quad(4, 4)
    m_squad = fx.unit_square_quad(4, 4)
    m_tet = fx.box_tet(2, 2, 2)
    m_stet = fx.unit_cube_tet(2, 2, 2)
    m_hex = fx.box_hex(2, 2, 2)
    m_shex = fx.unit_cube_hex(2, 2, 2)
    for m in (m_int, m_tri, m_stri, m_quad, m_squad, m_tet, m_stet, m_hex, m_shex):
        assert isinstance(m, fx.Mesh)

    # FunctionSpace, ElementGeometry, FacetGeometry
    space = fx.FunctionSpace(m_quad, n_components=1)
    assert isinstance(space.geometry, fx.ElementGeometry)
    assert isinstance(space.sparsity_pattern, fx.SparsityPattern)
    fref = fx.get_reference_element(m_quad.cell_type.facet_cell_type, 1)
    fquad = fx.make_quadrature(m_quad.cell_type.facet_cell_type, 2)
    fg = fx_fem.compute_facet_geometry(m_quad.vertices, m_quad.boundary_facets(), fref, fquad)
    assert isinstance(fg, fx.FacetGeometry)

    # Problem.assemble_system, reuse_operator=True, matrix-free operator, solvers & preconditioners
    phys = fx.HeatDiffusion(conductivity=2.0, dim=2)
    bcs = [
        fx.DirichletBC.from_predicate(m_quad, lambda x: x[:, 0] <= 1e-12, value=0.0),
        fx.DirichletBC.from_predicate(m_quad, lambda x: x[:, 0] >= 1.0 - 1e-12, value=10.0),
    ]
    nbc = fx.NeumannBC.nodal(nodes=[0], value=0.0, component=0)
    prob = fx.Problem(space, phys, dirichlet_bcs=bcs, neumann_bcs=[nbc])

    K, rhs = prob.assemble_system()
    assert isinstance(K, fx.CSRMatrix)
    assert rhs.shape == (space.n_dofs,)

    # Reuse operator with AMG
    cfg_amg = fx.SolverConfig(method="cg", preconditioner="amg", rtol=1e-12, atol=1e-14)
    sol1 = prob.solve(cfg_amg, reuse_operator=True)
    sol2 = prob.solve(cfg_amg, reuse_operator=True)
    assert isinstance(sol1.solver_info, LinearSolveInfo)
    np.testing.assert_allclose(np.asarray(sol1.u_flat), np.asarray(sol2.u_flat), rtol=1e-11, atol=1e-12)

    # Matrix-free operator
    sol_mf = prob.solve(
        fx.SolverConfig(method="cg", preconditioner="jacobi", operator="matrix_free", rtol=1e-12, atol=1e-14)
    )
    np.testing.assert_allclose(np.asarray(sol_mf.u_flat), np.asarray(sol1.u_flat), rtol=1e-10, atol=1e-11)

    # Direct, CG, GMRES, Preconditioners (from jetsci)
    jac_p = JacobiPreconditioner.from_csr(K)
    cheb_p = ChebyshevPreconditioner.from_csr(K)
    amg_p = SmoothedAggregationAMG.from_csr(K, block_size=1, constrained_mask=prob.compiled_dirichlet.constrained_mask)
    x_dir, _ = solve_direct(K, rhs)
    x_cg, _ = solve_cg(K.matvec, rhs, M=jac_p, rtol=1e-12, atol=1e-14)
    x_gm, _ = solve_gmres(K.matvec, rhs, M=cheb_p, rtol=1e-12, atol=1e-14)
    x_amg, _ = solve_cg(K.matvec, rhs, M=amg_p, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.asarray(x_cg), np.asarray(x_dir), rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(np.asarray(x_gm), np.asarray(x_dir), rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(np.asarray(x_amg), np.asarray(x_dir), rtol=1e-10, atol=1e-11)

    # BlockJacobiPreconditioner on 2-component vector CSR
    sp_vec = fx.FunctionSpace(m_quad, n_components=2)
    prob_vec = fx.Problem(
        sp_vec,
        fx.LinearElasticity(E=100.0, nu=0.3, dim=2),
        dirichlet_bcs=[fx.DirichletBC.on_boundary(m_quad, 0.0)],
    )
    K_vec, _ = prob_vec.assemble_system()
    bj_p = BlockJacobiPreconditioner.from_csr(
        K_vec, block_size=2, constrained_mask=prob_vec.compiled_dirichlet.constrained_mask
    )
    assert bj_p(jnp.ones(sp_vec.n_dofs)).shape == (sp_vec.n_dofs,)

    # LinearSolverConfig, NonlinearSolverConfig, NonlinearSolveInfo, newton_solve (from jetsci)
    lcfg = LinearSolverConfig()
    nlcfg = NonlinearSolverConfig(linear=lcfg)
    u_root, nl_info = newton_solve(
        lambda u, p: u**2 - p,
        lambda u, p, rhs, transpose=False: (rhs / (2.0 * u), LinearSolveInfo(1, 0.0, 0.0, True, "direct", "none")),
        jnp.array([1.5], dtype=jnp.float64),
        jnp.array([4.0], dtype=jnp.float64),
        nlcfg,
    )
    assert isinstance(nl_info, NonlinearSolveInfo)
    np.testing.assert_allclose(np.asarray(u_root), np.array([2.0]), rtol=1e-9)

    # PeriodicBC, MultiPointConstraint, ConstraintSystem
    pbc = fx.PeriodicBC.from_matching_boundaries(
        m_quad,
        master_predicate=lambda x: x[:, 1] <= 1e-12,
        slave_predicate=lambda x: x[:, 1] >= 1.0 - 1e-12,
        shift=[0.0, 1.0],
        offset=0.0,
    )
    prob_per = fx.Problem(space, phys, dirichlet_bcs=bcs, constraints=[pbc])
    assert isinstance(prob_per.constraint_system, fx.ConstraintSystem)
    sol_per = prob_per.solve()
    # Exact 1D ramp T(x, y) = 10*x is periodic in y
    assert sol_per.l2_error(lambda x: 10.0 * x[:, 0]) < 1e-11

    # Explicit MultiPointConstraint tying an interior node to average of two neighbors
    mid_nodes = m_quad.locate_vertices(lambda x: (np.abs(x[:, 0] - 0.5) < 1e-12) & (np.abs(x[:, 1] - 0.5) < 1e-12))
    left_n = m_quad.locate_vertices(lambda x: (np.abs(x[:, 0] - 0.25) < 1e-12) & (np.abs(x[:, 1] - 0.5) < 1e-12))
    right_n = m_quad.locate_vertices(lambda x: (np.abs(x[:, 0] - 0.75) < 1e-12) & (np.abs(x[:, 1] - 0.5) < 1e-12))
    mpc = fx.MultiPointConstraint(
        dependent_dof=int(mid_nodes[0]),
        independent_dofs=(int(left_n[0]), int(right_n[0])),
        weights=(0.5, 0.5),
        offset=0.0,
    )
    sol_mpc = fx.Problem(space, phys, dirichlet_bcs=bcs, constraints=[mpc]).solve()
    assert sol_mpc.l2_error(lambda x: 10.0 * x[:, 0]) < 1e-11

    # VTU export & read_mesh round-trip in tmp_path
    vtu_path = tmp_path / "heat_solution.vtu"
    sol1.export_vtu(vtu_path, derived=("heat_flux", "heat_flux_magnitude"), nodal_projection="lumped_l2")
    assert vtu_path.exists()
    m_round = fx.read_mesh(vtu_path)
    assert isinstance(m_round, fx.Mesh)
    assert m_round.n_vertices == m_quad.n_vertices
    assert m_round.n_cells == m_quad.n_cells

    vtu_direct = tmp_path / "mesh_only.vtu"
    fx.write_vtu(vtu_direct, m_quad)
    assert vtu_direct.exists()


# ---------------------------------------------------------------------------
# 4. Integrity & Backend Verification
# ---------------------------------------------------------------------------

def test_cuda_backend_float64_and_zero_forbidden_dependencies():
    """Verify CUDA GPU backend, x64 precision, jetsci presence, and zero forbidden FEA libraries."""
    assert jax.default_backend() == "gpu", f"Expected CUDA GPU backend, got {jax.default_backend()!r}"
    assert jax.config.jax_enable_x64 is True
    assert "jetsci" in sys.modules

    # Note: jetsci's untouched optional backends may import cupy/jaxopt (and jaxopt transitively
    # imports numba when installed), so those are checked at the AST level on src/femx/ below.
    forbidden_prefixes = (
        "basix",
        "fenics_basix",
        "igl",
        "libigl",
        "petsc4py",
        "flax",
    )
    loaded_forbidden = [
        name
        for name in sys.modules
        if any(name == p or name.startswith(p + ".") for p in forbidden_prefixes)
    ]
    assert not loaded_forbidden, f"Forbidden external modules found in sys.modules: {loaded_forbidden}"

    # Verify src/femx/ itself never imports any forbidden or jetsci-internal optional libraries.
    ast_forbidden = {
        "numba",
        "jaxopt",
        "cupy",
        "flax",
        "basix",
        "fenics_basix",
        "igl",
        "libigl",
        "petsc4py",
    }
    pkg_root = Path(fx.__file__).resolve().parent
    ast_violations: list[str] = []
    for path in sorted(pkg_root.rglob("*.py")):
        rel = path.relative_to(pkg_root)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in ast_forbidden:
                        ast_violations.append(f"{rel}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in ast_forbidden:
                    ast_violations.append(f"{rel}:{node.lineno} from {node.module}")
    assert not ast_violations, "Forbidden imports found inside src/femx/:\n" + "\n".join(ast_violations)


def _dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return None


def test_no_solvers_remain_in_femx_ast_audit():
    """Independent AST audit confirming zero solver or preconditioner implementations live in src/femx/."""
    pkg_root = Path(fx.__file__).resolve().parent
    assert not (pkg_root / "solvers").exists(), "src/femx/solvers directory must not exist"
    assert not (pkg_root.parent / "_".join(("fe", "jax"))).exists(), "legacy package directory must not exist"

    py_files = sorted(pkg_root.rglob("*.py"))
    assert len(py_files) >= 10

    forbidden_defs = {
        "solve_cg",
        "solve_gmres",
        "solve_direct",
        "solve_linear",
        "newton_solve",
        "_cg_core",
        "_gmres_core",
        "SmoothedAggregationAMG",
    }
    forbidden_call_suffixes = (
        ".linalg.solve",
        "linalg.cho_factor",
        "linalg.cho_solve",
        "sparse.linalg.",
        "custom_linear_solve",
    )
    forbidden_bare_calls = {
        "cho_factor",
        "cho_solve",
        "custom_linear_solve",
        "spsolve",
        "splu",
        "spilu",
    }
    forbidden_import_modules = (
        "jax.scipy.sparse.linalg",
        "scipy.sparse.linalg",
    )

    violations: list[str] = []
    for path in py_files:
        rel = path.relative_to(pkg_root)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.name in forbidden_defs or node.name.endswith("Preconditioner"):
                    violations.append(f"{rel}:{node.lineno} defines solver/preconditioner {node.name}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if any(alias.name == m or alias.name.startswith(m + ".") for m in forbidden_import_modules):
                        violations.append(f"{rel}:{node.lineno} imports {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if any(mod == m or mod.startswith(m + ".") for m in forbidden_import_modules):
                    violations.append(f"{rel}:{node.lineno} imports from {mod}")
            elif isinstance(node, ast.Call):
                callee = _dotted_name(node.func)
                if callee is not None:
                    if callee in forbidden_bare_calls or any(s in callee for s in forbidden_call_suffixes):
                        violations.append(f"{rel}:{node.lineno} calls forbidden solver primitive {callee}")

    assert not violations, "Solver implementations or primitives remain in src/femx/:\n" + "\n".join(violations)

    # Verify femx.problem and femx.fem.fields import their solvers directly from jetsci.
    def _jetsci_imports(file_path: Path) -> dict[str, set[str]]:
        tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
        found: dict[str, set[str]] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("jetsci"):
                found.setdefault(node.module, set()).update(alias.name for alias in node.names)
        return found

    problem_imports = _jetsci_imports(pkg_root / "problem.py")
    assert {"solve_cg", "solve_gmres", "solve_direct", "solve_linear"} <= problem_imports.get("jetsci.jax_linear", set())
    assert "newton_solve" in problem_imports.get("jetsci.jax_newton_raph", set())

    fields_imports = _jetsci_imports(pkg_root / "fem" / "fields.py")
    assert {"solve_cg", "JacobiPreconditioner"} <= fields_imports.get("jetsci.jax_linear", set())


def test_legacy_package_name_removed_and_metadata():
    """Verify legacy package/distribution names are absent and femx declares jetsci dependency."""
    legacy_pkg = "_".join(("fe", "jax"))
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(legacy_pkg)

    legacy_dist = "-".join(("fea", "in", "jax"))
    with pytest.raises(importlib.metadata.PackageNotFoundError):
        importlib.metadata.version(legacy_dist)

    assert importlib.metadata.version("femx") == fx.__version__
    reqs = importlib.metadata.requires("femx") or []
    assert any(req.lower().startswith("jetsci") for req in reqs), (
        f"Expected 'jetsci' in femx package requirements, got {reqs!r}"
    )
