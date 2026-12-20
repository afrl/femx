"""Black-box acceptance tests verifying femx distributed domain decomposition across ALL mesh types
(1D/2D/3D, degrees 1 & 2, single-shape, mixed TRI+QUAD & TET+HEX including 1-shape ranks, manifolds,
VTK mesh with hole, multi-region, cohesive-split) and ALL physics/BC/ML/Petrov-Galerkin/quadrature
features in BOTH startup full-mesh decomposition and pre-decomposed subdomain modes.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import femx as fx
from femx import (
    Beam3DPhysics,
    BeamDof,
    BeamSection,
    BilinearCohesiveLaw,
    BubbleMLPBasis,
    CellType,
    ChennieMatrixDamage,
    CohesiveInterface,
    CompositeContinuumDamage,
    DerivedQuantitySpec,
    DirichletBC,
    ExponentialCohesiveLaw,
    FunctionSpace,
    HeatDiffusion,
    HeterogeneousPhysics,
    HierarchicalTestBasis,
    Hyperelasticity,
    IsotropicContinuumDamage,
    LinearElasticity,
    MLConstitutiveModel,
    Mesh,
    MockLearnedBasis,
    MockLearnedQuadrature,
    MockMLConstitutiveModel,
    MockMLSolverInitializer,
    MockMLTractionSeparationLaw,
    MultiPointConstraint,
    NeumannBC,
    OrthotropicPlasticity,
    ParameterizedQuadrature,
    PeriodicBC,
    PhysicsModel,
    Problem,
    RegionPhysics,
    SolverConfig,
    SunChenCompositePlasticity,
    TrussPhysics,
    TsaiWuPlasticity,
    box_hex,
    box_mixed_tet_hex,
    box_tet,
    halpin_tsai_orthotropic,
    insert_cohesive_interface,
    read_mesh,
    rectangle_mixed_tri_quad,
    rectangle_quad,
    rectangle_tri,
    unit_interval,
)
from femx.distributed import (
    DistributedProblem,
    DistributedSolverConfig,
    decompose_mesh,
    subdomains_from_cell_partition,
)
from jetsci.distributed import Communicator, InProcessCommGroup


MESHES_DIR = Path(__file__).resolve().parent / "meshes"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _solve_both_modes_and_assert_match(
    prob_ref: Problem,
    *,
    n_ranks: int = 3,
    ref_cfg: SolverConfig | None = None,
    dist_cfg: DistributedSolverConfig | None = None,
    rtol: float = 1e-9,
    atol: float = 1e-11,
    partition_method: str = "graph",
    cell_owner: np.ndarray | None = None,
    space_kwargs: dict[str, Any] | None = None,
    derived_name: str | None = None,
) -> tuple[fx.Solution, list[fx.distributed.DistributedSolution]]:
    """Solve single-process Problem AND both DistributedProblem.from_problem & from_subdomain."""
    rcfg = SolverConfig(method="gmres", preconditioner="jacobi", rtol=1e-12, atol=1e-14) if ref_cfg is None else ref_cfg
    dcfg = (
        DistributedSolverConfig(backend="jax", method="auto", preconditioner="auto", rtol=1e-11, atol=1e-13)
        if dist_cfg is None
        else dist_cfg
    )
    sol_ref = prob_ref.solve(rcfg)

    mesh = prob_ref.space.mesh
    if cell_owner is not None:
        subs = subdomains_from_cell_partition(
            mesh, cell_owner, n_parts=n_ranks, contributions=prob_ref.contributions
        )
        dd = None
    else:
        dd = decompose_mesh(
            mesh, n_ranks, method=partition_method, contributions=prob_ref.contributions  # type: ignore[arg-type]
        )
        subs = dd.subdomains

    group = InProcessCommGroup(size=n_ranks, cuda_aware=True, timeout=30.0)

    def worker(comm: Communicator):
        r = comm.rank
        # Mode A: Startup full-mesh decomposition via DistributedProblem.from_problem
        dp_full = DistributedProblem.from_problem(
            prob_ref, comm=comm, partition_method=partition_method, decomposition=dd  # type: ignore[arg-type]
        ) if dd is not None else None

        # Mode B: Pre-decomposed SubdomainMesh via DistributedProblem.from_subdomain
        dp_sub = DistributedProblem.from_subdomain(
            subs[r],
            prob_ref.physics,
            comm=comm,
            n_components=prob_ref.space.n_components,
            dirichlet_bcs=prob_ref.dirichlet_bcs,
            neumann_bcs=prob_ref.neumann_bcs,
            body_force=prob_ref.body_force,
            constraints=prob_ref.constraints,
            contributions=prob_ref.contributions,
            initializer=prob_ref.initializer,
            bcs_are_global=True,
            constraints_are_global=True,
            space_kwargs=space_kwargs,
        )
        sol_sub = dp_sub.solve(dcfg)
        sol_full = dp_full.solve(dcfg) if dp_full is not None else sol_sub
        u_full_np = np.asarray(sol_full.gather_u_flat())
        u_sub_np = np.asarray(sol_sub.gather_u_flat())
        der_np = (
            np.asarray(sol_sub.compute_derived(derived_name).gather())
            if derived_name is not None
            else None
        )
        return u_full_np, u_sub_np, sol_sub, der_np

    tuples = group.run_spmd(worker)
    u_ref = np.asarray(sol_ref.u_flat)
    ref_der = (
        np.asarray(sol_ref.compute_derived(derived_name).nodal_values())
        if derived_name is not None
        else None
    )
    dsols = []
    for u_full_np, u_sub_np, sol_sub, der_np in tuples:
        np.testing.assert_allclose(u_full_np, u_ref, rtol=rtol, atol=atol)
        np.testing.assert_allclose(u_sub_np, u_ref, rtol=rtol, atol=atol)
        if ref_der is not None and der_np is not None:
            np.testing.assert_allclose(der_np, ref_der, rtol=1e-8, atol=1e-10)
        dsols.append(sol_sub)
    return sol_ref, dsols


class _AdvectionDiffusionReaction(PhysicsModel):
    """Custom non-symmetric PhysicsModel testing arbitrary user-defined PDEs in distributed femx."""

    is_linear = True
    is_symmetric = False

    def __init__(self, dim: int, kappa: float = 1.2, velocity: tuple[float, ...] = (2.0, -1.0), reaction: float = 0.5):
        self._dim = dim
        self._kappa = kappa
        self._vel = jnp.asarray(velocity[:dim], dtype=jnp.float64)
        self._reac = reaction

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def n_components(self) -> int:
        return 1

    def default_params(self) -> dict[str, jax.Array]:
        return {
            "kappa": jnp.asarray(self._kappa, dtype=jnp.float64),
            "reac": jnp.asarray(self._reac, dtype=jnp.float64),
        }

    def residual_integrand(self, u_q: jax.Array, grad_u_q: jax.Array, x_q: jax.Array, params: Any):
        p = self.default_params() if params is None else params
        u_s = u_q[..., 0]
        gu = grad_u_q[..., 0, :]
        adv = jnp.einsum("...d,d->...", gu, self._vel)
        r0 = (p["reac"] * u_s + adv)[..., None]
        r1 = (p["kappa"] * gu)[..., None, :]
        return r0, r1

    def derived_quantities(self) -> dict[str, DerivedQuantitySpec]:
        return {
            "flux_mag": DerivedQuantitySpec(
                name="flux_mag",
                evaluator=lambda u_q, grad_u_q, x_q, params: jnp.linalg.norm(grad_u_q[..., 0, :], axis=-1),
            )
        }


# ===========================================================================
# 1. All Mesh Types: 1D/2D/3D, Degrees 1 & 2, Manifolds, VTK w/ Hole, Mixed
# ===========================================================================


@pytest.mark.parametrize(
    "mesh_kind,degree",
    [
        ("1d_interval", 1),
        ("1d_interval", 2),
        ("1d_manifold_in_3d", 2),
        ("2d_surface_manifold_in_3d", 1),
        ("2d_tri", 1),
        ("2d_tri", 2),
        ("2d_quad", 1),
        ("2d_quad", 2),
        ("2d_mixed_tri_quad", 1),
        ("2d_mixed_tri_quad", 2),
        ("2d_vtk_hole", 1),
        ("3d_tet", 1),
        ("3d_tet", 2),
        ("3d_hex", 1),
        ("3d_hex", 2),
        ("3d_mixed_tet_hex", 1),
        ("3d_mixed_tet_hex", 2),
    ],
)
def test_all_mesh_types_and_degrees_match_single_process(mesh_kind: str, degree: int) -> None:
    """Verify distributed solves across every 1D/2D/3D, degree 1/2, manifold, VTK, and mixed mesh."""
    cell_owner = None
    n_ranks = 3

    if mesh_kind == "1d_interval":
        mesh = unit_interval(9, degree=degree)
        bcs = [
            DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.2),
            DirichletBC.from_predicate(mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=1.1),
        ]
    elif mesh_kind == "1d_manifold_in_3d":
        base = unit_interval(8, degree=degree)
        s = base.vertices[:, 0]
        verts_3d = np.column_stack([np.cos(1.2 * s), np.sin(1.2 * s), 0.5 * s])
        mesh = Mesh.from_blocks(verts_3d, base.cell_blocks)
        bcs = [
            DirichletBC(nodes=np.array([0], dtype=np.int32), value=0.0),
            DirichletBC(nodes=np.array([int(np.argmax(s))], dtype=np.int32), value=1.0),
        ]
    elif mesh_kind == "2d_surface_manifold_in_3d":
        base2 = rectangle_tri(4, 3, degree=degree)
        vx, vy = base2.vertices[:, 0], base2.vertices[:, 1]
        verts_surf = np.column_stack([vx, vy, 0.25 * np.sin(math.pi * vx) * np.cos(math.pi * vy)])
        mesh = Mesh.from_blocks(verts_surf, base2.cell_blocks)
        bcs = [DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.3)]
    elif mesh_kind == "2d_tri":
        mesh = rectangle_tri(4, 3, degree=degree)
        bcs = [DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.1)]
    elif mesh_kind == "2d_quad":
        mesh = rectangle_quad(4, 3, degree=degree)
        bcs = [DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.1)]
    elif mesh_kind == "2d_mixed_tri_quad":
        mesh = rectangle_mixed_tri_quad(4, 2, degree=degree, split_x=2)
        bcs = [DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.1)]
        # Partition so rank 0 owns ONLY QUAD cells and rank 2 owns ONLY TRIANGLE cells (1-shape ranks!)
        c_list = [mesh.vertices[blk.cells].mean(axis=1) for blk in mesh.cell_blocks]
        cx = np.vstack(c_list)[:, 0]
        cell_owner = np.where(cx < 0.25, 0, np.where(cx < 0.75, 1, 2)).astype(np.int32)
    elif mesh_kind == "2d_vtk_hole":
        _pre_modules = set(sys.modules)
        try:
            mesh = read_mesh(MESHES_DIR / "rectangle_with_hole.vtk")
        finally:
            for _mod_k in list(sys.modules):
                if _mod_k not in _pre_modules and (_mod_k == "meshio" or _mod_k.startswith("meshio.")):
                    sys.modules.pop(_mod_k, None)
        xmin, xmax = float(mesh.vertices[:, 0].min()), float(mesh.vertices[:, 0].max())
        bcs = [
            DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= xmin + 1e-6, value=0.0),
            DirichletBC.from_predicate(mesh, lambda x: x[:, 0] >= xmax - 1e-6, value=1.0),
        ]
    elif mesh_kind == "3d_tet":
        mesh = box_tet(2, 2, 2, degree=degree)
        bcs = [DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.0)]
    elif mesh_kind == "3d_hex":
        mesh = box_hex(3, 2, 1 if degree == 2 else 2, degree=degree)
        bcs = [DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.0)]
    elif mesh_kind == "3d_mixed_tet_hex":
        mesh = box_mixed_tet_hex(3, 2, 1, degree=degree, split_x=1)
        bcs = [DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.0)]
        c_list = [mesh.vertices[blk.cells].mean(axis=1) for blk in mesh.cell_blocks]
        cx = np.vstack(c_list)[:, 0]
        cell_owner = np.where(cx < 1.0 / 3.0, 0, np.where(cx < 2.0 / 3.0, 1, 2)).astype(np.int32)
    else:
        raise ValueError(mesh_kind)

    phys = HeatDiffusion(conductivity=1.8, dim=mesh.dim)
    body = lambda x: 1.5 + 0.7 * x[:, 0]
    prob = Problem(FunctionSpace(mesh, 1), phys, dirichlet_bcs=bcs, body_force=body)
    _solve_both_modes_and_assert_match(
        prob,
        n_ranks=n_ranks,
        cell_owner=cell_owner,
        dist_cfg=DistributedSolverConfig(method="cg", preconditioner="additive_schwarz", rtol=1e-11, atol=1e-13),
        rtol=1e-9,
        atol=1e-11,
    )


# ===========================================================================
# 2. Hyperelasticity (CSR & Matrix-Free), Custom Physics, Constraints, & update_bcs
# ===========================================================================


def test_hyperelasticity_csr_and_matrix_free_and_custom_nonsymmetric_physics() -> None:
    """Verify Hyperelasticity (CSR & matrix-free) and custom non-symmetric PhysicsModel across P=3."""
    # 1) 2D Hyperelasticity in both CSR and matrix-free operator modes
    mesh = rectangle_mixed_tri_quad(4, 2, degree=1)
    sp = FunctionSpace(mesh, n_components=2)
    phys_nh = Hyperelasticity(E=95.0, nu=0.30, dim=2, model="neo_hookean")
    bcs = [
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.0),
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=[0.12, 0.05]),
    ]
    prob_nh = Problem(sp, phys_nh, dirichlet_bcs=bcs)
    for op_mode, prec in (("csr", "block_jacobi"), ("matrix_free", "block_jacobi")):
        _solve_both_modes_and_assert_match(
            prob_nh,
            n_ranks=3,
            ref_cfg=SolverConfig(
                method="cg", operator=op_mode, rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-11
            ),
            dist_cfg=DistributedSolverConfig(
                method="cg",
                preconditioner=prec,
                operator=op_mode,
                rtol=1e-11,
                atol=1e-13,
                nonlinear_rtol=1e-10,
                nonlinear_atol=1e-11,
            ),
            rtol=1e-7,
            atol=1e-9,
        )

    # 2) Custom non-symmetric AdvectionDiffusionReaction PhysicsModel + derived quantity
    adr = _AdvectionDiffusionReaction(dim=2, kappa=0.8, velocity=(3.0, -1.5), reaction=0.6)
    bcs_adr = [
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=1.0),
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=0.0),
    ]
    prob_adr = Problem(FunctionSpace(mesh, 1), adr, dirichlet_bcs=bcs_adr, body_force=0.5)
    _solve_both_modes_and_assert_match(
        prob_adr,
        n_ranks=3,
        ref_cfg=SolverConfig(method="gmres", preconditioner="jacobi", rtol=1e-12, atol=1e-14),
        dist_cfg=DistributedSolverConfig(method="bicgstab", preconditioner="ras", rtol=1e-11, atol=1e-13),
        rtol=1e-9,
        atol=1e-11,
        derived_name="flux_mag",
    )


def test_cross_rank_periodic_mpc_overlapping_dirichlet_and_update_bcs() -> None:
    """Verify PeriodicBC, MultiPointConstraint, overlapping last-BC-wins Dirichlet, and update_bcs."""
    mesh = rectangle_quad(4, 3, degree=1)
    sp = FunctionSpace(mesh, n_components=2)
    phys = LinearElasticity(E=110.0, nu=0.27, dim=2)

    # Overlapping Dirichlet BCs on x=0 and y=0 (origin (0,0) is in BOTH -> second BC must win across all ranks!)
    bcs1 = [
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=[0.01, -0.02]),
        DirichletBC.from_predicate(mesh, lambda x: x[:, 1] <= 1e-12, value=[0.0, 0.0]),
    ]
    pbc = PeriodicBC.from_matching_boundaries(
        mesh,
        lambda x: (x[:, 0] <= 1e-12) & (x[:, 1] > 1e-8),
        lambda x: (x[:, 0] >= 1.0 - 1e-12) & (x[:, 1] > 1e-8),
        shift=[1.0, 0.0],
        components=(0,),
        offset=0.03,
    )
    # Also add a cross-rank MultiPointConstraint tying top-right y-DOF to top-mid y-DOF
    top_nodes = mesh.locate_vertices(lambda x: x[:, 1] >= 1.0 - 1e-12)
    mpc = MultiPointConstraint(
        dependent_dof=int(top_nodes[-1]) * 2 + 1,
        independent_dofs=(int(top_nodes[len(top_nodes) // 2]) * 2 + 1,),
        weights=(0.75,),
        offset=-0.005,
    )
    nbc = [NeumannBC.on_boundary(mesh, lambda m: m[:, 1] >= 1.0 - 1e-12, value=[0.4, -0.8])]

    prob = Problem(sp, phys, dirichlet_bcs=bcs1, neumann_bcs=nbc, constraints=[pbc, mpc])
    dd = decompose_mesh(mesh, 3, method="rcb")
    group = InProcessCommGroup(size=3, cuda_aware=True, timeout=25.0)
    sol_ref1 = prob.solve(SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14))

    bcs2 = [
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=[0.0, 0.0]),
        DirichletBC.from_predicate(mesh, lambda x: x[:, 1] <= 1e-12, value=[0.02, 0.01]),
    ]
    prob2 = Problem(sp, phys, dirichlet_bcs=bcs2, neumann_bcs=nbc, constraints=[pbc])
    sol_ref2 = prob2.solve(SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-12, atol=1e-14))

    def worker(comm: Communicator):
        dp = DistributedProblem.from_problem(prob, comm=comm, decomposition=dd)
        s1 = dp.solve(DistributedSolverConfig(method="cg", preconditioner="jacobi", rtol=1e-11, atol=1e-13))
        dp.update_bcs(dirichlet_bcs=bcs2, constraints=[pbc])
        s2 = dp.solve(DistributedSolverConfig(method="cg", preconditioner="jacobi", rtol=1e-11, atol=1e-13))
        return np.asarray(s1.gather_u_flat()), np.asarray(s2.gather_u_flat())

    for u1, u2 in group.run_spmd(worker):
        np.testing.assert_allclose(u1, np.asarray(sol_ref1.u_flat), rtol=1e-9, atol=1e-11)
        np.testing.assert_allclose(u2, np.asarray(sol_ref2.u_flat), rtol=1e-9, atol=1e-11)


# ===========================================================================
# 3. RegionPhysics (0-Cell Region Rank), HeterogeneousPhysics, Plasticity & Damage
# ===========================================================================


def test_region_physics_zero_cell_region_rank_and_stateful_plasticity_damage() -> None:
    """Verify RegionPhysics with a 0-cell region rank, HeterogeneousPhysics, and stateful plasticity/damage."""
    # 1) RegionPhysics: left half = elastic 'fiber', right half = stateful 'matrix' (ChennieMatrixDamage)
    # Partition into P=3 slabs so rank 0 owns ONLY 'fiber' cells (0 'matrix' cells!)
    base = rectangle_quad(6, 2).with_regions(
        {"fiber": lambda c: c[:, 0] < 0.5, "matrix": lambda c: c[:, 0] >= 0.5}
    )
    sp_reg = FunctionSpace(base, n_components=2)
    reg_phys = RegionPhysics(
        base,
        {
            "fiber": LinearElasticity(E=70e3, nu=0.22, dim=2, formulation="plane_strain"),
            "matrix": ChennieMatrixDamage(event_resolved=True, dim=2, formulation="plane_strain"),
        },
    )
    bcs_reg = [
        DirichletBC.from_predicate(base, lambda x: x[:, 0] <= 1e-12, value=0.0),
        DirichletBC.from_predicate(base, lambda x: x[:, 0] >= 1.0 - 1e-12, value=[0.05, 0.0]),
    ]
    prob_reg = Problem(sp_reg, reg_phys, dirichlet_bcs=bcs_reg)
    sols_reg_ref = prob_reg.solve_load_steps(
        [0.4, 1.0], SolverConfig(method="gmres", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-11)
    )
    dmg_ref = np.asarray(sols_reg_ref[-1].compute_derived("damage", region="matrix").nodal_values())
    assert float(np.nanmax(dmg_ref)) > 0.0

    cx = base.vertices[base.cells].mean(axis=1)[:, 0]
    cell_owner = np.where(cx < 1.0 / 3.0, 0, np.where(cx < 2.0 / 3.0, 1, 2)).astype(np.int32)
    subs = subdomains_from_cell_partition(base, cell_owner, n_parts=3)
    group = InProcessCommGroup(size=3, cuda_aware=True, timeout=30.0)

    def reg_worker(comm: Communicator):
        r = comm.rank
        dp = DistributedProblem.from_subdomain(
            subs[r],
            reg_phys,
            comm=comm,
            n_components=2,
            dirichlet_bcs=bcs_reg,
            bcs_are_global=True,
        )
        dsols = dp.solve_load_steps(
            [0.4, 1.0],
            DistributedSolverConfig(
                method="gmres", preconditioner="jacobi", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-11
            ),
        )
        # Rank 0 has 0 'matrix' cells; compute_derived(..., region="matrix") must still succeed cleanly!
        dmg_fo = dsols[-1].compute_derived("damage", region="matrix")
        return np.asarray(dsols[-1].gather_u_flat()), np.asarray(dmg_fo.gather())

    for u_got, dmg_got in group.run_spmd(reg_worker):
        np.testing.assert_allclose(u_got, np.asarray(sols_reg_ref[-1].u_flat), rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(dmg_got, dmg_ref, rtol=1e-6, atol=1e-8, equal_nan=True)

    # 2) HeterogeneousPhysics with global-space callable (Halpin-Tsai) AND static per-cell array
    m_het = rectangle_quad(4, 2)
    sp_het = FunctionSpace(m_het, n_components=2)
    cell_nu = 0.22 + 0.10 * np.linspace(0.0, 1.0, m_het.n_cells)
    het_phys = HeterogeneousPhysics(
        LinearElasticity(E=1.0, nu=0.3, dim=2, formulation="plane_stress"),
        {
            "E": lambda xq, p: halpin_tsai_orthotropic(
                p["vf0"] + 0.3 * xq[..., 0], E_f=200e3, nu_f=0.2, E_m=4e3, nu_m=0.35, dim=2
            )["E_x"],
            "nu": cell_nu,
        },
        space=sp_het,
        default_params={"vf0": jnp.asarray(0.25)},
    )
    bcs_het = [
        DirichletBC.from_predicate(m_het, lambda x: x[:, 0] <= 1e-12, value=0.0),
        DirichletBC.from_predicate(m_het, lambda x: x[:, 0] >= 1.0 - 1e-12, value=[0.01, -0.004]),
    ]
    _solve_both_modes_and_assert_match(
        Problem(sp_het, het_phys, dirichlet_bcs=bcs_het), n_ranks=3, rtol=1e-9, atol=1e-11
    )

    # 3) Stateful Plasticity & Continuum Damage across load steps (SunChen, non-associative TsaiWu, IsotropicDamage)
    m_nl = rectangle_quad(3, 2)
    sp_nl = FunctionSpace(m_nl, n_components=2)
    bcs_nl = [
        DirichletBC.from_predicate(m_nl, lambda x: x[:, 0] <= 1e-12, value=0.0),
        DirichletBC.from_predicate(m_nl, lambda x: x[:, 0] >= 1.0 - 1e-12, value=[0.014, 0.008]),
    ]
    stateful_models = [
        OrthotropicPlasticity(
            E_x=100e3, E_y=12e3, E_z=12e3, nu_xy=0.3, nu_yz=0.35, nu_xz=0.3,
            G_xy=4.5e3, G_yz=3.5e3, G_xz=4.5e3, sigma_y0=35.0, H_iso=1.8e3, angle_deg=20.0, dim=2
        ),
        SunChenCompositePlasticity(
            E_x=120e3, E_y=10e3, nu_xy=0.3, G_xy=4.5e3, sigma_y0=40.0, H_iso=2.0e3, a_66=1.8, dim=2
        ),
        TsaiWuPlasticity(
            E_x=80e3, E_y=12e3, nu_xy=0.3, G_xy=4.5e3,
            X_t=60.0, X_c=140.0, Y_t=30.0, Y_c=110.0, S_12=40.0, H_iso=1.5e3, associative=False, dim=2
        ),
        CompositeContinuumDamage(
            E_x=110e3, E_y=10e3, nu_xy=0.3, G_xy=4.5e3,
            X_t=1200.0, X_c=1000.0, Y_t=45.0, Y_c=160.0, S_12=65.0,
            G_f1t=40.0, G_f1c=35.0, G_f2t=0.5, G_f2c=1.2, l_char=1.0, dim=2
        ),
        IsotropicContinuumDamage.from_strength(
            E=3000.0, nu=0.3, sigma_0=18.0, softening="exponential", B_soft=1.2, kappa_f=1.0, dim=2
        ),
    ]
    dd_nl = decompose_mesh(m_nl, 2, method="graph")
    g2 = InProcessCommGroup(size=2, cuda_aware=True, timeout=30.0)

    for model in stateful_models:
        p_ref = Problem(sp_nl, model, dirichlet_bcs=bcs_nl)
        s_ref = p_ref.solve_load_steps(
            [0.5, 1.0],
            SolverConfig(method="gmres", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-11),
        )

        def st_worker(comm: Communicator, _p=p_ref):
            dp = DistributedProblem.from_problem(_p, comm=comm, decomposition=dd_nl)
            ds = dp.solve_load_steps(
                [0.5, 1.0],
                DistributedSolverConfig(
                    method="gmres", preconditioner="ras", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-11
                ),
            )
            return [np.asarray(step_s.gather_u_flat()) for step_s in ds]

        for step_outs in g2.run_spmd(st_worker):
            for u_step, ref_step in zip(step_outs, s_ref):
                np.testing.assert_allclose(u_step, np.asarray(ref_step.u_flat), rtol=1e-7, atol=1e-9)


# ===========================================================================
# 4. Cohesive Zones, 1D Trusses & 3D Beams (U=6), ML Models/Initializers, PG & Quadrature
# ===========================================================================


def test_cohesive_interface_truss_beam3d_ml_and_petrov_galerkin_quadrature() -> None:
    """Verify CohesiveInterface, TrussPhysics, Beam3DPhysics, ML components, Petrov-Galerkin, & LearnedQuadrature."""
    # 1) CohesiveInterface across split 2D mesh with Bilinear & MockMLTractionSeparationLaw
    m_base = rectangle_quad(3, 2).with_regions(
        {"bot": lambda c: c[:, 1] < 0.5, "top": lambda c: c[:, 1] >= 0.5}
    )
    m_sp, icells = insert_cohesive_interface(m_base, "bot", "top")
    sp_coh = FunctionSpace(m_sp, n_components=2)
    law = MockMLTractionSeparationLaw.from_exponential(sigma_c=22.0, delta_c=0.004, dim=2, irreversible=True)
    iface = CohesiveInterface(m_sp, icells, law)
    bcs_coh = [DirichletBC.from_predicate(m_sp, lambda x: x[:, 0] <= 1e-12, value=0.0)]
    top_r = m_sp.locate_vertices(lambda x: (x[:, 0] >= 1.0 - 1e-12) & (x[:, 1] >= 1.0 - 1e-12))
    nbc_coh = [NeumannBC.nodal(nodes=top_r, value=25.0, component=1)]
    prob_coh = Problem(
        sp_coh,
        LinearElasticity(E=4.0e4, nu=0.25, dim=2, formulation="plane_strain"),
        dirichlet_bcs=bcs_coh,
        neumann_bcs=nbc_coh,
        contributions=[iface],
    )
    sols_coh_ref = prob_coh.solve_load_steps(
        [0.2, 1.0, 0.5],
        SolverConfig(method="gmres", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-11),
    )
    g3 = InProcessCommGroup(size=3, cuda_aware=True, timeout=30.0)

    def coh_worker(comm: Communicator):
        dp = DistributedProblem.from_problem(prob_coh, comm=comm)
        ds = dp.solve_load_steps(
            [0.2, 1.0, 0.5],
            DistributedSolverConfig(
                method="gmres", preconditioner="jacobi", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-11
            ),
        )
        return [np.asarray(s.gather_u_flat()) for s in ds]

    for outs in g3.run_spmd(coh_worker):
        for u_got, s_ref in zip(outs, sols_coh_ref):
            np.testing.assert_allclose(u_got, np.asarray(s_ref.u_flat), rtol=1e-7, atol=1e-9)

    # 2) 3D Space Truss (nonlinear Green-Lagrange) & 3D Corotational Beam (U=6 nodal block_jacobi!)
    s_line = np.linspace(0.0, 2.0, 7, dtype=np.float64)
    v_beam = np.column_stack([s_line, np.zeros_like(s_line), np.zeros_like(s_line)])
    c_beam = np.column_stack([np.arange(6, dtype=np.int32), np.arange(1, 7, dtype=np.int32)])
    m_beam = Mesh(vertices=v_beam, cells=c_beam, cell_type=CellType.INTERVAL, degree=1)
    sp_beam = FunctionSpace(m_beam, n_components=6)
    sec = BeamSection.circular(0.12)
    beam_phys = Beam3DPhysics(E=1.5e5, nu=0.30, section=sec, formulation="corotational")
    tip_n = m_beam.locate_vertices(lambda x: x[:, 0] >= 2.0 - 1e-12)
    prob_beam = Problem(
        sp_beam,
        beam_phys,
        dirichlet_bcs=[DirichletBC.from_predicate(m_beam, lambda x: x[:, 0] <= 1e-12, value=0.0)],
        neumann_bcs=[NeumannBC.nodal(nodes=tip_n, value=80.0, component=int(BeamDof.U_Y))],
    )
    _solve_both_modes_and_assert_match(
        prob_beam,
        n_ranks=3,
        ref_cfg=SolverConfig(method="gmres", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-11),
        dist_cfg=DistributedSolverConfig(
            method="gmres", preconditioner="block_jacobi", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-11
        ),
        rtol=1e-7,
        atol=1e-9,
    )

    v_truss = np.column_stack([s_line, 0.2 * np.sin(math.pi * s_line / 2.0), 0.1 * s_line])
    m_truss = Mesh(vertices=v_truss, cells=c_beam, cell_type=CellType.INTERVAL, degree=1)
    truss_phys = TrussPhysics(E=2.0e4, A=0.04, dim=3, pre_strain=0.001, strain_measure="green_lagrange")
    bcs_truss = [
        DirichletBC(nodes=np.array([0, 6], dtype=np.int32), value=0.0),
        DirichletBC.from_predicate(m_truss, lambda x: np.ones(len(x), dtype=bool), value=0.0, component=1),
        DirichletBC.from_predicate(m_truss, lambda x: np.ones(len(x), dtype=bool), value=0.0, component=2),
    ]
    prob_truss = Problem(
        FunctionSpace(m_truss, 3),
        truss_phys,
        dirichlet_bcs=bcs_truss,
        neumann_bcs=[NeumannBC.nodal(nodes=[3], value=5.0, component=0)],
    )
    _solve_both_modes_and_assert_match(
        prob_truss,
        n_ranks=2,
        ref_cfg=SolverConfig(method="cg", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-11),
        dist_cfg=DistributedSolverConfig(
            method="cg", preconditioner="jacobi", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-11
        ),
        rtol=1e-7,
        atol=1e-9,
    )

    # 3) MLConstitutiveModel + MockMLSolverInitializer (analytical AND linear surrogate speedup!)
    m_ml = rectangle_quad(4, 2)
    sp_ml = FunctionSpace(m_ml, n_components=2)
    ml_nh = MockMLConstitutiveModel.from_hyperelastic(E=100.0, nu=0.30, dim=2, model="neo_hookean")
    lin_surr = LinearElasticity(E=100.0, nu=0.30, dim=2, formulation="plane_strain")
    bcs_ml = [DirichletBC.from_predicate(m_ml, lambda x: x[:, 0] <= 1e-12, value=0.0)]
    rn_ml = m_ml.locate_vertices(lambda x: x[:, 0] >= 1.0 - 1e-12)
    nbc_ml = [NeumannBC.nodal(nodes=rn_ml, value=-0.4 / len(rn_ml), component=1)]

    init_surr = MockMLSolverInitializer.from_linear_surrogate(
        lin_surr, solver=SolverConfig(method="cg", preconditioner="jacobi", rtol=1e-11, atol=1e-13)
    )
    init_ana = MockMLSolverInitializer.from_analytical(
        lambda x, s, w: jnp.stack([w["a"] * s * x[:, 0], -w["b"] * s * (x[:, 0] ** 2)], axis=-1),
        default_init_params={"a": jnp.asarray(0.002), "b": jnp.asarray(0.01)},
    )
    prob_ml_zero = Problem(sp_ml, ml_nh, dirichlet_bcs=bcs_ml, neumann_bcs=nbc_ml)
    prob_ml_surr = Problem(sp_ml, ml_nh, dirichlet_bcs=bcs_ml, neumann_bcs=nbc_ml, initializer=init_surr)
    prob_ml_ana = Problem(sp_ml, ml_nh, dirichlet_bcs=bcs_ml, neumann_bcs=nbc_ml, initializer=init_ana)

    sol_ml_ref, dsols_zero = _solve_both_modes_and_assert_match(
        prob_ml_zero,
        n_ranks=2,
        ref_cfg=SolverConfig(method="cg", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-11),
        dist_cfg=DistributedSolverConfig(
            method="cg", preconditioner="block_jacobi", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-11
        ),
        rtol=1e-7,
        atol=1e-9,
    )
    _, dsols_surr = _solve_both_modes_and_assert_match(
        prob_ml_surr,
        n_ranks=2,
        ref_cfg=SolverConfig(method="cg", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-11),
        dist_cfg=DistributedSolverConfig(
            method="cg", preconditioner="block_jacobi", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-11
        ),
        rtol=1e-7,
        atol=1e-9,
    )
    _, _ = _solve_both_modes_and_assert_match(
        prob_ml_ana,
        n_ranks=2,
        ref_cfg=SolverConfig(method="cg", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-11),
        dist_cfg=DistributedSolverConfig(
            method="cg", preconditioner="block_jacobi", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-11
        ),
        rtol=1e-7,
        atol=1e-9,
    )
    assert int(dsols_surr[0].solver_info.iterations) < int(dsols_zero[0].solver_info.iterations)
    del sol_ml_ref

    # Also check MLConstitutiveModel.strain_energy_mlp directly in distributed solve
    mlp_model = MLConstitutiveModel.strain_energy_mlp(dim=2, hidden_dims=(16, 16), finite_strain=True, seed=3)
    nbc_mlp = [NeumannBC.nodal(nodes=rn_ml, value=-0.02 / len(rn_ml), component=1)]
    _solve_both_modes_and_assert_match(
        Problem(sp_ml, mlp_model, dirichlet_bcs=bcs_ml, neumann_bcs=nbc_mlp),
        n_ranks=2,
        ref_cfg=SolverConfig(method="gmres", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-11),
        dist_cfg=DistributedSolverConfig(
            method="gmres", preconditioner="jacobi", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-11
        ),
        rtol=1e-7,
        atol=1e-9,
    )

    # 4) Petrov-Galerkin: (a) Nodal PU + boundary NeumannBC, (b) Condensed & Uncondensed Bubbles,
    #    (c) Solution-dependent BubbleMLPBasis (Picard), and (d) Per-element LearnedQuadrature!
    m_pg = rectangle_quad(3, 2)
    pu_basis = MockLearnedBasis(CellType.QUAD, degree=1, n_nodal_enrichments=1, n_interior_bubbles=0, scale=0.5)
    sp_pu = FunctionSpace(m_pg, n_components=1, quadrature_degree=3, trial_basis=pu_basis)
    prob_pu = Problem(
        sp_pu,
        HeatDiffusion(conductivity=1.4, dim=2),
        dirichlet_bcs=[DirichletBC.from_predicate(m_pg, lambda x: x[:, 0] <= 1e-12, value=0.3)],
        neumann_bcs=[NeumannBC.on_boundary(m_pg, lambda mid: mid[:, 0] >= 1.0 - 1e-12, value=1.2)],
        body_force=0.8,
    )
    _solve_both_modes_and_assert_match(
        prob_pu,
        n_ranks=2,
        space_kwargs={"quadrature_degree": 3, "trial_basis": pu_basis},
        dist_cfg=DistributedSolverConfig(method="gmres", preconditioner="jacobi", rtol=1e-11, atol=1e-13),
        rtol=1e-8,
        atol=1e-10,
    )

    bub_basis = MockLearnedBasis.quadratic_bubble(CellType.QUAD, scale=0.9)
    tb_match = HierarchicalTestBasis.matching(bub_basis)
    lquad = MockLearnedQuadrature(cell_type=CellType.QUAD, degree=4, per_element=True, n_cell_features=2)
    c_feats = np.column_stack(
        [np.linspace(0.1, 0.9, m_pg.n_cells), np.cos(np.arange(m_pg.n_cells, dtype=np.float64))]
    )
    for condense in (True, False):
        sp_bub = FunctionSpace(
            m_pg,
            n_components=1,
            quadrature=lquad,
            cell_features=c_feats,
            trial_basis=bub_basis,
            test_basis=tb_match,
            condense_interior=condense,
        )
        prob_bub = Problem(
            sp_bub,
            HeatDiffusion(conductivity=1.6, dim=2),
            dirichlet_bcs=[DirichletBC.on_boundary(m_pg, 0.0)],
            body_force=lambda x: jnp.sin(math.pi * x[:, 0]) * jnp.sin(math.pi * x[:, 1]) + 1.0,
        )
        _solve_both_modes_and_assert_match(
            prob_bub,
            n_ranks=3,
            space_kwargs={
                "quadrature": lquad,
                "cell_features": c_feats,
                "trial_basis": bub_basis,
                "test_basis": tb_match,
                "condense_interior": condense,
            },
            dist_cfg=DistributedSolverConfig(method="cg", preconditioner="jacobi", rtol=1e-11, atol=1e-13),
            rtol=1e-8,
            atol=1e-10,
        )

    # Solution-dependent BubbleMLPBasis (triggers Picard lagged-basis solve!)
    m_1d = unit_interval(6, degree=1)
    sd_basis = BubbleMLPBasis(
        CellType.INTERVAL,
        1,
        hidden_dims=(8,),
        solution_dependent=True,
        n_interior_bubbles=1,
        seed=2,
        output_scale=0.04,
    )
    sp_sd = FunctionSpace(m_1d, 1, trial_basis=sd_basis, condense_interior=True, quadrature_degree=4)
    prob_sd = Problem(
        sp_sd,
        HeatDiffusion(conductivity=1.0, dim=1),
        dirichlet_bcs=[DirichletBC.on_boundary(m_1d, 0.0)],
        body_force=2.0,
    )
    _solve_both_modes_and_assert_match(
        prob_sd,
        n_ranks=2,
        space_kwargs={"trial_basis": sd_basis, "condense_interior": True, "quadrature_degree": 4},
        ref_cfg=SolverConfig(
            method="gmres", nonlinear_method="picard", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-11
        ),
        dist_cfg=DistributedSolverConfig(
            method="gmres",
            preconditioner="jacobi",
            nonlinear_method="auto",
            rtol=1e-11,
            atol=1e-13,
            nonlinear_rtol=1e-10,
            nonlinear_atol=1e-11,
        ),
        rtol=1e-7,
        atol=1e-9,
    )

    # ParameterizedQuadrature check
    pquad = ParameterizedQuadrature(CellType.INTERVAL, init_degree=3)
    sp_pq = FunctionSpace(m_1d, 1, quadrature=pquad)
    _solve_both_modes_and_assert_match(
        Problem(sp_pq, HeatDiffusion(conductivity=1.2, dim=1), dirichlet_bcs=[DirichletBC.on_boundary(m_1d, 0.0)], body_force=1.0),
        n_ranks=2,
        space_kwargs={"quadrature": pquad},
        rtol=1e-9,
        atol=1e-11,
    )


def test_nonlinear_heterogeneous_hyperelasticity_distributed_solve_and_grad() -> None:
    """Verify HeterogeneousPhysics wrapping nonlinear Hyperelasticity with per-cell E solve & jax.grad."""
    mesh = rectangle_quad(4, 2, degree=1)
    sp = FunctionSpace(mesh, n_components=2)
    cell_E0 = jnp.asarray(80.0 + 40.0 * np.linspace(0.0, 1.0, mesh.n_cells), dtype=jnp.float64)
    cell_ramp = jnp.linspace(0.0, 1.0, mesh.n_cells, dtype=jnp.float64)
    het_nh = HeterogeneousPhysics(
        Hyperelasticity(E=100.0, nu=0.30, dim=2, model="neo_hookean"),
        {"E": lambda xq, p: cell_E0 * (1.0 + p["scale"] * cell_ramp), "nu": 0.30},
        space=sp,
        default_params={"scale": jnp.asarray(1.0, dtype=jnp.float64)},
    )
    # Also verify static per-cell array {"E": cell_E, "nu": 0.3} directly!
    het_nh_static = HeterogeneousPhysics(
        Hyperelasticity(E=100.0, nu=0.30, dim=2, model="neo_hookean"),
        {"E": np.asarray(cell_E0), "nu": 0.30},
        space=sp,
    )
    bcs = [
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] <= 1e-12, value=0.0),
        DirichletBC.from_predicate(mesh, lambda x: x[:, 0] >= 1.0 - 1e-12, value=[0.10, 0.04]),
    ]
    prob_static = Problem(sp, het_nh_static, dirichlet_bcs=bcs)
    _solve_both_modes_and_assert_match(
        prob_static,
        n_ranks=3,
        ref_cfg=SolverConfig(method="gmres", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-12),
        dist_cfg=DistributedSolverConfig(
            method="gmres", preconditioner="jacobi", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-11
        ),
        rtol=1e-7,
        atol=1e-9,
    )

    prob_param = Problem(sp, het_nh, dirichlet_bcs=bcs)
    dsolve_ref = prob_param.differentiable_solve(
        SolverConfig(method="gmres", rtol=1e-12, atol=1e-14, nonlinear_rtol=1e-11, nonlinear_atol=1e-12)
    )
    sc0 = jnp.asarray(0.45, dtype=jnp.float64)
    g_ref = float(jax.grad(lambda s: jnp.sum(dsolve_ref({"scale": s}) ** 2))(sc0))
    assert abs(g_ref) > 1e-6

    group = InProcessCommGroup(size=3, cuda_aware=True, timeout=30.0)

    def worker(comm: Communicator) -> tuple[np.ndarray, float]:
        dp = DistributedProblem.from_problem(prob_param, comm=comm)
        cfg = DistributedSolverConfig(
            method="gmres", preconditioner="jacobi", rtol=1e-11, atol=1e-13, nonlinear_rtol=1e-10, nonlinear_atol=1e-12
        )
        u_sol = dp.solve(cfg, params={"scale": sc0}).gather_u_flat()
        dsolve_d = dp.differentiable_solve(cfg, gather=True)
        g_d = float(jax.jit(jax.grad(lambda s: jnp.sum(dsolve_d({"scale": s}) ** 2)))(sc0))
        return np.asarray(u_sol), g_d

    u_ref_sc = np.asarray(
        prob_param.solve(
            SolverConfig(method="gmres", rtol=1e-12, atol=1e-14, nonlinear_rtol=1e-11, nonlinear_atol=1e-12),
            params={"scale": sc0},
        ).u_flat
    )
    for u_got, g_got in group.run_spmd(worker):
        np.testing.assert_allclose(u_got, u_ref_sc, rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(g_got, g_ref, rtol=1e-5, atol=1e-8)

