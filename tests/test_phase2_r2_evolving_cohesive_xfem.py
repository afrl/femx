"""Black-box acceptance and regression tests for Phase 2 R2:
Evolving XFEM cracks with cohesive elements across 2D (`TRIANGLE`, `QUAD`) and
3D (`TETRAHEDRON`, `HEXAHEDRON`) in single-process `femx`.
"""

from __future__ import annotations

import inspect
import math
from typing import Any, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from femx import (
    DirichletBC,
    LinearElasticity,
    Mesh,
    NeumannBC,
    OrthotropicPlasticity,
    SolverConfig,
    box_hex,
    box_tet,
    rectangle_quad,
    rectangle_tri,
)
from femx.cohesive import (
    BilinearCohesiveLaw,
    ExponentialCohesiveLaw,
    MockMLTractionSeparationLaw,
    TrapezoidalCohesiveLaw,
)
from femx.fem.assembly import assemble_internal_residual, assemble_residual
from femx.fem.incremental import IncrementalProblem
from femx.physics.composite_plasticity import TsaiWuPlasticity
from femx.xfem import (
    CohesiveHeavisideEnrichment,
    CrackLevelSet,
    CrackPropagationConfig,
    EvolvingCohesiveCrackProblem,
    EvolvingCrack2D,
    EvolvingCrack3D,
    XFEMCohesiveContribution,
    XFEMProblem,
    XFEMSpace,
    transfer_xfem_cohesive_state,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_polyline_crack_3d(
    origin: Sequence[float],
    normal: Sequence[float],
    e1: Sequence[float],
    front_uv: Sequence[tuple[float, float]],
) -> EvolvingCrack3D:
    """Construct a through-thickness `EvolvingCrack3D` (`front_mode='polyline'`)
    compatibly across positional/keyword parameter conventions on `EvolvingCrack3D`.
    """
    orig = np.asarray(origin, dtype=np.float64)
    nrm = np.asarray(normal, dtype=np.float64)
    nrm = nrm / np.linalg.norm(nrm)
    t1 = np.asarray(e1, dtype=np.float64)
    t1 = t1 - np.dot(t1, nrm) * nrm
    t1 = t1 / np.linalg.norm(t1)
    # Right-handed in-plane triad (e1, e2, n = e1 x e2) => e2 = n x e1:
    t2 = np.cross(nrm, t1)
    f_arr = np.asarray(front_uv, dtype=np.float64)

    sig = inspect.signature(EvolvingCrack3D.__init__)
    params = [p for p in sig.parameters.values() if p.name != "self"]
    pnames = {p.name for p in params}
    kwargs: dict[str, Any] = {}
    if "front_mode" in pnames:
        kwargs["front_mode"] = "polyline"

    for key in ("origin", "point", "x0", "center"):
        if key in pnames:
            kwargs[key] = orig
            break
    for key in ("normal", "plane_normal"):
        if key in pnames:
            kwargs[key] = nrm
            break
    for key in ("e1", "tangent", "propagation_dir"):
        if key in pnames:
            kwargs[key] = t1
            break
    for key in ("e2", "span_dir", "binormal"):
        if key in pnames:
            kwargs[key] = t2
            break
    for key in ("front_vertices", "front", "front_points", "front_uv", "vertices"):
        if key in pnames:
            kwargs[key] = f_arr
            break
    return EvolvingCrack3D(**kwargs)


def _max_cohesive_damage(coh_state: Any) -> float:
    if coh_state is None:
        return 0.0
    vals = []
    for sub in (coh_state if isinstance(coh_state, (tuple, list)) else (coh_state,)):
        if isinstance(sub, dict) and "damage" in sub and sub["damage"].size > 0:
            vals.append(float(jnp.max(sub["damage"])))
        elif isinstance(sub, dict) and "kappa" in sub and sub["kappa"].size > 0:
            vals.append(float(jnp.max(sub["kappa"])))
    return max(vals) if vals else 0.0


def _active_interface_area(xspace: XFEMSpace) -> float:
    area = 0.0
    for b in xspace.cut_batches:
        if b.cut_quadrature is not None:
            area += float(jnp.sum(b.cut_quadrature.interface.dsW))
    return area


# ---------------------------------------------------------------------------
# 1. TSL Extensions & EvolvingCrack2D / EvolvingCrack3D Level-Set Consistency
# ---------------------------------------------------------------------------


def test_r2_tsl_initiation_opening_and_state_sanitization() -> None:
    bi = BilinearCohesiveLaw(K_n=2.5e4, K_t=2.0e4, sigma_max=50.0, tau_max=60.0, G_Ic=0.5, G_IIc=0.8, max_damage=0.99)
    assert math.isclose(bi.initiation_opening(), 50.0 / 2.5e4, rel_tol=1e-13)
    p_custom = {**bi.default_params(), "sigma_max": jnp.asarray(75.0), "K_n": jnp.asarray(2.5e4)}
    assert math.isclose(bi.initiation_opening(p_custom), 75.0 / 2.5e4, rel_tol=1e-13)

    san_bi = bi.sanitize_projected_state(
        {
            "kappa": jnp.array([[-1e-3, 0.01]], dtype=jnp.float64),
            "damage": jnp.array([[-0.2, 1.4]], dtype=jnp.float64),
        }
    )
    assert float(san_bi["kappa"][0, 0]) == 0.0 and float(san_bi["damage"][0, 0]) == 0.0
    assert 0.5 < float(san_bi["damage"][0, 1]) <= 0.99 + 1e-14

    exp_law = ExponentialCohesiveLaw.from_fracture_energy(sigma_c=30.0, G_c=0.6, dim=2)
    dc = float(exp_law.default_params()["delta_c"])
    assert math.isclose(exp_law.initiation_opening(), dc, rel_tol=1e-13)
    san_exp = exp_law.sanitize_projected_state({"kappa": jnp.array([[-0.05, 0.02]], dtype=jnp.float64)})
    np.testing.assert_allclose(np.asarray(san_exp["kappa"]), [[0.0, 0.02]], rtol=1e-14, atol=1e-15)

    trap = TrapezoidalCohesiveLaw(sigma_max=40.0, tau_max=50.0, delta_1=0.003, delta_2=0.010, delta_f=0.025, dim=2)
    assert math.isclose(trap.initiation_opening(), 0.003, rel_tol=1e-13)
    san_trap = trap.sanitize_projected_state({"kappa": jnp.array([[-0.01, 0.008]], dtype=jnp.float64)})
    np.testing.assert_allclose(np.asarray(san_trap["kappa"]), [[0.0, 0.008]], rtol=1e-14, atol=1e-15)

    mock_ml = MockMLTractionSeparationLaw.from_exponential()
    with pytest.raises(ValueError, match="opening_threshold"):
        mock_ml.initiation_opening()


def test_r2_evolving_crack_2d_single_double_tips_kink_bisector_and_gradients() -> None:
    """Verify `EvolvingCrack2D` single/double interior tips, immutable `advance`,
    kinked angle-bisector normal sign without spurious phi=0 rays, and host/JAX/FD parity.
    """
    c0 = EvolvingCrack2D([[0.0, 0.5], [0.4, 0.5]], is_open_start=True)
    assert isinstance(c0, CrackLevelSet)
    assert c0.is_curved is False
    assert c0.advance(0.0) is c0
    assert c0.advance(-1e-3) is c0

    # Collinear advance keeps 2 vertices (`is_curved == False`) and extends tip to x = 0.65:
    c1 = c0.advance(0.25, direction=[1.0, 0.0])
    assert c1.is_curved is False
    pts_probe = np.array([[0.2, 0.5], [0.65, 0.5], [0.80, 0.5], [0.3, 0.62]], dtype=np.float64)
    np.testing.assert_allclose(np.asarray(c1.evaluate(pts_probe)), c1.evaluate_host(pts_probe), atol=1e-14)
    np.testing.assert_allclose(np.asarray(c1.evaluate_front(pts_probe)), c1.evaluate_front_host(pts_probe), atol=1e-14)
    assert abs(float(c1.evaluate_front_host(np.array([[0.65, 0.5]]))[0])) < 1e-13
    assert float(c1.evaluate_front_host(np.array([[0.20, 0.5]]))[0]) < -0.4
    assert float(c1.evaluate_front_host(np.array([[0.80, 0.5]]))[0]) > 0.1

    # Kinked advance by +35 deg: appends kink vertex (`is_curved == True`):
    ang = math.radians(35.0)
    c_kink = c1.advance(0.25, direction=[math.cos(ang), math.sin(ang)])
    assert c_kink.is_curved is True

    # Crucial kink-bisector test: sample a semicircle in the lower exterior kink wedge around
    # vertex (0.65, 0.5) (angles -170 deg .. -10 deg, radius 0.06). Every point lies strictly
    # on Omega^- (`phi < -1e-3`) with ZERO spurious `phi == 0` sign changes!
    thetas = np.linspace(-math.radians(170.0), -math.radians(10.0), 80)
    wedge_pts = np.column_stack([0.65 + 0.06 * np.cos(thetas), 0.5 + 0.06 * np.sin(thetas)])
    phi_wedge = c_kink.evaluate_host(wedge_pts)
    assert np.all(phi_wedge < -1.0e-3), f"Spurious phi sign flip in exterior kink wedge: max={phi_wedge.max()}"

    # Gradient & gradient_front vs central FD away from medial kinks:
    smooth_pts = np.array([[0.25, 0.58], [0.74, 0.52], [0.95, 0.72]], dtype=np.float64)
    eps = 1.0e-6
    g_phi = np.asarray(c_kink.gradient(smooth_pts))
    g_psi = np.asarray(c_kink.gradient_front(smooth_pts))
    for j in range(2):
        ej = np.zeros((1, 2), dtype=np.float64)
        ej[0, j] = eps
        fd_phi = (c_kink.evaluate_host(smooth_pts + ej) - c_kink.evaluate_host(smooth_pts - ej)) / (2.0 * eps)
        fd_psi = (c_kink.evaluate_front_host(smooth_pts + ej) - c_kink.evaluate_front_host(smooth_pts - ej)) / (
            2.0 * eps
        )
        np.testing.assert_allclose(g_phi[:, j], fd_phi, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(g_psi[:, j], fd_psi, rtol=1e-5, atol=1e-6)

    r_pol, th_pol = c_kink.polar_coordinates(jnp.asarray(smooth_pts))
    assert r_pol.shape == (3,) and th_pol.shape == (3,) and bool(jnp.all(r_pol > 0.0))

    # Double interior tips (`is_open_start=False`): psi <= 0 on [0.3, 0.7], psi > 0 outside BOTH ends!
    c_int = EvolvingCrack2D([[0.3, 0.5], [0.7, 0.5]], is_open_start=False)
    psi_int = c_int.evaluate_front_host(np.array([[0.15, 0.5], [0.50, 0.5], [0.85, 0.5]]))
    assert psi_int[0] > 0.1 and psi_int[1] < -0.15 and psi_int[2] > 0.1
    c_int2 = c_int.advance(0.1, direction=[1.0, 0.0], delta_a_start=0.08, direction_start=[-1.0, 0.0])
    psi_int2 = c_int2.evaluate_front_host(np.array([[0.22, 0.5], [0.80, 0.5]]))
    np.testing.assert_allclose(psi_int2, [0.0, 0.0], atol=1e-12)


def test_r2_evolving_crack_3d_polyline_bowing_and_penny_shaped_consistency() -> None:
    """Verify `EvolvingCrack3D` polyline through-thickness front (including non-uniform 3D bowing)
    and closed penny-shaped front (`penny_shaped`), host/JAX parity, and FD gradients.
    """
    # 1. Polyline through-thickness front on z = 0.5, propagating in +x:
    c3 = _make_polyline_crack_3d(
        origin=[0.0, 0.0, 0.5],
        normal=[0.0, 0.0, 1.0],
        e1=[1.0, 0.0, 0.0],
        front_uv=[(0.35, 0.0), (0.35, 0.5), (0.35, 1.0)],
    )
    assert isinstance(c3, CrackLevelSet)
    assert c3.is_curved is False
    assert c3.advance(0.0) is c3

    pts3 = np.array(
        [[0.20, 0.5, 0.5], [0.35, 0.5, 0.5], [0.60, 0.5, 0.5], [0.25, 0.4, 0.65]],
        dtype=np.float64,
    )
    np.testing.assert_allclose(np.asarray(c3.evaluate(pts3)), c3.evaluate_host(pts3), atol=1e-14)
    np.testing.assert_allclose(np.asarray(c3.evaluate_front(pts3)), c3.evaluate_front_host(pts3), atol=1e-14)
    np.testing.assert_allclose(c3.evaluate_host(pts3), [-0.0, 0.0, 0.0, 0.15], atol=1e-13)
    np.testing.assert_allclose(c3.evaluate_front_host(pts3[:3]), [-0.15, 0.0, 0.25], atol=1e-13)

    # Non-uniform 3D front bowing (mid-thickness tunnels ahead by 0.20, edges by 0.05):
    c3_bow = c3.advance([0.05, 0.20, 0.05])
    psi_mid = float(c3_bow.evaluate_front_host(np.array([[0.50, 0.5, 0.5]]))[0])
    psi_edge = float(c3_bow.evaluate_front_host(np.array([[0.50, 0.0, 0.5]]))[0])
    assert psi_mid < -0.03 and psi_edge > 0.08

    # 2. Closed embedded penny-shaped crack (`penny_shaped`):
    penny = EvolvingCrack3D.penny_shaped(
        center=[0.5, 0.5, 0.5], normal=[0.0, 0.0, 1.0], radius=0.22, n_front_vertices=32
    )
    assert isinstance(penny, CrackLevelSet)
    assert float(penny.evaluate_front_host(np.array([[0.5, 0.5, 0.5]]))[0]) < -0.20
    assert float(penny.evaluate_front_host(np.array([[0.82, 0.5, 0.5]]))[0]) > 0.08
    penny_grown = penny.advance(0.08)
    assert abs(float(penny_grown.evaluate_front_host(np.array([[0.80, 0.5, 0.5]]))[0])) < 1.0e-2

    # Gradient & gradient_front vs central FD:
    probe3 = np.array([[0.65, 0.52, 0.58], [0.32, 0.44, 0.41]], dtype=np.float64)
    eps = 1.0e-6
    g3_phi = np.asarray(penny.gradient(probe3))
    g3_psi = np.asarray(penny.gradient_front(probe3))
    for j in range(3):
        ej = np.zeros((1, 3), dtype=np.float64)
        ej[0, j] = eps
        fd_phi = (penny.evaluate_host(probe3 + ej) - penny.evaluate_host(probe3 - ej)) / (2.0 * eps)
        fd_psi = (penny.evaluate_front_host(probe3 + ej) - penny.evaluate_front_host(probe3 - ej)) / (2.0 * eps)
        np.testing.assert_allclose(g3_phi[:, j], fd_phi, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(g3_psi[:, j], fd_psi, rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------------------
# 2. CohesiveHeavisideEnrichment & XFEMCohesiveContribution AD Tangent vs FD
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_name,mesh_fn,crack_fn,law_fn",
    [
        (
            "2d_quad_oblique",
            lambda: rectangle_quad(3, 3, degree=1),
            lambda: EvolvingCrack2D([[-0.05, 0.44], [0.68, 0.57]], is_open_start=True),
            lambda: BilinearCohesiveLaw(
                K_n=3.0e4, K_t=2.0e4, sigma_max=20.0, tau_max=25.0, G_Ic=0.3, G_IIc=0.5, dim=2
            ),
        ),
        (
            "2d_tri_exponential",
            lambda: rectangle_tri(3, 3, degree=1),
            lambda: EvolvingCrack2D([[-0.05, 0.52], [0.65, 0.52]], is_open_start=True),
            lambda: ExponentialCohesiveLaw.from_fracture_energy(sigma_c=18.0, G_c=0.25, beta=1.1, dim=2),
        ),
        (
            "3d_hex_z_normal",
            lambda: box_hex(3, 2, 2, degree=1),
            lambda: _make_polyline_crack_3d(
                [0.0, 0.0, 0.52], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [(0.68, -0.1), (0.68, 1.1)]
            ),
            lambda: BilinearCohesiveLaw(
                K_n=2.5e4, K_t=2.0e4, sigma_max=18.0, tau_max=22.0, G_Ic=0.3, G_IIc=0.5, dim=3
            ),
        ),
        (
            "3d_tet_near_x_normal",
            lambda: box_tet(2, 2, 2, degree=1),
            # Near-x normal (|n_x| > 0.9) exercises the 3D SO(3) tangent frame axis-switch!
            lambda: _make_polyline_crack_3d(
                [0.52, 0.0, 0.0], [0.97, 0.15, 0.19], [0.0, 0.0, 1.0], [(0.72, -1.5), (0.72, 1.5)]
            ),
            lambda: BilinearCohesiveLaw(
                K_n=2.5e4, K_t=2.0e4, sigma_max=18.0, tau_max=22.0, G_Ic=0.3, G_IIc=0.5, dim=3
            ),
        ),
    ],
)
def test_r2_xfem_cohesive_contribution_tangent_vs_central_fd_2d_and_3d(
    case_name: str,
    mesh_fn,
    crack_fn,
    law_fn,
) -> None:
    """Verify `CohesiveHeavisideEnrichment` tip closure rule AND `XFEMCohesiveContribution`
    assembled tangent stiffness vs central finite differences of residual in 2D and 3D.
    """
    mesh: Mesh = mesh_fn()
    dim = mesh.dim
    crack = crack_fn()
    law = law_fn()

    enr = CohesiveHeavisideEnrichment(crack)
    xspace = XFEMSpace(mesh, n_components=dim, enrichments=[enr], level_set=crack)
    assert xspace.n_dofs > mesh.n_vertices * dim

    # Check Moës-Belytschko cohesive crack-front closure: NO node with psi(x_I) > 1e-8 is enriched!
    nodal_psi = crack.evaluate_front_host(mesh.vertices)
    for rec in xspace.enrichment_records:
        if rec.node_id >= 0:
            assert float(nodal_psi[rec.node_id]) <= 1.0e-7, (
                f"{case_name}: node {rec.node_id} ahead of front (psi={nodal_psi[rec.node_id]}) was enriched!"
            )

    phys = LinearElasticity(E=500.0, nu=0.25, dim=dim, formulation=("plane_strain" if dim == 2 else "3d"))
    coh = XFEMCohesiveContribution(xspace, law)
    xprob = XFEMProblem(
        xspace,
        phys,
        dirichlet_bcs=[DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 1.0), value=0.0)],
        contributions=[coh],
    )

    # Construct a deterministic mixed-mode displacement perturbation that opens & slides the crack
    # into the active nonlinear softening regime ([[u]] ~ 2.5 * delta_0 > delta_0)!
    rng = np.random.default_rng(42)
    u_test = jnp.asarray(0.0022 * rng.standard_normal(xspace.n_dofs) + 0.0015, dtype=jnp.float64)
    # Set enriched DOFs positive so normal opening delta_n > 0 across cut elements:
    n_std = mesh.n_vertices * dim
    u_test = u_test.at[n_std:].set(jnp.abs(u_test[n_std:]) + 0.0018)

    # Verify both raw 1-item `[coh.init_state()]` AND expanded flat `xprob.init_contrib_states()` work:
    cst_raw_resolved = xprob._resolve_contrib_states([coh.init_state()])
    cst_flat = xprob.init_contrib_states()
    assert len(cst_raw_resolved) == len(cst_flat) == len(xprob.contributions)

    K_csr, _ = xprob.assemble_system(u=u_test, contrib_states=cst_flat)
    K_ad = np.asarray(K_csr.todense(), dtype=np.float64)
    # Remove Dirichlet row/col identity modifications by comparing against full unconstrained residual FD:
    prob_free = XFEMProblem(xspace, phys, contributions=[coh])
    K_free_csr, _ = prob_free.assemble_system(u=u_test, contrib_states=cst_flat)
    K_free = np.asarray(K_free_csr.todense(), dtype=np.float64)

    eps = 1.0e-7
    n_dofs = xspace.n_dofs
    eye = jnp.eye(n_dofs, dtype=jnp.float64) * eps

    @jax.jit
    def _res_fn(u_in: jax.Array) -> jax.Array:
        return assemble_residual(
            xspace,
            phys,
            u_in,
            phys.default_params(),
            contributions=prob_free.contributions,
            contrib_params=prob_free.default_contrib_params(),
            contrib_states=cst_flat,
        )

    K_fd_T = np.asarray(jax.vmap(lambda du: (_res_fn(u_test + du) - _res_fn(u_test - du)) / (2.0 * eps))(eye))
    K_fd = K_fd_T.T
    rel_err = float(np.linalg.norm(K_free - K_fd)) / max(float(np.linalg.norm(K_fd)), 1.0e-12)
    assert rel_err < 1.0e-6, f"{case_name}: XFEMCohesiveContribution tangent vs FD rel_err={rel_err:.3e}"
    assert K_ad.shape == K_free.shape

    # Also verify cohesive contribution truly adds non-zero stiffness over pure bulk stiffness:
    r_bulk = np.asarray(assemble_internal_residual(xspace, phys, u_test, phys.default_params()))
    r_tot = np.asarray(_res_fn(u_test))
    assert float(np.linalg.norm(r_tot - r_bulk)) > 1.0e-3

    # Check padded interface quadrature slots (`~ifq.valid_mask`) keep exact `init_state` zeros:
    for sc, st_sc in zip(coh.to_batch_contributions(), cst_flat):
        if sc.is_stateful:
            st_upd = sc.update_state(u_test, st_sc, sc.default_params())
            if hasattr(sc, "batch") and sc.batch.cut_quadrature is not None:
                vm = np.asarray(sc.batch.cut_quadrature.interface.valid_mask, dtype=bool)
                if np.any(~vm):
                    for leaf in jax.tree_util.tree_leaves(st_upd):
                        np.testing.assert_allclose(np.asarray(leaf)[~vm], 0.0, rtol=0.0, atol=1e-15)


def test_r2_cohesive_state_projection_and_underresolved_crack_guard() -> None:
    """Verify:
    1. `project_state_from` / `transfer_xfem_cohesive_state` preserves accumulated cohesive
       `(kappa, damage)` on pre-existing wake crack segments while initializing newly created
       segments (`psi_old > 0` and newly cut cells) to virgin `(0.0, 0.0)`.
    2. `EvolvingCohesiveCrackProblem` raises `ValueError` when initial crack is smaller than
       local element size (`n_enr_dofs == 0`).
    """
    mesh = rectangle_quad(5, 3, degree=1)
    phys = LinearElasticity(E=1000.0, nu=0.25, dim=2, formulation="plane_strain")
    law = BilinearCohesiveLaw(K_n=2.0e4, K_t=2.0e4, sigma_max=10.0, tau_max=12.0, G_Ic=0.25, G_IIc=0.35, dim=2)

    # Under-resolved tiny interior crack inside a single element -> zero enriched nodes -> ValueError!
    tiny_crack = EvolvingCrack2D([[0.48, 0.51], [0.52, 0.51]], is_open_start=False)
    with pytest.raises(ValueError):
        EvolvingCohesiveCrackProblem(mesh, phys, tiny_crack, law)

    # Valid edge crack from x = -0.02 to x = 0.36 along y = 0.513:
    c_old = EvolvingCrack2D([[-0.02, 0.513], [0.36, 0.513]], is_open_start=True)
    xsp_old = XFEMSpace(mesh, n_components=2, enrichments=[CohesiveHeavisideEnrichment(c_old)], level_set=c_old)
    coh_old = XFEMCohesiveContribution(xsp_old, law, crack_level_set=c_old)

    # Populate damaged cohesive history (`kappa=0.015, damage=0.72`) on all active points of `coh_old`:
    st_old_list = []
    for sc in coh_old.to_batch_contributions():
        vm = np.asarray(sc.batch.cut_quadrature.interface.valid_mask, dtype=bool)
        st_old_list.append(
            {
                "kappa": jnp.asarray(np.where(vm, 0.015, 0.0), dtype=jnp.float64),
                "damage": jnp.asarray(np.where(vm, 0.72, 0.0), dtype=jnp.float64),
            }
        )
    st_old = tuple(st_old_list)

    # Extend crack to x = 0.76:
    c_new = c_old.advance(0.40, direction=[1.0, 0.0])
    xsp_new = XFEMSpace(mesh, n_components=2, enrichments=[CohesiveHeavisideEnrichment(c_new)], level_set=c_new)
    coh_new = coh_old.rebind_xfem_space(xsp_new, crack_level_set=c_new)
    st_new = coh_new.project_state_from(coh_old, st_old)

    saw_wake, saw_virgin_ext = False, False
    for sc_n, st_n in zip(coh_new.to_batch_contributions(), st_new):
        ifq = sc_n.batch.cut_quadrature.interface
        vm = np.asarray(ifq.valid_mask, dtype=bool)
        xq = np.asarray(ifq.x_q, dtype=np.float64)
        dmg = np.asarray(st_n["damage"], dtype=np.float64)
        kap = np.asarray(st_n["kappa"], dtype=np.float64)
        psi_old_q = c_old.evaluate_front_host(xq)

        # Wake points well behind old tip (x < 0.20, psi_old < -0.15) MUST retain exact 0.72 damage!
        wake_mask = vm & (psi_old_q < -0.15)
        if np.any(wake_mask):
            saw_wake = True
            np.testing.assert_allclose(dmg[wake_mask], 0.72, rtol=1e-12, atol=1e-13)
            np.testing.assert_allclose(kap[wake_mask], 0.015, rtol=1e-12, atol=1e-13)

        # Newly created crack surface ahead of old tip (psi_old > 0.02) MUST start at virgin 0.0!
        ext_mask = vm & (psi_old_q > 0.02)
        if np.any(ext_mask):
            saw_virgin_ext = True
            np.testing.assert_allclose(dmg[ext_mask], 0.0, rtol=0.0, atol=1e-14)
            np.testing.assert_allclose(kap[ext_mask], 0.0, rtol=0.0, atol=1e-14)

    assert saw_wake and saw_virgin_ext


# ---------------------------------------------------------------------------
# 3. Multi-Step 2D EvolvingCohesiveCrackProblem (`QUAD` & `TRIANGLE` + Kinking + Plastic Bulk)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cell_kind", ["quad", "tri"])
def test_r2_2d_evolving_cohesive_crack_stationary_below_threshold_and_propagation_above(
    cell_kind: str,
) -> None:
    """Verify multi-step 2D `EvolvingCohesiveCrackProblem` on both `QUAD` and `TRIANGLE`:
    - Step 1 (`delta_front < delta_crit`): crack remains strictly stationary (`Delta_a == 0`).
    - Steps 2 & 3 (`delta_front >= delta_crit`): cohesive crack surface extends across elements,
      retaining wake damage while initializing new crack faces undamaged, with clean Newton convergence.
    """
    mesh = (
        rectangle_quad(5, 4, degree=1)
        if cell_kind == "quad"
        else rectangle_tri(5, 4, degree=1)
    )
    phys = LinearElasticity(E=1000.0, nu=0.25, dim=2, formulation="plane_strain")
    # Initiation opening delta_0 = sigma_max / K_n = 10.0 / 2.0e4 = 5.0e-4; delta_f = 0.05 >> delta_0
    law = BilinearCohesiveLaw(
        K_n=2.0e4, K_t=2.0e4, sigma_max=10.0, tau_max=12.0, G_Ic=0.25, G_IIc=0.35, dim=2
    )
    crack0 = EvolvingCrack2D([[-0.02, 0.513], [0.36, 0.513]], is_open_start=True)
    prop_cfg = CrackPropagationConfig(
        opening_threshold=5.0e-4,
        extension_length=0.21,
        direction_mode="coplanar",
        max_extensions_per_step=1,
    )

    # Cantilevered DCB: right boundary x=1 clamped, Mode-I opening tractions on bottom y=0 & top y=1:
    bcs = [DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 1.0), value=[0.0, 0.0])]
    nbcs = [
        NeumannBC.on_boundary(mesh, lambda x: np.isclose(x[:, 1], 1.0), [0.0, 14.0]),
        NeumannBC.on_boundary(mesh, lambda x: np.isclose(x[:, 1], 0.0), [0.0, -14.0]),
    ]
    prob = EvolvingCohesiveCrackProblem(
        mesh,
        phys,
        crack0,
        law,
        propagation=prop_cfg,
        dirichlet_bcs=bcs,
        neumann_bcs=nbcs,
    )
    cfg = SolverConfig(
        method="direct", line_search=True, nonlinear_max_iter=30, nonlinear_rtol=1e-9, nonlinear_atol=1e-10
    )

    probe_grid = np.column_stack(
        [np.linspace(0.0, 1.0, 25), np.full(25, 0.513, dtype=np.float64)]
    )
    psi0 = crack0.evaluate_front_host(probe_grid)
    area0 = _active_interface_area(prob.space)
    ndofs0 = prob.space.n_dofs

    # Step 1: Tiny load (scale = 0.015 -> traction = 0.21 << sigma_max = 10.0) => strictly stationary!
    res1 = prob.step(0.015, solver=cfg)
    assert bool(res1.solution.solver_info.converged)
    assert res1.crack_extended is False and res1.n_extensions == 0
    assert res1.metrics.should_propagate is False
    np.testing.assert_allclose(res1.crack.evaluate_front_host(probe_grid), psi0, rtol=0.0, atol=1e-15)
    assert prob.space.n_dofs == ndofs0

    # Step 2 & Step 3 via `solve_load_steps`: super-threshold loads extend cohesive crack across elements!
    steps_23 = prob.solve_load_steps([1.05, 1.35], solver=cfg)
    assert all(bool(r.solution.solver_info.converged) for r in steps_23)
    assert any(r.crack_extended for r in steps_23)
    res_fin = steps_23[-1]
    area_fin = _active_interface_area(prob.space)
    assert area_fin > area0 + 0.15
    assert prob.space.n_dofs > ndofs0
    # Crack length L_crack = -psi([-0.02, 0.513]) grew by >= 1 extension increment (0.21):
    L0 = -float(crack0.evaluate_front_host(np.array([[-0.02, 0.513]]))[0])
    L_fin = -float(res_fin.crack.evaluate_front_host(np.array([[-0.02, 0.513]]))[0])
    assert L_fin >= L0 + 0.20
    assert _max_cohesive_damage(prob.cohesive_state) > 0.01


def test_r2_2d_mixed_mode_kinking_elastoplastic_bulk_and_incremental_rebind() -> None:
    """Verify:
    1. Mixed-mode `"max_hoop_stress"` kinking deflects crack path away from horizontal (`is_curved == True`)
       while projecting stateful elastoplastic bulk (`TsaiWuPlasticity`) across newly cut elements!
    2. `IncrementalProblem` with `XFEMCohesiveContribution` automatically rebinds & projects cohesive
       and bulk state across `.update_enrichment(...)`.
    """
    mesh = rectangle_quad(5, 4, degree=1)
    # Elastoplastic polymer matrix (`TsaiWuPlasticity.polymer_raghava`) + mixed-mode cohesive kinking:
    bulk_pl = TsaiWuPlasticity.polymer_raghava(
        dim=2,
        E=1500.0,
        nu=0.32,
        sigmay_t=18.0,
        sigmay_c=28.0,
        H_iso=250.0,
        formulation="plane_strain",
    )
    law = BilinearCohesiveLaw(
        K_n=2.0e4, K_t=2.0e4, sigma_max=10.0, tau_max=12.0, G_Ic=0.30, G_IIc=0.45, dim=2
    )
    crack0 = EvolvingCrack2D([[-0.02, 0.513], [0.36, 0.513]], is_open_start=True)
    prop_kink = CrackPropagationConfig(
        opening_threshold=5.0e-4,
        extension_length=0.22,
        direction_mode="max_hoop_stress",
        max_kink_angle_deg=55.0,
        max_extensions_per_step=1,
    )
    # Asymmetric Mode-I + Mode-II shear traction on top edge y = 1.0 causes principal tensile direction
    # ahead of tip to tilt, producing a genuine non-zero hoop-stress kink angle!
    bcs = [DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 1.0), value=[0.0, 0.0])]
    nbcs = [
        NeumannBC.on_boundary(mesh, lambda x: np.isclose(x[:, 1], 1.0), [8.5, 14.0]),
        NeumannBC.on_boundary(mesh, lambda x: np.isclose(x[:, 1], 0.0), [-4.0, -14.0]),
    ]
    prob = EvolvingCohesiveCrackProblem(
        mesh,
        bulk_pl,
        crack0,
        law,
        propagation=prop_kink,
        dirichlet_bcs=bcs,
        neumann_bcs=nbcs,
    )
    cfg = SolverConfig(
        method="direct", line_search=True, nonlinear_max_iter=35, nonlinear_rtol=1e-9, nonlinear_atol=1e-10
    )

    r_sub = prob.step(0.02, solver=cfg)
    assert r_sub.crack_extended is False and bool(r_sub.solution.solver_info.converged)

    r_prop = prob.step(1.15, solver=cfg)
    assert bool(r_prop.solution.solver_info.converged)
    assert r_prop.crack_extended is True
    assert r_prop.crack.is_curved is True  # Non-collinear kink vertex added!

    # Verify bulk plastic strain (`epbar >= 0`, `max > 0`) was projected cleanly onto new XFEMSpace:
    ep_max = max(
        float(jnp.max(st_b["epbar"]))
        for b, st_b in zip(prob.space.batches, prob.bulk_state)
        if st_b["epbar"].size > 0
    )
    ep_min = min(
        float(jnp.min(st_b["epbar"]))
        for b, st_b in zip(prob.space.batches, prob.bulk_state)
        if st_b["epbar"].size > 0
    )
    assert ep_min >= 0.0 and ep_max > 1.0e-4

    # Also verify `IncrementalProblem` rebinding `XFEMCohesiveContribution` across `update_enrichment`:
    xsp_i0 = XFEMSpace(mesh, n_components=2, enrichments=[CohesiveHeavisideEnrichment(crack0)], level_set=crack0)
    coh_i0 = XFEMCohesiveContribution(xsp_i0, law, crack_level_set=crack0)
    ip = IncrementalProblem(
        xsp_i0,
        OrthotropicPlasticity.isotropic(E=1200.0, nu=0.3, sigma_y0=20.0, H_iso=200.0, dim=2),
        dirichlet_bcs=bcs,
        neumann_bcs=nbcs,
        contributions=[coh_i0],
    )
    sol_i0 = ip.solve(cfg, load_scale=0.9)
    assert bool(sol_i0.solver_info.converged)
    assert _max_cohesive_damage(ip.contrib_states) > 0.0

    crack_i1 = crack0.advance(0.22, direction=[1.0, 0.0])
    ip.update_enrichment([CohesiveHeavisideEnrichment(crack_i1)], level_set=crack_i1)
    sol_i1 = ip.solve(cfg, load_scale=1.0)
    assert bool(sol_i1.solver_info.converged)
    assert _max_cohesive_damage(ip.contrib_states) > 0.0


# ---------------------------------------------------------------------------
# 4. Multi-Step 3D EvolvingCohesiveCrackProblem (`HEXAHEDRON` & `TETRAHEDRON`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cell_kind", ["hex", "tet"])
def test_r2_3d_evolving_cohesive_crack_stationary_and_front_extension(cell_kind: str) -> None:
    """Verify 3D `EvolvingCohesiveCrackProblem` on `HEXAHEDRON` and `TETRAHEDRON`:
    - Stationary 3D front when cohesive opening stays below `opening_threshold`.
    - Cohesive surface extension across 3D elements when opening exceeds `opening_threshold`,
      maintaining Newton equilibrium convergence and cohesive history integrity.
    """
    mesh = (
        box_hex(4, 2, 2, degree=1)
        if cell_kind == "hex"
        else box_tet(3, 2, 2, degree=1)
    )
    phys = LinearElasticity(E=1000.0, nu=0.25, dim=3, formulation="3d")
    law = BilinearCohesiveLaw(
        K_n=2.0e4, K_t=2.0e4, sigma_max=10.0, tau_max=12.0, G_Ic=0.25, G_IIc=0.35, dim=3
    )
    crack3_0 = _make_polyline_crack_3d(
        origin=[0.0, 0.0, 0.513],
        normal=[0.0, 0.0, 1.0],
        e1=[1.0, 0.0, 0.0],
        front_uv=[(0.42, -0.1), (0.42, 0.5), (0.42, 1.1)],
    )
    prop3 = CrackPropagationConfig(
        opening_threshold=5.0e-4,
        extension_length=0.26,
        max_extensions_per_step=1,
    )
    bcs3 = [
        DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 1.0), value=[0.0, 0.0, 0.0])
    ]
    nbcs3 = [
        NeumannBC.on_boundary(mesh, lambda x: np.isclose(x[:, 2], 1.0), [0.0, 0.0, 16.0]),
        NeumannBC.on_boundary(mesh, lambda x: np.isclose(x[:, 2], 0.0), [0.0, 0.0, -16.0]),
    ]

    prob3 = EvolvingCohesiveCrackProblem(
        mesh,
        phys,
        crack3_0,
        law,
        propagation=prop3,
        dirichlet_bcs=bcs3,
        neumann_bcs=nbcs3,
    )
    cfg3 = SolverConfig(
        method="direct", line_search=True, nonlinear_max_iter=30, nonlinear_rtol=1e-9, nonlinear_atol=1e-10
    )

    probe3 = np.array([[0.25, 0.5, 0.513], [0.55, 0.5, 0.513], [0.75, 0.5, 0.513]], dtype=np.float64)
    psi3_0 = crack3_0.evaluate_front_host(probe3)
    area3_0 = _active_interface_area(prob3.space)
    ndofs3_0 = prob3.space.n_dofs

    # Step 1: Sub-threshold load -> strictly stationary 3D front!
    r3_sub = prob3.step(0.015, solver=cfg3)
    assert bool(r3_sub.solution.solver_info.converged)
    assert r3_sub.crack_extended is False and r3_sub.n_extensions == 0
    np.testing.assert_allclose(r3_sub.crack.evaluate_front_host(probe3), psi3_0, rtol=0.0, atol=1e-15)
    assert prob3.space.n_dofs == ndofs3_0

    # Step 2: Super-threshold load -> 3D cohesive crack front advances across elements!
    r3_prop = prob3.step(1.20, solver=cfg3)
    assert bool(r3_prop.solution.solver_info.converged)
    assert r3_prop.crack_extended is True and r3_prop.n_extensions >= 1
    area3_1 = _active_interface_area(prob3.space)
    assert area3_1 > area3_0 + 0.12
    assert prob3.space.n_dofs > ndofs3_0
    # Point (0.55, 0.5, 0.513) was ahead of initial front (`psi > 0`) and is now behind new front (`psi < 0`):
    assert float(psi3_0[1]) > 0.10
    assert float(r3_prop.crack.evaluate_front_host(probe3)[1]) < -0.05
    assert _max_cohesive_damage(prob3.cohesive_state) > 0.01


def test_r2_extract_tip_bulk_stress_samples_post_commit_stress_without_double_stepping() -> None:
    """Regression check (Reviewer Shard 2):
    Verify `extract_tip_bulk_stress_samples` called with post-commit `sol.state` matches
    `sol.compute_derived('stress')` to machine precision without double-stepping viscous or
    lagged damage on both viscous `IsotropicContinuumDamage` and `ChennieMatrixDamage`
    (homogeneous and inside `RegionPhysics`).
    """
    from femx import ChennieMatrixDamage, IsotropicContinuumDamage, RegionPhysics
    from femx.xfem.cohesive_crack import extract_tip_bulk_stress_samples

    mesh = rectangle_quad(4, 3, degree=1).with_regions(
        {"left": lambda c: c[:, 0] < 0.25, "right": lambda c: c[:, 0] >= 0.25}
    )
    crack = EvolvingCrack2D([[-0.02, 0.513], [0.38, 0.513]], is_open_start=True)
    xspace = XFEMSpace(
        mesh, n_components=2, enrichments=[CohesiveHeavisideEnrichment(crack)], level_set=crack
    )
    bcs = [
        DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 0], 1.0), value=[0.0, 0.0]),
        DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 1], 1.0), value=[0.0, 0.012]),
        DirichletBC.from_predicate(mesh, lambda x: np.isclose(x[:, 1], 0.0), value=[0.0, -0.012]),
    ]
    cfg = SolverConfig(method="direct", line_search=True, nonlinear_rtol=1e-10, nonlinear_atol=1e-11)

    visc_iso = IsotropicContinuumDamage(
        E=1000.0,
        nu=0.25,
        kappa_0=2.0e-4,
        kappa_f=5.0e-2,
        softening="linear",
        eta_visc=0.15,
        dt=0.1,
        dim=2,
        formulation="plane_strain",
    )
    chen = ChennieMatrixDamage(
        dim=2,
        formulation="plane_strain",
        E=1500.0,
        nu=0.32,
        eps_t=0.004,
        sigmay_t=25.0,
        mu_visc=0.20,
        dt=0.1,
        event_resolved=True,
    )
    reg_chen = RegionPhysics(
        mesh,
        {
            "left": LinearElasticity(E=5000.0, nu=0.25, dim=2, formulation="plane_strain"),
            "right": chen,
        },
    )

    for model_name, phys in (("viscous_iso", visc_iso), ("chennie", chen), ("region_chennie", reg_chen)):
        prob = XFEMProblem(xspace, phys, dirichlet_bcs=bcs)
        sol = prob.solve(cfg)
        assert bool(sol.solver_info.converged)

        samples = extract_tip_bulk_stress_samples(
            xspace,
            phys,
            sol.u_flat,
            state=sol.state,
            crack=crack,
            h_front=0.35,
            r_factor=3.0,
        )
        assert samples.sigma.shape[0] > 0

        sig_fo = sol.compute_derived("stress")
        # Build lookup (global_cell_id, q_idx) -> stress tensor from `sol.compute_derived("stress")`:
        derived_lookup: dict[tuple[int, int], np.ndarray] = {}
        for batch, bv in zip(xspace.batches, sig_fo.block_values):
            bv_np = np.asarray(bv, dtype=np.float64)
            for row_e, gc in enumerate(batch.global_cell_indices.tolist()):
                for q_i in range(bv_np.shape[1]):
                    derived_lookup[(int(gc), int(q_i))] = bv_np[row_e, q_i]

        expected_sig = np.stack(
            [derived_lookup[(int(gc), int(qi))] for gc, qi in zip(samples.g_cells, samples.q_indices)],
            axis=0,
        )
        np.testing.assert_allclose(
            samples.sigma,
            expected_sig,
            rtol=1e-12,
            atol=1e-12,
            err_msg=f"{model_name}: extract_tip_bulk_stress_samples double-stepped post-commit state!",
        )
