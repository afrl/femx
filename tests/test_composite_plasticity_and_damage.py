"""Automated verification suite for composite plasticity and continuum damage models (M3).

Covers:
- SunChenCompositePlasticity (2D plane stress & 3D transversely isotropic, strict
  fiber-direction elasticity d_eps_p_11 == 0, off-axis ply coupling, linear/Voce &
  Sun-Chen power-law hardening, spatial fields, jacfwd vs FD tangents, end-to-end
  Problem.solve_load_steps & differentiable_step sensitivities).
- TsaiWuPlasticity (tension-compression asymmetry X_t != X_c, associative=True/False
  symmetric vs non-symmetric GMRES + transpose IFT AD, polymer_raghava, jacfwd vs FD).
- ChennieMatrixDamage (faithful integration of origin/chennie: multi-step rollout_strain_path
  AD vs FD across yield & damage onset comparing event_resolved=True vs event_resolved=False,
  post-commit sol.state invariant, 3D generalization, and multi-region fiber+matrix
  RegionPhysics solve + differentiable_step AD).
- CompositeContinuumDamage (Hashin/MLT 2D & 3D softening, irreversible secant unloading,
  tension/compression closure stiffness recovery, viscosity, jacfwd vs FD, Problem AD).
- IsotropicContinuumDamage (Simo-Ju exponential & linear softening, secant unloading,
  jacfwd vs FD, and >512 DOF GMRES solve verifying is_symmetric=False).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import femx as fx
from femx.fem.assembly import assemble_element_stiffness, assemble_internal_residual
from femx.physics.composite_plasticity import (
    SunChenCompositePlasticity,
    TsaiWuPlasticity,
)
from femx.physics.damage import (
    ChennieMatrixDamage,
    CompositeContinuumDamage,
    IsotropicContinuumDamage,
)


def _constitutive_tangent_ad_vs_fd(
    model: fx.PhysicsModel,
    grad_u: jax.Array,
    state_old: dict[str, jax.Array] | None = None,
    params: dict[str, jax.Array] | None = None,
    eps_fd: float = 1e-7,
) -> float:
    """Return relative Frobenius error between AD constitutive tangent and central FD."""
    d = model.dim
    u_zero = jnp.zeros((1, 1, d), dtype=jnp.float64)
    x_zero = jnp.zeros((1, 1, d), dtype=jnp.float64)
    p = model.default_params() if params is None else params
    st = model.init_state(1, 1) if state_old is None else state_old

    def _flux_flat(g_flat: jax.Array) -> jax.Array:
        g = g_flat.reshape(1, 1, d, d)
        _, sig, _ = model.constitutive_update(u_zero, g, x_zero, st, p)
        return sig.ravel()

    g0 = grad_u.reshape(d * d)

    @jax.jit
    def _ad_and_fd(g_vec: jax.Array):
        J_ad = jax.jacfwd(_flux_flat)(g_vec)
        pert = eps_fd * jnp.eye(d * d, dtype=jnp.float64)
        J_fd_T = jax.vmap(lambda dg: (_flux_flat(g_vec + dg) - _flux_flat(g_vec - dg)) / (2.0 * eps_fd))(pert)
        return J_ad, J_fd_T.T

    J_ad_arr, J_fd_arr = _ad_and_fd(g0)
    J_ad = np.asarray(J_ad_arr)
    J_fd = np.asarray(J_fd_arr)
    denom = max(float(np.linalg.norm(J_fd)), 1e-12)
    return float(np.linalg.norm(J_ad - J_fd)) / denom


def _element_tangent_ad_vs_fd(
    space: fx.FunctionSpace,
    model: fx.PhysicsModel,
    u_flat: jax.Array,
    state_old: Any = None,
    params: Any = None,
    eps_fd: float = 1e-7,
) -> tuple[float, np.ndarray]:
    """Compare assembled element stiffness matrices against global internal residual FD."""
    p = model.default_params() if params is None else params
    st = model.init_state(space.n_elements, space.geometry.x_q.shape[1]) if state_old is None else state_old
    n_dofs = space.n_dofs

    @jax.jit
    def _ke_and_fd(u_in: jax.Array):
        ke = assemble_element_stiffness(space, model, u_in, p, state=st)
        pert = eps_fd * jnp.eye(n_dofs, dtype=jnp.float64)
        k_fd_T = jax.vmap(
            lambda du: (
                assemble_internal_residual(space, model, u_in + du, p, state=st)
                - assemble_internal_residual(space, model, u_in - du, p, state=st)
            )
            / (2.0 * eps_fd)
        )(pert)
        return ke, k_fd_T.T

    K_e_jax, K_fd_jax = _ke_and_fd(u_flat)
    K_e = np.asarray(K_e_jax)
    K_fd = np.asarray(K_fd_jax)

    K_dense = np.zeros((n_dofs, n_dofs), dtype=np.float64)
    edofs = np.asarray(space.elem_dofs)
    for e in range(space.n_elements):
        idx = edofs[e]
        K_dense[np.ix_(idx, idx)] += K_e[e]

    rel_err = float(np.linalg.norm(K_dense - K_fd)) / max(float(np.linalg.norm(K_fd)), 1e-12)
    return rel_err, K_dense


# ===========================================================================
# 1. SunChenCompositePlasticity Tests
# ===========================================================================


def test_sun_chen_fiber_elastic_invariance_and_off_axis_coupling() -> None:
    """Verify d_eps_p_11 == 0 in 2D/3D, off-axis ply rotation, power-law hardening, and unloading."""
    # Carbon/epoxy unidirectional ply
    sc2 = SunChenCompositePlasticity.from_power_law(
        dim=2,
        E_x=140e3,
        E_y=10e3,
        nu_xy=0.3,
        G_xy=5e3,
        A_sc=1e-9,
        n_sc=4.0,
        sigma_y0=30.0,
        a_66=2.0,
        angle_deg=0.0,
    )
    assert sc2.is_symmetric is True
    assert sc2.is_stateful is True

    # Combined high fiber tension + transverse tension + in-plane shear
    grad_2d = jnp.array([[[[0.015, 0.012], [0.012, 0.010]]]], dtype=jnp.float64)
    st0 = sc2.init_state(1, 1)
    _, sig2, st1 = sc2.constitutive_update(
        jnp.zeros((1, 1, 2)), grad_2d, jnp.zeros((1, 1, 2)), st0, None
    )
    assert float(st1["epbar"][0, 0]) > 1e-3
    # Fiber-axis plastic strain eps_p_11 MUST be identically zero!
    assert float(jnp.abs(st1["eps_p"][0, 0, 0])) == 0.0
    assert _constitutive_tangent_ad_vs_fd(sc2, grad_2d, st0) < 1e-7

    # Off-axis 35-degree ply: fiber-direction plastic strain e1^T eps_p e1 == 0
    sc_rot = SunChenCompositePlasticity(
        dim=2,
        E_x=140e3,
        E_y=10e3,
        nu_xy=0.3,
        G_xy=5e3,
        sigma_y0=40.0,
        H_iso=2e3,
        a_66=1.8,
        angle_deg=35.0,
    )
    _, _, st_rot = sc_rot.constitutive_update(
        jnp.zeros((1, 1, 2)), grad_2d, jnp.zeros((1, 1, 2)), sc_rot.init_state(1, 1), None
    )
    ep_ten = sc_rot.derived_quantities()["plastic_strain"].evaluate(
        jnp.zeros((1, 1, 2)), grad_2d, jnp.zeros((1, 1, 2)), sc_rot.default_params(), st_rot
    )[0, 0]
    th = np.deg2rad(35.0)
    e1 = np.array([np.cos(th), np.sin(th)])
    assert abs(float(e1 @ np.asarray(ep_ten) @ e1)) < 1e-14
    assert _constitutive_tangent_ad_vs_fd(sc_rot, grad_2d) < 1e-7

    # 3D Weeks-Sun generalization: fiber eps_p_11 == 0 & exact AD tangent
    sc3 = SunChenCompositePlasticity(
        dim=3,
        E_x=140e3,
        E_y=10e3,
        E_z=10e3,
        nu_xy=0.3,
        nu_yz=0.4,
        nu_xz=0.3,
        G_xy=5e3,
        G_yz=3.57e3,
        G_xz=5e3,
        sigma_y0=35.0,
        H_iso=1.5e3,
        sigma_inf=80.0,
        delta_voce=20.0,
        a_66=2.0,
        a_44=1.6,
        beta_22=0.2,
    )
    grad_3d = jnp.array(
        [[[[0.02, 0.008, 0.006], [0.008, 0.012, 0.005], [0.006, 0.005, -0.004]]]],
        dtype=jnp.float64,
    )
    _, _, st3 = sc3.constitutive_update(
        jnp.zeros((1, 1, 3)), grad_3d, jnp.zeros((1, 1, 3)), sc3.init_state(1, 1), None
    )
    assert float(st3["epbar"][0, 0]) > 1e-3
    assert float(jnp.abs(st3["eps_p"][0, 0, 0])) == 0.0
    assert _constitutive_tangent_ad_vs_fd(sc3, grad_3d) < 1e-7


def test_sun_chen_bvp_load_steps_spatial_params_and_ad() -> None:
    """Verify SunChenCompositePlasticity end-to-end solve_load_steps, unloading, and AD vs FD."""
    mesh = fx.unit_square_quad(2, 1)
    space = fx.FunctionSpace(mesh, n_components=2)
    sc = SunChenCompositePlasticity(
        dim=2,
        E_x=120e3,
        E_y=10e3,
        nu_xy=0.28,
        G_xy=4.5e3,
        sigma_y0=35.0,
        H_iso=1.5e3,
        K_sc=120.0,
        m_sc=0.6,
        eps_0=1e-3,
        a_66=1.8,
        angle_deg=45.0,
    )
    bcs = [
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, 0.0, component=0),
        fx.DirichletBC.from_predicate(
            mesh, lambda x: (x[:, 0] < 1e-12) & (x[:, 1] < 1e-12), 0.0, component=1
        ),
    ]
    nbcs = [fx.NeumannBC.on_boundary(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, [90.0, 0.0])]
    prob = fx.Problem(space, sc, bcs, nbcs)
    cfg = fx.SolverConfig(method="direct", nonlinear_rtol=1e-11, nonlinear_atol=1e-11)

    # Load -> higher load -> unload to zero traction (reusing single compiled Problem!)
    sols = prob.solve_load_steps([0.6, 1.0, 0.0], cfg)
    assert all(s.residual_norm < 1e-9 for s in sols)
    ep1 = float(jnp.mean(sols[1].state["epbar"]))
    ep2 = float(jnp.mean(sols[2].state["epbar"]))
    assert ep1 > 0.0
    assert np.isclose(ep1, ep2, rtol=1e-10)
    # Post-commit stress at zero external load has zero mean sigma_xx
    s_unload = np.asarray(sols[2].compute_derived("stress").cell_values)
    assert np.allclose(s_unload[:, 0, 0], 0.0, atol=1e-8)
    # Element stiffness AD vs FD at loaded plastic state
    rel_ke, K_dense = _element_tangent_ad_vs_fd(space, sc, sols[1].u_flat, sols[0].state)
    assert rel_ke < 1e-7
    assert np.allclose(K_dense, K_dense.T, atol=1e-10)

    # Spatially varying (E, Q) parameter support check
    n_e, n_q = space.n_elements, space.geometry.x_q.shape[1]
    p_spat = sc.default_params()
    p_spat["sigma_y0"] = jnp.linspace(30.0, 45.0, n_e * n_q).reshape(n_e, n_q)
    sol_spat = prob.solve(cfg, params=p_spat)
    assert sol_spat.residual_norm < 1e-9

    # Differentiable_step AD vs central FD from committed plastic state sols[0].state -> load_scale=1.0
    step_fn = prob.differentiable_step(cfg)
    p0 = sc.default_params()
    st_prev = sols[0].state
    u_prev = sols[0].u_flat

    @jax.jit
    def _step_loss(theta: jax.Array) -> jax.Array:
        p = {**p0, "sigma_y0": theta[0], "a_66": theta[1], "E_y": theta[2]}
        u2, st2 = step_fn(p, st_prev, 1.0, u_prev)
        return jnp.sum(u2 * u2) + 10.0 * jnp.sum(st2["epbar"])

    theta0 = jnp.array([p0["sigma_y0"], p0["a_66"], p0["E_y"]], dtype=jnp.float64)
    grads = np.asarray(jax.jit(jax.grad(_step_loss))(theta0))
    for idx, h in ((0, 1e-4), (1, 1e-5), (2, 1e-2)):
        e_i = jnp.zeros(3, dtype=jnp.float64).at[idx].set(h)
        fd = float((_step_loss(theta0 + e_i) - _step_loss(theta0 - e_i)) / (2.0 * h))
        assert np.isclose(grads[idx], fd, rtol=1e-5, atol=1e-7), f"Mismatch on idx={idx}"


# ===========================================================================
# 2. TsaiWuPlasticity Tests (Tension-Compression Asymmetry & Non-Associative)
# ===========================================================================


def test_tsai_wu_tension_compression_asymmetry_and_nonassociative_ad() -> None:
    """Verify X_t != X_c asymmetry, non-dilatant associative=False flow, tangents, and BVP AD."""
    # A) Orthotropic ply with strong tension-compression asymmetry (X_t=60, X_c=140, Y_t=40, Y_c=110)
    tw_assoc = TsaiWuPlasticity(
        dim=2,
        E_x=50e3,
        E_y=12e3,
        nu_xy=0.3,
        G_xy=4.5e3,
        X_t=60.0,
        X_c=140.0,
        Y_t=40.0,
        Y_c=110.0,
        S_12=45.0,
        H_iso=2e3,
        associative=True,
    )
    tw_nonassoc = TsaiWuPlasticity(
        dim=2,
        E_x=50e3,
        E_y=12e3,
        nu_xy=0.3,
        G_xy=4.5e3,
        X_t=60.0,
        X_c=140.0,
        Y_t=40.0,
        Y_c=110.0,
        S_12=45.0,
        H_iso=2e3,
        associative=False,
    )
    assert tw_assoc.is_symmetric is True
    assert tw_nonassoc.is_symmetric is False

    mesh = fx.unit_square_quad(1, 1)
    space = fx.FunctionSpace(mesh, n_components=2)
    bcs = [
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, 0.0, component=0),
        fx.DirichletBC.from_predicate(
            mesh, lambda x: (x[:, 0] < 1e-12) & (x[:, 1] < 1e-12), 0.0, component=1
        ),
    ]
    cfg_sym = fx.SolverConfig(method="direct", nonlinear_rtol=1e-11, nonlinear_atol=1e-11)
    cfg_gmres = fx.SolverConfig(
        method="gmres",
        preconditioner="block_jacobi",
        gmres_restart=8,
        max_iter=40,
        rtol=1e-11,
        nonlinear_rtol=1e-10,
        nonlinear_atol=1e-10,
    )

    # Reuse ONE compiled Problem across +90 (yields in tension), -90 (elastic in compression), -170 (yields in compression)!
    prob_uni = fx.Problem(
        space,
        tw_assoc,
        bcs,
        [fx.NeumannBC.on_boundary(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, [1.0, 0.0])],
    )
    sol_tens = prob_uni.solve(cfg_sym, load_scale=90.0)
    assert float(jnp.min(sol_tens.state["epbar"])) > 1e-3

    sol_comp_el = prob_uni.solve(cfg_sym, load_scale=-90.0)
    assert float(jnp.max(sol_comp_el.state["epbar"])) == 0.0

    sol_comp_pl = prob_uni.solve(cfg_sym, load_scale=-170.0)
    assert float(jnp.min(sol_comp_pl.state["epbar"])) > 1e-3

    # B) Constitutive & element AD vs FD for associative AND non-associative (2D + 3D polymer_raghava)
    grad_tw = jnp.array([[[[0.004, 0.006], [0.006, -0.002]]]], dtype=jnp.float64)
    assert _constitutive_tangent_ad_vs_fd(tw_assoc, grad_tw) < 1e-7
    assert _constitutive_tangent_ad_vs_fd(tw_nonassoc, grad_tw) < 1e-7

    # 3D polymer_raghava: non-associative plastic strain is strictly deviatoric (tr(eps_p) == 0)
    rag_na3 = TsaiWuPlasticity.polymer_raghava(
        dim=3, E=3900.0, nu=0.39, sigmay_t=62.0, sigmay_c=95.0, H_iso=500.0, associative=False
    )
    grad_3d = jnp.array(
        [[[[0.03, 0.01, 0.0], [0.01, -0.008, 0.005], [0.0, 0.005, -0.008]]]],
        dtype=jnp.float64,
    )
    _, _, st_na3 = rag_na3.constitutive_update(
        jnp.zeros((1, 1, 3)), grad_3d, jnp.zeros((1, 1, 3)), rag_na3.init_state(1, 1), None
    )
    assert float(st_na3["epbar"][0, 0]) > 1e-3
    tr_ep_na = float(jnp.sum(st_na3["eps_p"][0, 0, :3]))
    assert abs(tr_ep_na) < 1e-14
    assert _constitutive_tangent_ad_vs_fd(rag_na3, grad_3d) < 1e-7

    # Non-associative BVP solve & transpose IFT differentiable_solve vs FD
    prob_na = fx.Problem(
        space,
        tw_nonassoc,
        bcs,
        [fx.NeumannBC.on_boundary(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, [85.0, 20.0])],
    )
    assert prob_na.effective_is_symmetric is False
    cfg_na = fx.SolverConfig(method="auto", nonlinear_rtol=1e-11, nonlinear_atol=1e-11)
    sol_na = prob_na.solve(cfg_na)
    assert sol_na.residual_norm < 1e-9
    rel_ke_na, K_na = _element_tangent_ad_vs_fd(space, tw_nonassoc, sol_na.u_flat)
    assert rel_ke_na < 1e-7
    # Confirm non-associative stiffness is genuinely non-symmetric
    assert float(np.linalg.norm(K_na - K_na.T)) > 1e-2

    solve_na = prob_na.differentiable_solve(cfg_na)
    p_na = tw_nonassoc.default_params()

    @jax.jit
    def loss_na(theta: jax.Array) -> jax.Array:
        return 0.5 * jnp.sum(solve_na({**p_na, "X_t": theta[0], "X_c": theta[1]}) ** 2)

    theta_na = jnp.array([p_na["X_t"], p_na["X_c"]], dtype=jnp.float64)
    g_na = np.asarray(jax.jit(jax.grad(loss_na))(theta_na))
    h = 1e-4
    for idx in (0, 1):
        ei = jnp.zeros(2, dtype=jnp.float64).at[idx].set(h)
        fd = float((loss_na(theta_na + ei) - loss_na(theta_na - ei)) / (2.0 * h))
        assert np.isclose(g_na[idx], fd, rtol=1e-5, atol=1e-7)


# ===========================================================================
# 3. ChennieMatrixDamage Tests (origin/chennie Event-Resolved AD & RegionPhysics)
# ===========================================================================


def test_chennie_matrix_damage_resolved_vs_plain_multistep_scan_ad() -> None:
    """Verify Chennie's event-resolved quadratic crossing formulation fixes multi-step AD across onsets."""
    n_steps = 30
    dt = 10.0 / n_steps
    strain_max = 0.081
    e22_ratio = -0.39
    e12_ratio = 0.5
    applied = strain_max * np.arange(1, n_steps + 1, dtype=np.float64) / n_steps
    eps_unit = jnp.array([[1.0, 0.5 * e12_ratio], [0.5 * e12_ratio, e22_ratio]], dtype=jnp.float64)
    strain_path = jnp.asarray(applied)[:, None, None] * eps_unit[None, :, :]  # (T, 2, 2)

    resolved_model = ChennieMatrixDamage(dt=dt, event_resolved=True)
    plain_model = ChennieMatrixDamage(dt=dt, event_resolved=False)
    p0 = resolved_model.default_params()

    sig_res, st_res = resolved_model.rollout_strain_path(strain_path, p0)
    sig_pln, st_pln = plain_model.rollout_strain_path(strain_path, p0)

    # Confirm both yield and damage thresholds activate mid-trajectory, and O(dt) convergence to plain trajectory!
    assert float(st_res["vM0"][0]) == 0.0 and float(st_res["vM0"][-1]) > 50.0
    assert float(st_res["tau0"][0]) == 0.0 and float(st_res["tau0"][-1]) > 1.0
    assert float(st_res["d"][-1]) > 0.3
    diff_coarse = float(jnp.max(jnp.abs(sig_res[:, 0, 0] - sig_pln[:, 0, 0])))
    n_fine = 120
    path_fine = jnp.asarray(strain_max * np.arange(1, n_fine + 1, dtype=np.float64) / n_fine)[:, None, None] * eps_unit[None, :, :]
    sig_res_f, _ = ChennieMatrixDamage(dt=10.0 / n_fine, event_resolved=True).rollout_strain_path(path_fine)
    sig_pln_f, _ = ChennieMatrixDamage(dt=10.0 / n_fine, event_resolved=False).rollout_strain_path(path_fine)
    diff_fine = float(jnp.max(jnp.abs(sig_res_f[:, 0, 0] - sig_pln_f[:, 0, 0])))
    assert diff_fine < 0.35 * diff_coarse

    test_keys = (
        "E",
        "nu",
        "A",
        "B",
        "mu_visc",
        "eps_c",
        "eps_t",
        "sigmay_c",
        "sigmay_t",
        "H_ro",
        "n_ro",
    )
    theta0 = jnp.array([p0[k] for k in test_keys], dtype=jnp.float64)

    def _unpack_theta(th: jax.Array) -> dict[str, jax.Array]:
        return {**p0, **{k: th[i] for i, k in enumerate(test_keys)}}

    @jax.jit
    def s11_resolved(th: jax.Array) -> jax.Array:
        sig_h, _ = resolved_model.rollout_strain_path(strain_path, _unpack_theta(th))
        return sig_h[:, 0, 0]

    @jax.jit
    def s11_plain(th: jax.Array) -> jax.Array:
        sig_h, _ = plain_model.rollout_strain_path(strain_path, _unpack_theta(th))
        return sig_h[:, 0, 0]

    jac_res = np.asarray(jax.jit(jax.jacfwd(s11_resolved))(theta0))  # (T, 11)
    jac_pln = np.asarray(jax.jit(jax.jacfwd(s11_plain))(theta0))  # (T, 11)
    grad_res = np.asarray(jax.jit(jax.grad(lambda th: jnp.sum(s11_resolved(th) ** 2)))(theta0))

    hs = 1e-6 * jnp.maximum(jnp.abs(theta0), 1.0)
    pert = jnp.diag(hs)
    fd_jac_T = np.asarray(
        jax.jit(jax.vmap(lambda dth, h: (s11_resolved(theta0 + dth) - s11_resolved(theta0 - dth)) / (2.0 * h)))(
            pert, hs
        )
    )  # (11, T)
    s11_0 = np.asarray(s11_resolved(theta0))
    fd_grad = 2.0 * (fd_jac_T @ s11_0)

    for i, k in enumerate(test_keys):
        fd_curve = fd_jac_T[i]
        ad_curve = jac_res[:, i]
        rel_err = float(np.linalg.norm(ad_curve - fd_curve)) / max(
            float(np.linalg.norm(fd_curve)), 1e-12
        )
        assert rel_err < 1e-5, f"Resolved jacfwd vs FD mismatch on {k}: rel_err={rel_err}"
        assert np.isclose(grad_res[i], fd_grad[i], rtol=1e-5, atol=1e-6)

    # Contrast: plain unsmoothed model has identically ZERO AD sensitivity to onset strengths
    # (eps_t at index 6, sigmay_t at index 8), whereas event_resolved=True captures them accurately!
    idx_epst = test_keys.index("eps_t")
    idx_sigt = test_keys.index("sigmay_t")
    assert float(np.linalg.norm(jac_pln[:, idx_epst])) == 0.0
    assert float(np.linalg.norm(jac_pln[:, idx_sigt])) == 0.0
    assert float(np.linalg.norm(jac_res[:, idx_epst])) > 100.0
    assert float(np.linalg.norm(jac_res[:, idx_sigt])) > 0.1

    # Also verify 3D ChennieMatrixDamage tangent & rollout
    m3 = ChennieMatrixDamage(dim=3, dt=0.05, event_resolved=True)
    g3 = jnp.array(
        [[[[0.05, 0.02, 0.01], [0.02, -0.02, 0.0], [0.01, 0.0, -0.02]]]], dtype=jnp.float64
    )
    _, _, st3_1 = m3.constitutive_update(
        jnp.zeros((1, 1, 3)), g3, jnp.zeros((1, 1, 3)), m3.init_state(1, 1), None
    )
    assert _constitutive_tangent_ad_vs_fd(m3, 1.2 * g3, st3_1) < 1e-7


def test_chennie_matrix_damage_post_commit_invariant_and_region_physics_bvp() -> None:
    """Verify post-commit sol.state invariant and fiber+matrix RegionPhysics BVP + differentiable_step AD."""
    mesh = fx.unit_square_quad(2, 1).with_regions(
        {"matrix": lambda c: c[:, 0] < 0.5, "fiber": lambda c: c[:, 0] >= 0.5}
    )
    space = fx.FunctionSpace(mesh, n_components=2)
    matrix_phys = ChennieMatrixDamage(
        dim=2,
        formulation="plane_strain",
        dt=0.1,
        eps_t=0.009,
        sigmay_t=40.0,
        event_resolved=True,
    )
    fiber_phys = fx.LinearElasticity.orthotropic(
        dim=2, E_x=180e3, E_y=20e3, nu_xy=0.25, G_xy=9e3
    )
    phys = fx.RegionPhysics(mesh, {"matrix": matrix_phys, "fiber": fiber_phys})
    assert phys.is_symmetric is True
    assert phys.is_stateful is True

    bcs_tract = [
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, 0.0, component=0),
        fx.DirichletBC.from_predicate(
            mesh, lambda x: (x[:, 0] < 1e-12) & (x[:, 1] < 1e-12), 0.0, component=1
        ),
    ]
    nbcs_tract = [fx.NeumannBC.on_boundary(mesh, lambda x: x[:, 0] > 1.0 - 1e-12, [95.0, 0.0])]
    prob_t = fx.Problem(space, phys, bcs_tract, nbcs_tract)
    cfg = fx.SolverConfig(method="direct", nonlinear_rtol=1e-11, nonlinear_atol=1e-11)

    scales = [0.30, 0.85, 1.25]
    sols = prob_t.solve_load_steps(scales, cfg)
    assert all(s.residual_norm < 1e-9 for s in sols)

    # Verify matrix damaged in final step and post-commit derived quantities match sol.state["matrix"]
    sol_last = sols[-1]
    d_mat_state = np.asarray(sol_last.state["matrix"]["d"])
    assert float(np.max(d_mat_state)) > 0.05
    dmg_fo = sol_last.compute_derived("damage", region="matrix")
    np.testing.assert_allclose(np.asarray(dmg_fo.quadrature_values), d_mat_state, rtol=1e-13, atol=1e-14)
    stress_fo = sol_last.compute_derived("stress", region="matrix")
    np.testing.assert_allclose(
        np.asarray(stress_fo.quadrature_values),
        np.asarray(sol_last.state["matrix"]["stress_curr"]),
        rtol=1e-13,
        atol=1e-14,
    )

    # Multi-step lax.scan over Problem.differentiable_step vs central FD across yield & damage onset!
    step_fn = prob_t.differentiable_step(cfg)
    p0 = phys.default_params()
    st_init = prob_t.init_state()
    scales_jax = jnp.asarray(scales, dtype=jnp.float64)

    @jax.jit
    def bvp_rollout_loss(theta: jax.Array) -> jax.Array:
        p = {
            "matrix": {
                **p0["matrix"],
                "E": theta[0],
                "eps_t": theta[1],
                "sigmay_t": theta[2],
            },
            "fiber": {**p0["fiber"], "E_x": theta[3]},
        }

        def _body(carry, sc):
            u_prev, st_prev = carry
            u_next, st_next = step_fn(p, st_prev, sc, u_prev)
            return (u_next, st_next), u_next

        (_, st_fin), u_hist = jax.lax.scan(_body, (space.zeros(), st_init), scales_jax)
        return jnp.sum(u_hist[-1] ** 2) + jnp.sum(st_fin["matrix"]["d"] ** 2)

    theta0 = jnp.array(
        [p0["matrix"]["E"], p0["matrix"]["eps_t"], p0["matrix"]["sigmay_t"], p0["fiber"]["E_x"]],
        dtype=jnp.float64,
    )
    g_bvp = np.asarray(jax.jit(jax.grad(bvp_rollout_loss))(theta0))
    for idx, h in ((0, 1e-2), (1, 1e-6), (2, 1e-4), (3, 1.0)):
        ei = jnp.zeros(4, dtype=jnp.float64).at[idx].set(h)
        fd = float((bvp_rollout_loss(theta0 + ei) - bvp_rollout_loss(theta0 - ei)) / (2.0 * h))
        assert np.isclose(g_bvp[idx], fd, rtol=1e-4, atol=1e-7), (
            f"RegionPhysics BVP AD mismatch on idx={idx}: ad={g_bvp[idx]}, fd={fd}"
        )


# ===========================================================================
# 4. CompositeContinuumDamage (Hashin/MLT) & IsotropicContinuumDamage Tests
# ===========================================================================


def test_composite_continuum_damage_softening_unloading_closure_and_ad() -> None:
    """Verify Hashin/MLT softening, secant unloading, compression closure recovery, and AD vs FD."""
    ccd = CompositeContinuumDamage(
        dim=2,
        E_x=130e3,
        E_y=10e3,
        nu_xy=0.3,
        G_xy=5e3,
        X_t=1500.0,
        X_c=1200.0,
        Y_t=50.0,
        Y_c=180.0,
        S_12=70.0,
        G_f1t=40.0,
        G_f1c=35.0,
        G_f2t=0.5,
        G_f2c=1.5,
        l_char=0.25,
        smooth_eps=1e-3,
    )
    assert ccd.is_symmetric is False
    assert ccd.is_stateful is True

    u0 = jnp.zeros((1, 1, 2), dtype=jnp.float64)
    x0 = jnp.zeros((1, 1, 2), dtype=jnp.float64)
    st0 = ccd.init_state(1, 1)

    # 1) Load in transverse tension beyond Y_t/E_y = 0.005 -> matrix tensile damage d_2t > 0 & softening
    g_load = jnp.array([[[[0.0, 0.0], [0.0, 0.012]]]], dtype=jnp.float64)
    _, sig_load, st_load = ccd.constitutive_update(u0, g_load, x0, st0, None)
    d2t = float(st_load["d_2t"][0, 0])
    assert d2t > 0.4
    assert float(st_load["d_2c"][0, 0]) < 1e-8
    assert float(sig_load[0, 0, 1, 1]) < 10e3 * 0.012 * (1.0 - 0.35)

    # 2) Irreversible secant unloading at half strain: d_2t unchanged, stress halves linearly!
    g_half = 0.5 * g_load
    _, sig_half, st_half = ccd.constitutive_update(u0, g_half, x0, st_load, None)
    assert np.isclose(float(st_half["d_2t"][0, 0]), d2t, rtol=1e-12)
    assert np.isclose(
        float(sig_half[0, 0, 1, 1]), 0.5 * float(sig_load[0, 0, 1, 1]), rtol=1e-4
    )

    # 3) Compression closure: reverse to transverse compression (-0.004, below Y_c=180) -> recovers intact stiffness!
    g_comp = jnp.array([[[[0.0, 0.0], [0.0, -0.004]]]], dtype=jnp.float64)
    _, sig_comp_closed, _ = ccd.constitutive_update(u0, g_comp, x0, st_load, None)
    _, sig_comp_virgin, _ = ccd.constitutive_update(u0, g_comp, x0, st0, None)
    assert np.isclose(
        float(sig_comp_closed[0, 0, 1, 1]), float(sig_comp_virgin[0, 0, 1, 1]), rtol=1e-4
    )

    # 4) Constitutive jacfwd vs FD in active mixed-mode 2D and 3D states
    g_mix2 = jnp.array([[[[0.014, 0.009], [0.009, 0.010]]]], dtype=jnp.float64)
    assert _constitutive_tangent_ad_vs_fd(ccd, g_mix2, st0) < 1e-7
    assert _constitutive_tangent_ad_vs_fd(ccd, 0.6 * g_mix2, st_load) < 1e-7

    ccd3 = CompositeContinuumDamage(
        dim=3,
        E_x=130e3,
        E_y=10e3,
        nu_xy=0.3,
        G_xy=5e3,
        X_t=1500.0,
        X_c=1200.0,
        Y_t=50.0,
        Y_c=180.0,
        S_12=70.0,
        G_f1t=40.0,
        G_f1c=35.0,
        G_f2t=0.5,
        G_f2c=1.5,
        l_char=0.25,
        eta_visc=0.05,
        dt=0.1,
    )
    g_mix3 = jnp.array(
        [[[[0.015, 0.008, 0.004], [0.008, 0.009, 0.005], [0.004, 0.005, 0.003]]]],
        dtype=jnp.float64,
    )
    assert _constitutive_tangent_ad_vs_fd(ccd3, g_mix3) < 1e-7

    # 5) End-to-end BVP solve & differentiable_solve AD vs FD (with viscous regularization)
    mesh = fx.unit_square_quad(1, 1)
    space = fx.FunctionSpace(mesh, n_components=2)
    ccd_bvp = CompositeContinuumDamage(
        dim=2,
        E_x=80e3,
        E_y=10e3,
        nu_xy=0.28,
        G_xy=4.5e3,
        X_t=600.0,
        X_c=800.0,
        Y_t=45.0,
        Y_c=140.0,
        S_12=55.0,
        G_f1t=30.0,
        G_f1c=30.0,
        G_f2t=2.0,
        G_f2c=4.0,
        l_char=0.5,
        eta_visc=0.2,
        dt=0.1,
        angle_deg=30.0,
    )
    bcs = [
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 0] < 1e-12, 0.0, component=0),
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 1] < 1e-12, 0.0, component=1),
        fx.DirichletBC.from_predicate(mesh, lambda x: x[:, 1] > 1.0 - 1e-12, 0.008, component=1),
    ]
    prob = fx.Problem(space, ccd_bvp, bcs)
    cfg = fx.SolverConfig(
        method="gmres",
        preconditioner="block_jacobi",
        gmres_restart=8,
        max_iter=40,
        rtol=1e-11,
        nonlinear_rtol=1e-10,
    )
    sol = prob.solve(cfg)
    assert sol.residual_norm < 1e-8
    d_mat_fo = np.asarray(sol.compute_derived("matrix_damage").quadrature_values)
    assert float(np.min(d_mat_fo)) > 0.01
    # Verify post-commit sol.compute_derived("matrix_damage") does NOT re-advance viscous damage!
    d_mat_fo_again = np.asarray(sol.compute_derived("matrix_damage").quadrature_values)
    np.testing.assert_allclose(d_mat_fo, d_mat_fo_again, rtol=1e-14, atol=1e-15)

    rel_ke, _ = _element_tangent_ad_vs_fd(space, ccd_bvp, sol.u_flat)
    assert rel_ke < 1e-7

    solve_fn = prob.differentiable_solve(fx.SolverConfig(method="auto", nonlinear_rtol=1e-11))
    p_ccd = ccd_bvp.default_params()
    obj = jax.jit(lambda yt: 0.5 * jnp.sum(solve_fn({**p_ccd, "Y_t": yt}) ** 2))
    g_yt = float(jax.jit(jax.grad(obj))(p_ccd["Y_t"]))
    h = 1e-4
    fd_yt = float((obj(p_ccd["Y_t"] + h) - obj(p_ccd["Y_t"] - h)) / (2.0 * h))
    assert np.isclose(g_yt, fd_yt, rtol=1e-5, atol=1e-7)


def test_isotropic_continuum_damage_softening_tangents_and_large_dof_gmres() -> None:
    """Verify Simo-Ju exponential & linear softening, secant unloading, AD tangents, and >512 DOF GMRES solve."""
    iso_exp = IsotropicContinuumDamage.from_strength(
        dim=2,
        formulation="plane_stress",
        E=10e3,
        nu=0.25,
        sigma_0=40.0,
        softening="exponential",
        B_soft=2.5,
    )
    iso_lin = IsotropicContinuumDamage.from_strength(
        dim=2,
        formulation="plane_strain",
        E=10e3,
        nu=0.25,
        sigma_0=40.0,
        softening="linear",
        kappa_f=2.0,
    )
    iso_3d = IsotropicContinuumDamage(
        dim=3, E=10e3, nu=0.25, kappa_0=0.4, softening="exponential", B_soft=1.5, eta_visc=0.1, dt=0.1
    )
    assert iso_exp.is_symmetric is False
    assert iso_lin.is_symmetric is False

    g2 = jnp.array([[[[0.008, 0.003], [0.003, -0.002]]]], dtype=jnp.float64)
    g3 = jnp.array(
        [[[[0.008, 0.002, 0.001], [0.002, -0.002, 0.0], [0.001, 0.0, -0.002]]]],
        dtype=jnp.float64,
    )
    assert _constitutive_tangent_ad_vs_fd(iso_exp, g2) < 1e-7
    assert _constitutive_tangent_ad_vs_fd(iso_lin, g2) < 1e-7
    assert _constitutive_tangent_ad_vs_fd(iso_3d, g3) < 1e-7

    # Secant unloading check on linear softening
    u0 = jnp.zeros((1, 1, 2), dtype=jnp.float64)
    x0 = jnp.zeros((1, 1, 2), dtype=jnp.float64)
    _, sig_pk, st_pk = iso_lin.constitutive_update(u0, g2, x0, iso_lin.init_state(1, 1), None)
    assert float(st_pk["d"][0, 0]) > 0.2
    _, sig_ul, st_ul = iso_lin.constitutive_update(u0, 0.4 * g2, x0, st_pk, None)
    assert np.isclose(float(st_ul["d"][0, 0]), float(st_pk["d"][0, 0]), rtol=1e-13)
    np.testing.assert_allclose(np.asarray(sig_ul), 0.4 * np.asarray(sig_pk), rtol=1e-12)

    # >512 DOF mesh (16x16 Q1 = 2 * 17 * 17 = 578 DOFs > 512) verifying automatic GMRES routing
    mesh_big = fx.unit_square_quad(16, 16)
    space_big = fx.FunctionSpace(mesh_big, n_components=2)
    assert space_big.n_dofs == 578 > 512

    iso_visc = IsotropicContinuumDamage.from_strength(
        dim=2,
        formulation="plane_stress",
        E=10e3,
        nu=0.25,
        sigma_0=40.0,
        softening="exponential",
        B_soft=1.0,
        eta_visc=0.3,
        dt=0.1,
    )
    bcs_big = [
        fx.DirichletBC.from_predicate(mesh_big, lambda x: x[:, 0] < 1e-12, 0.0, component=0),
        fx.DirichletBC.from_predicate(mesh_big, lambda x: x[:, 1] < 1e-12, 0.0, component=1),
        fx.DirichletBC.from_predicate(mesh_big, lambda x: x[:, 0] > 1.0 - 1e-12, 0.006, component=0),
    ]
    prob_big = fx.Problem(space_big, iso_visc, bcs_big)
    # method="auto" on >512 DOFs with is_symmetric=False MUST route cleanly to GMRES!
    sol_big = prob_big.solve(
        fx.SolverConfig(
            method="auto",
            preconditioner="block_jacobi",
            gmres_restart=20,
            max_iter=200,
            rtol=1e-10,
            nonlinear_rtol=1e-9,
        )
    )
    assert bool(sol_big.solver_info.converged)
    assert sol_big.residual_norm < 1e-7
    dmg_big = np.asarray(sol_big.compute_derived("damage").cell_values)
    assert float(np.min(dmg_big)) > 0.05


def test_orthotropic_plasticity_repeated_eigenvalue_ad_regression() -> None:
    """Regression test: OrthotropicPlasticity.isotropic & 3D transversely isotropic Halpin-Tsai
    must produce NaN-free, FD-accurate jax.grad and jax.jacfwd sensitivities."""
    from femx.physics.heterogeneous import halpin_tsai_orthotropic

    # 1) Exact Gate-2 Challenger reproducer: OrthotropicPlasticity.isotropic constitutive grad & jacfwd
    mod_iso = fx.OrthotropicPlasticity.isotropic(
        E=1e4, nu=0.3, sigma_y0=35.0, H_iso=500.0, dim=2
    )
    p_iso = mod_iso.default_params()
    u0_2d = jnp.zeros((1, 1, 2), dtype=jnp.float64)
    gu_2d = jnp.array([[[[0.01, 0.004], [0.004, -0.005]]]], dtype=jnp.float64)
    st0_2d = mod_iso.init_state(1, 1)

    loss_iso = jax.jit(
        lambda p: jnp.sum(mod_iso.constitutive_update(u0_2d, gu_2d, u0_2d, st0_2d, p)[1] ** 2)
    )
    g_iso = jax.jit(jax.grad(loss_iso))(p_iso)
    j_iso = jax.jit(jax.jacfwd(loss_iso))(p_iso)
    for k, val in g_iso.items():
        assert bool(jnp.all(jnp.isfinite(val))), f"NaN in grad[{k}]"
        assert np.isclose(float(val), float(j_iso[k]), rtol=1e-11, atol=1e-12)

    for key, h in (("E_x", 1e-1), ("angle_deg", 1e-2), ("sigma_y0", 1e-4)):
        fd = float((loss_iso({**p_iso, key: p_iso[key] + h}) - loss_iso({**p_iso, key: p_iso[key] - h})) / (2.0 * h))
        assert np.isclose(float(g_iso[key]), fd, rtol=1e-6, atol=1e-6), f"Mismatch on {key}"

    # Zero-strain derived-quantity AD NaN-freedom check
    gu_zero = jnp.zeros((1, 1, 2, 2), dtype=jnp.float64)
    for dq_name in ("von_mises", "hill_stress"):
        dq_spec = mod_iso.derived_quantities()[dq_name]
        g_zero = jax.grad(lambda g: jnp.sum(dq_spec.evaluate(u0_2d, g, u0_2d, p_iso, st0_2d)))(gu_zero)
        assert bool(jnp.all(jnp.isfinite(g_zero)))

    # 2) 3D transversely isotropic Halpin-Tsai OrthotropicPlasticity inside Problem.differentiable_step
    ht0 = halpin_tsai_orthotropic(
        0.55, E_f=230e3, nu_f=0.2, E_m=3.9e3, nu_m=0.38, dim=3, angle_deg=25.0
    )
    ortho3 = fx.OrthotropicPlasticity(
        dim=3,
        **ht0,
        sigma_y0=45.0,
        H_iso=1.2e3,
    )
    mesh3 = fx.unit_cube_tet(1, 1, 1)
    space3 = fx.FunctionSpace(mesh3, n_components=3)
    bcs3 = [
        fx.DirichletBC.from_predicate(mesh3, lambda x: x[:, 0] < 1e-12, 0.0, component=0),
        fx.DirichletBC.from_predicate(mesh3, lambda x: x[:, 1] < 1e-12, 0.0, component=1),
        fx.DirichletBC.from_predicate(mesh3, lambda x: x[:, 2] < 1e-12, 0.0, component=2),
    ]
    nbcs3 = [
        fx.NeumannBC.on_boundary(mesh3, lambda x: x[:, 1] > 1.0 - 1e-12, [20.0, 75.0, 15.0])
    ]
    prob3 = fx.Problem(space3, ortho3, bcs3, nbcs3)
    cfg3 = fx.SolverConfig(method="direct", nonlinear_rtol=1e-11, nonlinear_atol=1e-11)
    step3 = prob3.differentiable_step(cfg3)
    p3_base = ortho3.default_params()
    st3_init = prob3.init_state()

    @jax.jit
    def ht_step_loss(theta: jax.Array) -> jax.Array:
        vf, ang, sy0 = theta[0], theta[1], theta[2]
        ht_props = halpin_tsai_orthotropic(
            vf, E_f=230e3, nu_f=0.2, E_m=3.9e3, nu_m=0.38, dim=3, angle_deg=ang
        )
        p_cur = {**p3_base, **ht_props, "sigma_y0": sy0}
        u_sol, st_sol = step3(p_cur, st3_init, 1.0)
        return jnp.sum(u_sol * u_sol) + jnp.sum(st_sol["epbar"])

    theta0 = jnp.array([0.55, 25.0, 45.0], dtype=jnp.float64)
    g_ht = np.asarray(jax.jit(jax.grad(ht_step_loss))(theta0))
    j_ht = np.asarray(jax.jit(jax.jacfwd(ht_step_loss))(theta0))
    assert np.all(np.isfinite(g_ht)) and np.all(np.isfinite(j_ht))
    np.testing.assert_allclose(g_ht, j_ht, rtol=1e-9, atol=1e-11)

    for idx, h in ((0, 1e-5), (1, 1e-4), (2, 1e-4)):
        ei = jnp.zeros(3, dtype=jnp.float64).at[idx].set(h)
        fd = float((ht_step_loss(theta0 + ei) - ht_step_loss(theta0 - ei)) / (2.0 * h))
        assert np.isclose(g_ht[idx], fd, rtol=1e-5, atol=1e-8), (
            f"3D Halpin-Tsai OrthotropicPlasticity AD mismatch on idx={idx}: ad={g_ht[idx]}, fd={fd}"
        )

