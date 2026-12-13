"""Comprehensive tests for M4: Cohesive Zone Elements & Standard + ML Traction-Separation Laws.

Covers:
- Standard TSLs: BilinearCohesiveLaw (BK mixed-mode), ExponentialCohesiveLaw, TrapezoidalCohesiveLaw
- Machine-learned TSLs: MLTractionSeparationLaw (.mlp, potential, direct traction) &
  MockMLTractionSeparationLaw (.from_exponential, .from_law)
- Mode I, Mode II, and Benzeggagh-Kenane mixed-mode fracture energy dissipation
- Irreversible secant unloading/reloading, compression penalty resistance, and viscous post-commit state
- Exact vmap(jacfwd) constitutive and element tangents vs central finite differences
- 2D (Line2, Line3) and 3D (Tri3, Quad4) CohesiveInterface & insert_cohesive_interface
  (point-wise node pairing, SO(D) frames, rigid-body invariance, facet_tags remapping,
  lobatto & gauss quadrature, reference & corotational kinematics)
- End-to-end Problem.solve, solve_load_steps, matrix-free solves, and differentiable_solve /
  differentiable_step sensitivities wrt cohesive and bulk parameters
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import femx as fx
from femx.cohesive import (
    BilinearCohesiveLaw,
    CohesiveInterface,
    ExponentialCohesiveLaw,
    MLTractionSeparationLaw,
    MockMLTractionSeparationLaw,
    TractionSeparationLaw,
    TrapezoidalCohesiveLaw,
    insert_cohesive_interface,
)


def _rollout_law_path(
    law: TractionSeparationLaw,
    delta_path: np.ndarray,
    params=None,
) -> tuple[np.ndarray, Any]:
    """Evaluate a TSL sequentially along ``delta_path`` of shape ``(T, D)`` via ``jax.lax.scan``."""
    d_seq = jnp.asarray(delta_path, dtype=jnp.float64)[:, None, None, :]
    st_init = law.init_state(1, 1)

    if law.is_stateful:
        def _scan_body(st, d_step):
            t_out, st_next = law.evaluate(d_step, st, params)
            return st_next, t_out[0, 0]

        st_final, t_seq = jax.jit(lambda s0, ds: jax.lax.scan(_scan_body, s0, ds))(st_init, d_seq)
        return np.asarray(t_seq, dtype=np.float64), st_final

    t_all, _ = jax.jit(lambda db: law.evaluate(db, None, params))(
        jnp.asarray(delta_path, dtype=jnp.float64)[:, None, :]
    )
    return np.asarray(t_all[:, 0, :], dtype=np.float64), None


def _fd_law_tangent_batch(
    law: TractionSeparationLaw,
    delta_pts: np.ndarray,
    state=None,
    params=None,
    eps: float = 1.0e-7,
) -> np.ndarray:
    """Vectorized central finite-difference constitutive tangents at ``delta_pts`` of shape ``(P, D)``."""
    pts = np.asarray(delta_pts, dtype=np.float64)
    n_p, dim = pts.shape
    eye = np.eye(dim, dtype=np.float64) * eps
    # Build (2 * dim, n_p, dim) perturbed batch -> evaluate in ONE vectorized call!
    plus = pts[None, :, :] + eye[:, None, :]
    minus = pts[None, :, :] - eye[:, None, :]
    d_all = jnp.asarray(np.concatenate([plus, minus], axis=0), dtype=jnp.float64)  # (2*D, P, D)
    if state is not None and law.is_stateful:
        st_rep = jax.tree_util.tree_map(
            lambda leaf: jnp.broadcast_to(leaf, (2 * dim, n_p)),
            state,
        )
    else:
        st_rep = None
    t_all, _ = law.evaluate(d_all, st_rep, params)
    t_np = np.asarray(t_all, dtype=np.float64)  # (2*D, P, D)
    # J[p, i, j] = (t_plus[j, p, i] - t_minus[j, p, i]) / (2 * eps)
    diff = (t_np[:dim] - t_np[dim:]) / (2.0 * eps)  # (D_col, P, D_row)
    return np.transpose(diff, (1, 2, 0))


# ---------------------------------------------------------------------------
# 1. Constitutive Law Validation, Fracture Energy, Unloading, & Tangents
# ---------------------------------------------------------------------------


def test_cohesive_law_parameter_validation_and_flags():
    """Verify input validation and solver routing flags across TSLs."""
    for law in (
        BilinearCohesiveLaw(),
        ExponentialCohesiveLaw(),
        ExponentialCohesiveLaw(irreversible=False),
        TrapezoidalCohesiveLaw(),
        MockMLTractionSeparationLaw.from_exponential(),
    ):
        assert isinstance(law, TractionSeparationLaw)
        assert law.is_symmetric is False

    # Bilinear invalid fracture energy (delta_f <= delta_0)
    with pytest.raises(ValueError, match="Mode-I"):
        BilinearCohesiveLaw(K_n=100.0, sigma_max=50.0, G_Ic=5.0)  # df=0.2 < d0=0.5
    with pytest.raises(ValueError, match="Mode-II"):
        BilinearCohesiveLaw(K_n=1e5, K_t=100.0, sigma_max=10.0, tau_max=50.0, G_Ic=1.0, G_IIc=5.0)

    # Trapezoidal invalid separation ordering
    with pytest.raises(ValueError, match="delta_1 < delta_2 < delta_f"):
        TrapezoidalCohesiveLaw(delta_1=0.01, delta_2=0.005, delta_f=0.02)
    with pytest.raises(ValueError, match="delta_1 < delta_2 < delta_f"):
        TrapezoidalCohesiveLaw(delta_1=0.005, delta_2=0.02, delta_f=0.02)

    # Exponential from_fracture_energy relation G_c = e * sigma_c * delta_c
    exp_law = ExponentialCohesiveLaw.from_fracture_energy(sigma_c=40.0, G_c=0.8, beta=1.2, dim=3)
    assert exp_law.dim == 3
    assert math.isclose(exp_law.G_c, 0.8, rel_tol=1e-14)
    assert math.isclose(float(exp_law.default_params()["delta_c"]), 0.8 / (math.e * 40.0), rel_tol=1e-14)


def test_bilinear_mode_i_mode_ii_and_bk_mixed_mode_fracture_energy():
    """Verify Mode-I, Mode-II, and BK mixed-mode dissipated energy int t . d(delta) == G_c (< 1%)."""
    K_n, K_t = 2.0e5, 1.5e5
    sigma_max, tau_max = 30.0, 50.0
    G_Ic, G_IIc = 0.25, 0.85
    eta_bk = 1.6
    law_2d = BilinearCohesiveLaw(
        K_n=K_n,
        K_t=K_t,
        sigma_max=sigma_max,
        tau_max=tau_max,
        G_Ic=G_Ic,
        G_IIc=G_IIc,
        eta_bk=eta_bk,
        max_damage=1.0,
        dim=2,
    )

    # Pure Mode I
    dnf = 2.0 * G_Ic / sigma_max
    s_i = np.linspace(0.0, 1.15 * dnf, 4000)
    path_i = np.column_stack([s_i, np.zeros_like(s_i)])
    t_i, _ = _rollout_law_path(law_2d, path_i)
    work_i = np.trapezoid(t_i[:, 0], s_i)
    assert abs(work_i - G_Ic) / G_Ic < 1.0e-3
    assert abs(np.max(t_i[:, 0]) - sigma_max) / sigma_max < 2.0e-3

    # Pure Mode II
    dtf = 2.0 * G_IIc / tau_max
    s_ii = np.linspace(0.0, 1.15 * dtf, 4000)
    path_ii = np.column_stack([np.zeros_like(s_ii), s_ii])
    t_ii, _ = _rollout_law_path(law_2d, path_ii)
    work_ii = np.trapezoid(t_ii[:, 1], s_ii)
    assert abs(work_ii - G_IIc) / G_IIc < 1.0e-3
    assert abs(np.max(t_ii[:, 1]) - tau_max) / tau_max < 2.0e-3

    # Mixed-mode BK in 3D along oblique 3D ray (dn = s cos(theta), dt = s sin(theta) * [0.6, 0.8])
    law_3d = BilinearCohesiveLaw(
        K_n=K_n,
        K_t=K_t,
        sigma_max=sigma_max,
        tau_max=tau_max,
        G_Ic=G_Ic,
        G_IIc=G_IIc,
        eta_bk=eta_bk,
        max_damage=1.0,
        dim=3,
    )
    for theta_deg in (25.0, 45.0, 65.0):
        th = math.radians(theta_deg)
        c_th, s_th = math.cos(th), math.sin(th)
        B_exact = (K_t * s_th * s_th) / (K_n * c_th * c_th + K_t * s_th * s_th)
        G_bk_exact = G_Ic + (G_IIc - G_Ic) * (B_exact ** eta_bk)

        s_m = np.linspace(0.0, 1.3 * max(dnf, dtf), 5000)
        d_dir = np.array([c_th, 0.6 * s_th, 0.8 * s_th], dtype=np.float64)
        path_m = s_m[:, None] * d_dir[None, :]
        t_m, _ = _rollout_law_path(law_3d, path_m)
        power = t_m @ d_dir
        work_m = np.trapezoid(power, s_m)
        assert abs(work_m - G_bk_exact) / G_bk_exact < 2.0e-3


def test_exponential_and_trapezoidal_fracture_energies():
    """Verify exact analytical fracture energies for Exponential and Trapezoidal TSLs."""
    # Exponential TSL: G_c = e * sigma_c * delta_c
    G_c = 0.45
    sigma_c = 25.0
    exp_law = ExponentialCohesiveLaw.from_fracture_energy(sigma_c=sigma_c, G_c=G_c, beta=1.3, dim=2)
    dc = float(exp_law.default_params()["delta_c"])

    # Peak check at delta_n == delta_c
    t_peak, _ = exp_law.evaluate(jnp.array([[[dc, 0.0]]], dtype=jnp.float64))
    np.testing.assert_allclose(float(t_peak[0, 0, 0]), sigma_c, rtol=1e-13)

    # Mode I & Mode II integrals
    s_e = np.linspace(0.0, 16.0 * dc, 4000)
    t_ei, _ = _rollout_law_path(exp_law, np.column_stack([s_e, np.zeros_like(s_e)]))
    assert abs(np.trapezoid(t_ei[:, 0], s_e) - G_c) / G_c < 5.0e-4

    s_e2 = np.linspace(0.0, 16.0 * dc / 1.3, 4000)
    t_eii, _ = _rollout_law_path(exp_law, np.column_stack([np.zeros_like(s_e2), s_e2]))
    assert abs(np.trapezoid(t_eii[:, 1], s_e2) - G_c) / G_c < 5.0e-4

    # Trapezoidal TSL: G_Ic = 0.5 * sigma_max * (delta_f + delta_2 - delta_1)
    trap_law = TrapezoidalCohesiveLaw(
        sigma_max=40.0,
        tau_max=55.0,
        delta_1=0.002,
        delta_2=0.012,
        delta_f=0.025,
        K_p=8.0e4,
        dim=2,
    )
    expected_gic = 0.5 * 40.0 * (0.025 + 0.012 - 0.002)
    expected_giic = 0.5 * 55.0 * (0.025 + 0.012 - 0.002)
    assert math.isclose(trap_law.G_Ic, expected_gic, rel_tol=1e-14)
    assert math.isclose(trap_law.G_IIc, expected_giic, rel_tol=1e-14)

    # Plateau check on [delta_1, delta_2]
    d_plat = jnp.array([[[0.004, 0.0], [0.008, 0.0], [0.011, 0.0]]], dtype=jnp.float64)
    t_plat, _ = trap_law.evaluate(d_plat)
    np.testing.assert_allclose(np.asarray(t_plat[0, :, 0]), 40.0, rtol=1e-13)

    s_tr = np.linspace(0.0, 0.028, 4000)
    t_tri, _ = _rollout_law_path(trap_law, np.column_stack([s_tr, np.zeros_like(s_tr)]))
    assert abs(np.trapezoid(t_tri[:, 0], s_tr) - expected_gic) / expected_gic < 1.0e-3

    t_trii, _ = _rollout_law_path(trap_law, np.column_stack([np.zeros_like(s_tr), s_tr]))
    assert abs(np.trapezoid(t_trii[:, 1], s_tr) - expected_giic) / expected_giic < 1.0e-3

    # Smooth-corner trapezoidal law converges closely to sharp fracture energy
    trap_smooth = TrapezoidalCohesiveLaw(
        sigma_max=40.0,
        tau_max=55.0,
        delta_1=0.002,
        delta_2=0.012,
        delta_f=0.025,
        smooth_eps=1.0e-4,
        dim=2,
    )
    t_sm, _ = _rollout_law_path(trap_smooth, np.column_stack([s_tr, np.zeros_like(s_tr)]))
    assert abs(np.trapezoid(t_sm[:, 0], s_tr) - expected_gic) / expected_gic < 5.0e-3


def test_irreversible_secant_unloading_reloading_and_compression_penalty():
    """Verify secant unloading to origin, reloading to envelope, and intact compression stiffness."""
    laws = [
        ("bilinear", BilinearCohesiveLaw(K_n=1.0e5, K_t=8.0e4, sigma_max=30.0, tau_max=45.0, G_Ic=0.3, G_IIc=0.6), 0.012, 1.0e5),
        ("exponential", ExponentialCohesiveLaw(sigma_c=30.0, delta_c=0.005, beta=1.0, K_p=1.2e5, irreversible=True), 0.012, 1.2e5),
        ("trapezoidal", TrapezoidalCohesiveLaw(sigma_max=30.0, tau_max=40.0, delta_1=0.002, delta_2=0.006, delta_f=0.018, K_p=9.0e4), 0.012, 9.0e4),
    ]

    for name, law, peak_sep, kp_expected in laws:
        # 1. Load past peak into softening regime
        d_peak = np.array([0.8 * peak_sep, 0.6 * peak_sep], dtype=np.float64)
        t_peak_arr, st_peak = _rollout_law_path(law, d_peak[None, :])
        t_at_peak = t_peak_arr[0]

        # 2. Secant unloading: t(alpha * d_peak) == alpha * t(d_peak) for alpha in [0, 1]
        for alpha in (0.75, 0.4, 0.1, 0.0):
            t_unl, st_unl = law.evaluate(jnp.asarray(alpha * d_peak)[None, None, :], st_peak)
            np.testing.assert_allclose(
                np.asarray(t_unl[0, 0]),
                alpha * t_at_peak,
                rtol=1e-12,
                atol=1e-12,
                err_msg=f"Secant unloading failed for {name} at alpha={alpha}",
            )
            np.testing.assert_allclose(float(st_unl["kappa"][0, 0]), peak_sep, rtol=1e-13)

        # 3. Reloading back to d_peak recovers exact t_at_peak
        t_rel, _ = law.evaluate(jnp.asarray(d_peak)[None, None, :], st_peak)
        np.testing.assert_allclose(np.asarray(t_rel[0, 0]), t_at_peak, rtol=1e-12, atol=1e-12)

        # 4. Compression after severe tensile damage uses intact penalty stiffness
        d_comp = jnp.array([[[-0.003, 0.5 * d_peak[1]]]], dtype=jnp.float64)
        t_comp, _ = law.evaluate(d_comp, st_peak)
        np.testing.assert_allclose(float(t_comp[0, 0, 0]), kp_expected * (-0.003), rtol=1e-12)

    # Reversible ExponentialCohesiveLaw retraces nonlinear curve instead of secant line
    exp_rev = ExponentialCohesiveLaw(sigma_c=30.0, delta_c=0.005, irreversible=False)
    assert exp_rev.is_stateful is False
    t_half_direct, _ = exp_rev.evaluate(jnp.array([[[0.006, 0.0]]]))
    _, st_none = exp_rev.evaluate(jnp.array([[[0.015, 0.0]]]))
    assert st_none is None
    t_half_after, _ = exp_rev.evaluate(jnp.array([[[0.006, 0.0]]]), st_none)
    np.testing.assert_allclose(np.asarray(t_half_after), np.asarray(t_half_direct), rtol=1e-14)


def test_constitutive_jacfwd_tangents_match_finite_differences_2d_and_3d():
    """Verify law.tangent() (vmap(jacfwd)) matches central FD across regimes including origin."""
    laws_2d = [
        BilinearCohesiveLaw(K_n=8e4, K_t=6e4, sigma_max=25.0, tau_max=40.0, G_Ic=0.3, G_IIc=0.7, eta_visc=0.05),
        ExponentialCohesiveLaw(sigma_c=25.0, delta_c=0.008, beta=1.2, K_p=9e4, irreversible=True),
        ExponentialCohesiveLaw(sigma_c=25.0, delta_c=0.008, beta=1.2, K_p=9e4, irreversible=False),
        TrapezoidalCohesiveLaw(sigma_max=30.0, tau_max=45.0, delta_1=0.002, delta_2=0.008, delta_f=0.02, smooth_eps=0.0),
        TrapezoidalCohesiveLaw(sigma_max=30.0, tau_max=45.0, delta_1=0.002, delta_2=0.008, delta_f=0.02, smooth_eps=2e-4),
        MLTractionSeparationLaw.mlp(dim=2, hidden_dims=(16, 16), seed=3, softening=False),
        MLTractionSeparationLaw.mlp(dim=2, hidden_dims=(16, 16), seed=5, softening=True),
    ]

    probe_pts_2d = np.array(
        [
            [0.0, 0.0],             # exact origin
            [0.0001, 0.00005],      # elastic
            [0.011, 0.004],         # softening
            [-0.002, 0.003],        # compression + shear
        ],
        dtype=np.float64,
    )
    d_probe_jax = jnp.asarray(probe_pts_2d[None, :, :], dtype=jnp.float64)

    for law in laws_2d:
        tan_fn = jax.jit(law.tangent)
        st0 = law.init_state(1, 4)
        K_all = np.asarray(tan_fn(d_probe_jax, st0)[0])
        assert np.all(np.isfinite(K_all))
        # Origin check: positive-definite initial diagonal stiffness
        assert K_all[0, 0, 0] > 0.0 and K_all[0, 1, 1] > 0.0

        # Active regimes (elastic, softening, compression+shear) vs vectorized central FD
        K_fd = _fd_law_tangent_batch(law, probe_pts_2d[1:])
        np.testing.assert_allclose(K_all[1:], K_fd, rtol=1e-6, atol=1e-4)

        if law.is_stateful:
            _, st_loaded_1 = law.evaluate(jnp.array([[[0.012, 0.005]]]), law.init_state(1, 1))
            # Reuse the exact (1, 4, 2) compiled shape of tan_fn to avoid a second XLA compile
            st_loaded_4 = jax.tree_util.tree_map(
                lambda leaf: jnp.broadcast_to(leaf, (1, 4)), st_loaded_1
            )
            pt_unl = np.broadcast_to(np.array([[0.004, 0.002]], dtype=np.float64), (4, 2)).copy()
            K_ad_u = np.asarray(tan_fn(jnp.asarray(pt_unl)[None, :, :], st_loaded_4)[0, :1])
            K_fd_u = _fd_law_tangent_batch(law, pt_unl[:1], st_loaded_1)
            np.testing.assert_allclose(K_ad_u, K_fd_u, rtol=1e-6, atol=1e-4)

    # 3D mixed-mode check
    pts3 = np.array([[0.0, 0.0, 0.0], [0.006, 0.003, -0.004]], dtype=np.float64)
    for law3 in (
        BilinearCohesiveLaw(dim=3),
        ExponentialCohesiveLaw(dim=3),
        TrapezoidalCohesiveLaw(dim=3, smooth_eps=1e-4),
        MLTractionSeparationLaw.mlp(dim=3, hidden_dims=(12, 12), seed=7),
    ):
        K_all3 = np.asarray(law3.tangent(jnp.asarray(pts3)[None, :, :])[0])
        assert np.all(np.isfinite(K_all3))
        assert K_all3[0, 0, 0] > 0.0 and K_all3[0, 1, 1] > 0.0 and K_all3[0, 2, 2] > 0.0
        K_fd3 = _fd_law_tangent_batch(law3, pts3[1:])
        np.testing.assert_allclose(K_all3[1:], K_fd3, rtol=1e-6, atol=1e-4)


def test_ml_and_mock_ml_tsl_constitutive_equivalence():
    """Verify MLTractionSeparationLaw.mlp t(0)==0 and MockMLTractionSeparationLaw <= 1e-11 accuracy."""
    # 1. MLTractionSeparationLaw.mlp guarantees exact t(0) == 0 for arbitrary seeds & dims
    for dim, softening in ((2, False), (3, True)):
        mlp_law = MLTractionSeparationLaw.mlp(
            dim=dim, hidden_dims=(24, 24), seed=11, softening=softening
        )
        z = jnp.zeros((2, 3, dim), dtype=jnp.float64)
        t0, _ = mlp_law.evaluate(z)
        psi0, _ = mlp_law.potential(z)
        assert float(jnp.max(jnp.abs(t0))) <= 1.0e-13
        assert float(jnp.max(jnp.abs(psi0))) <= 1.0e-14

    # 2. Direct traction_fn mode on MLTractionSeparationLaw
    direct_law = MLTractionSeparationLaw.from_traction(
        lambda d, p: jnp.array([p["k"] * d[0], 0.5 * p["k"] * d[1]]),
        default_params={"k": jnp.asarray(5.0e3, dtype=jnp.float64)},
        dim=2,
    )
    assert direct_law.is_symmetric is False
    t_dir, _ = direct_law.evaluate(jnp.array([[[0.01, -0.02]]]))
    np.testing.assert_allclose(np.asarray(t_dir[0, 0]), np.array([50.0, -50.0]), rtol=1e-14)

    # 3. MockMLTractionSeparationLaw.from_exponential vs ExponentialCohesiveLaw (<= 1e-11)
    rng = np.random.default_rng(42)
    samples = rng.uniform(-0.015, 0.03, size=(6, 4, 3))
    samples[0, 0] = 0.0  # include exact origin!
    samples[0, 1] = [1.0e-9, -2.0e-9, 1.5e-9]  # include near-origin Taylor regime!
    d_batch = jnp.asarray(samples, dtype=jnp.float64)

    for irrev in (False, True):
        std_exp = ExponentialCohesiveLaw(
            sigma_c=35.0, delta_c=0.009, beta=1.25, K_p=1.1e5, irreversible=irrev, dim=3
        )
        mock_exp = MockMLTractionSeparationLaw.from_exponential(
            sigma_c=35.0, delta_c=0.009, beta=1.25, K_p=1.1e5, irreversible=irrev, dim=3
        )
        st_std = std_exp.init_state(6, 4)
        st_mock = mock_exp.init_state(6, 4)
        if irrev:
            # Test with non-zero prior history kappa_old as well
            k_init = jnp.asarray(rng.uniform(0.0, 0.02, size=(6, 4)), dtype=jnp.float64)
            k_init = k_init.at[0, 0].set(0.0)
            st_std = {"kappa": k_init}
            st_mock = {"kappa": k_init}

        t_std, st_std_new = std_exp.evaluate(d_batch, st_std)
        t_mock, st_mock_new = mock_exp.evaluate(d_batch, st_mock)
        K_std = std_exp.tangent(d_batch, st_std)
        K_mock = mock_exp.tangent(d_batch, st_mock)

        assert float(jnp.max(jnp.abs(t_std - t_mock))) <= 1.0e-12
        assert float(jnp.max(jnp.abs(K_std - K_mock))) <= 1.0e-11
        if irrev:
            assert float(jnp.max(jnp.abs(st_std_new["kappa"] - st_mock_new["kappa"]))) <= 1.0e-14

    # 4. MockMLTractionSeparationLaw.from_law wrapping all 3 standard stateful TSLs
    for base_law in (
        BilinearCohesiveLaw(K_n=9e4, K_t=7e4, sigma_max=28.0, tau_max=42.0, G_Ic=0.35, G_IIc=0.8, eta_visc=0.02, dim=3),
        ExponentialCohesiveLaw(sigma_c=32.0, delta_c=0.007, beta=1.1, dim=3),
        TrapezoidalCohesiveLaw(sigma_max=26.0, tau_max=38.0, delta_1=0.002, delta_2=0.009, delta_f=0.02, dim=3),
    ):
        wrapped = MockMLTractionSeparationLaw.from_law(base_law)
        assert wrapped.is_stateful == base_law.is_stateful
        assert wrapped.is_symmetric == base_law.is_symmetric
        t_b, st_b = base_law.evaluate(d_batch)
        t_w, st_w = wrapped.evaluate(d_batch)
        K_b = base_law.tangent(d_batch, st_b)
        K_w = wrapped.tangent(d_batch, st_w)
        assert float(jnp.max(jnp.abs(t_b - t_w))) <= 1.0e-13
        assert float(jnp.max(jnp.abs(K_b - K_w))) <= 1.0e-12
        # Verify committed post-step evaluation matches without re-advancing viscosity
        tc_b = base_law.evaluate_committed(d_batch, st_b)
        tc_w = wrapped.evaluate_committed(d_batch, st_w)
        assert float(jnp.max(jnp.abs(tc_b - tc_w))) <= 1.0e-13


# ---------------------------------------------------------------------------
# 2. Mesh Splitting, SO(D) Frames, Rigid-Body Invariance, & Element Tangents
# ---------------------------------------------------------------------------


def _tag_exterior_boundaries_2d(mesh: fx.Mesh) -> fx.Mesh:
    bf = mesh.boundary_facets()
    mids = mesh.vertices[bf[:, :2]].mean(axis=1)
    ids = np.zeros((bf.shape[0],), dtype=np.int32)
    ids[np.isclose(mids[:, 0], 0.0)] = 1
    ids[np.isclose(mids[:, 0], 1.0)] = 2
    ids[np.isclose(mids[:, 1], 0.0)] = 3
    ids[np.isclose(mids[:, 1], 1.0)] = 4
    return fx.Mesh(
        vertices=mesh.vertices,
        cells=mesh.cells,
        cell_type=mesh.cell_type,
        degree=mesh.degree,
        cell_tags=mesh.cell_tags,
        region_names=mesh.region_names,
        facet_tags=(bf, ids),
        boundary_names={"left": 1, "right": 2, "bottom": 3, "top": 4},
    )


def test_insert_cohesive_interface_pairing_frames_and_facet_tags_2d_and_3d():
    """Verify node pairing, SO(D) outward frames, and facet_tags remapping across Line2/Line3/Tri3/Quad4."""
    cases = [
        # 2D Line2 (from Quad4 and Tri3)
        (_tag_exterior_boundaries_2d(fx.rectangle_quad(2, 2).with_regions({"bot": lambda c: c[:, 1] < 0.5, "top": lambda c: c[:, 1] > 0.5})), 4, np.array([0.0, 1.0])),
        (fx.rectangle_tri(2, 2).with_regions({"bot": lambda c: c[:, 1] < 0.5, "top": lambda c: c[:, 1] > 0.5}), 4, np.array([0.0, 1.0])),
        # 2D Line3 (from quadratic Quad9)
        (_tag_exterior_boundaries_2d(fx.rectangle_quad(2, 2, degree=2).with_regions({"bot": lambda c: c[:, 1] < 0.5, "top": lambda c: c[:, 1] > 0.5})), 6, np.array([0.0, 1.0])),
        # 3D Quad4 (from Hex8)
        (fx.box_hex(2, 1, 2).with_regions({"bot": lambda c: c[:, 2] < 0.5, "top": lambda c: c[:, 2] > 0.5}), 8, np.array([0.0, 0.0, 1.0])),
        # 3D Tri3 (from Tet4)
        (fx.box_tet(1, 1, 2).with_regions({"bot": lambda c: c[:, 2] < 0.5, "top": lambda c: c[:, 2] > 0.5}), 6, np.array([0.0, 0.0, 1.0])),
    ]

    for base_mesh, expected_cols, expected_normal in cases:
        dim = base_mesh.dim
        split_mesh, icells = insert_cohesive_interface(base_mesh, "bot", "top")
        assert icells.dtype == np.int32
        assert icells.shape[1] == expected_cols
        n_f = expected_cols // 2

        # Exact point-wise spatial correspondence: vertices[t_k] == vertices[b_k]
        np.testing.assert_array_equal(
            split_mesh.vertices[icells[:, :n_f]],
            split_mesh.vertices[icells[:, n_f:]],
        )

        # Region vertex sets are completely disjoint across the full-span split
        bot_v = set(split_mesh.cells[split_mesh.cells_in_region("bot")].ravel().tolist())
        top_v = set(split_mesh.cells[split_mesh.cells_in_region("top")].ravel().tolist())
        assert bot_v.isdisjoint(top_v)

        # If facet_tags exist, every tagged exterior facet must belong to split_mesh.boundary_facets()
        if split_mesh.facet_tags is not None:
            bf_keys = {tuple(sorted(int(v) for v in r)) for r in split_mesh.boundary_facets()}
            for bname in ("left", "right", "bottom", "top"):
                tagged = split_mesh.facets_with_tag(bname)
                assert tagged.shape[0] > 0
                for row in tagged:
                    assert tuple(sorted(int(v) for v in row)) in bf_keys

        # Check SO(D) frame properties for lobatto (all topologies) and gauss (2D Line2 & 3D Quad4)
        law = BilinearCohesiveLaw(dim=dim)
        schemes = ("lobatto", "gauss") if expected_cols in (4, 8) else ("lobatto",)
        for scheme in schemes:
            coh = CohesiveInterface(split_mesh, icells, law, quadrature_scheme=scheme)
            R, _, dsW = coh.frame_at()
            R_np = np.asarray(R)
            # R @ R.T == I_D and det(R) == +1
            eye = np.broadcast_to(np.eye(dim), R_np.shape)
            np.testing.assert_allclose(np.einsum("eqij,eqkj->eqik", R_np, R_np), eye, atol=1e-14)
            np.testing.assert_allclose(np.linalg.det(R_np), 1.0, atol=1e-14)
            # Row 0 is outward unit normal from "bot" to "top"
            normals = np.broadcast_to(expected_normal, R_np[:, :, 0, :].shape)
            np.testing.assert_allclose(R_np[:, :, 0, :], normals, atol=1e-13)
            # Total integrated interface area == 1.0
            assert math.isclose(float(jnp.sum(dsW)), 1.0, rel_tol=1e-13)

            # Rigid-body translation + small/finite rotation invariance
            X = split_mesh.vertices
            if dim == 2:
                ang = 0.65
                Q = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
                u_rigid = (X @ (Q.T - np.eye(2))) + np.array([1.2, -0.7])
            else:
                ang = 0.5
                Q = np.array(
                    [[math.cos(ang), -math.sin(ang), 0.0], [math.sin(ang), math.cos(ang), 0.0], [0.0, 0.0, 1.0]]
                )
                u_rigid = (X @ (Q.T - np.eye(3))) + np.array([0.4, -0.9, 1.3])

            u_rigid_flat = jnp.asarray(u_rigid.ravel(), dtype=jnp.float64)
            res_rigid = coh.assemble_residual(
                u_rigid_flat, None, None, n_dofs=split_mesh.n_vertices * dim
            )
            fields_rigid = coh.evaluate_fields(u_rigid_flat)
            assert float(jnp.max(jnp.abs(res_rigid))) <= 1.0e-14
            assert float(jnp.max(jnp.abs(fields_rigid["delta_local"]))) <= 1.0e-14
            assert float(jnp.max(jnp.abs(fields_rigid["traction_local"]))) <= 1.0e-14
            if scheme == "lobatto" and expected_cols in (4, 8):
                coh_corot = CohesiveInterface(
                    split_mesh, icells, law, quadrature_scheme=scheme, corotational=True
                )
                res_corot = coh_corot.assemble_residual(
                    u_rigid_flat, None, None, n_dofs=split_mesh.n_vertices * dim
                )
                assert float(jnp.max(jnp.abs(res_corot))) <= 1.0e-14


def test_corotational_frame_rotation_and_element_stiffness_vs_fd():
    """Verify corotational frame tracks large rotation and element stiffness matches FD."""
    base = fx.rectangle_quad(2, 2).with_regions(
        {"bot": lambda c: c[:, 1] < 0.5, "top": lambda c: c[:, 1] > 0.5}
    )
    split_mesh, icells = insert_cohesive_interface(base, "bot", "top")
    law = ExponentialCohesiveLaw(sigma_c=30.0, delta_c=0.01, beta=1.2, irreversible=True, dim=2)
    coh = CohesiveInterface(split_mesh, icells, law, corotational=True)

    # Rotate whole body by +90 degrees CCW AND open along rotated normal (-x direction!)
    X = split_mesh.vertices
    Q90 = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.float64)
    u = X @ (Q90.T - np.eye(2))
    top_nodes = np.unique(split_mesh.cells[split_mesh.cells_in_region("top")].ravel())
    # Original normal was +y; rotated +90 deg CCW normal is -x!
    u[top_nodes] += np.array([-0.005, 0.0])
    u_flat = jnp.asarray(u.ravel(), dtype=jnp.float64)

    fields = coh.evaluate_fields(u_flat)
    # In rotated frame, jump (-0.005, 0) is pure normal opening delta_n = +0.005, delta_t = 0!
    np.testing.assert_allclose(np.asarray(fields["delta_local"][..., 0]), 0.005, atol=1e-13)
    np.testing.assert_allclose(np.asarray(fields["delta_local"][..., 1]), 0.0, atol=1e-13)

    # Element stiffness vs central FD of assemble_residual for arbitrary non-uniform nodal deformation
    rng = np.random.default_rng(9)
    u_pert = u_flat + jnp.asarray(rng.normal(scale=1e-3, size=u_flat.shape), dtype=jnp.float64)
    n_dofs = int(u_pert.shape[0])
    K_elems = np.asarray(coh.assemble_element_stiffness(u_pert, None, None))
    K_global = np.zeros((n_dofs, n_dofs), dtype=np.float64)
    for e, dofs in enumerate(coh.elem_dofs_np):
        K_global[np.ix_(dofs, dofs)] += K_elems[e]

    eps = 1.0e-7
    res_jit = jax.jit(lambda u_: coh.assemble_residual(u_, None, None, n_dofs=n_dofs))
    K_fd = np.zeros_like(K_global)
    for j in range(n_dofs):
        ej = jnp.zeros((n_dofs,), dtype=jnp.float64).at[j].set(eps)
        rp = res_jit(u_pert + ej)
        rm = res_jit(u_pert - ej)
        K_fd[:, j] = (np.asarray(rp) - np.asarray(rm)) / (2.0 * eps)

    np.testing.assert_allclose(K_global, K_fd, rtol=1e-6, atol=1e-4)


# ---------------------------------------------------------------------------
# 3. End-to-End 2D & 3D Patch / Delamination Solves, Unloading, & AD Checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "law_factory",
    [
        lambda: BilinearCohesiveLaw(K_n=5.0e4, K_t=4.0e4, sigma_max=25.0, tau_max=35.0, G_Ic=0.4, G_IIc=0.8, dim=2),
        lambda: ExponentialCohesiveLaw(sigma_c=25.0, delta_c=0.01, beta=1.0, dim=2),
        lambda: TrapezoidalCohesiveLaw(sigma_max=25.0, tau_max=35.0, delta_1=0.002, delta_2=0.008, delta_f=0.025, dim=2),
        lambda: MockMLTractionSeparationLaw.from_exponential(sigma_c=25.0, delta_c=0.01, beta=1.0, dim=2),
        lambda: MLTractionSeparationLaw.mlp(dim=2, hidden_dims=(16, 16), seed=2),
    ],
)
def test_2d_patch_equilibrium_across_all_standard_and_ml_laws(law_factory):
    """Verify exact series equilibrium sigma_yy_bulk == t_n(delta_n) across all 5 TSL classes."""
    # Plane-stress with nu=0.0 gives exact 1D uniaxial bar stress sigma_yy = E * eps_yy
    E_bulk = 2.0e3
    mesh = fx.rectangle_quad(1, 2).with_regions(
        {"bot": lambda c: c[:, 1] < 0.5, "top": lambda c: c[:, 1] > 0.5}
    )
    split_mesh, icells = insert_cohesive_interface(mesh, "bot", "top")
    space = fx.FunctionSpace(split_mesh, n_components=2)
    phys = fx.LinearElasticity(E=E_bulk, nu=0.0, dim=2, formulation="plane_stress")

    law = law_factory()
    coh = CohesiveInterface(split_mesh, icells, law)

    u_top = 0.008  # drives interface past onset / into nonlinear regime smoothly
    bcs = [
        fx.DirichletBC.from_predicate(split_mesh, lambda x: x[:, 1] <= 1e-12, value=0.0, component=1),
        fx.DirichletBC.from_predicate(split_mesh, lambda x: x[:, 0] <= 1e-12, value=0.0, component=0),
        fx.DirichletBC.from_predicate(split_mesh, lambda x: x[:, 1] >= 1.0 - 1e-12, value=u_top, component=1),
    ]
    prob = fx.Problem(space, phys, dirichlet_bcs=bcs, contributions=[coh])
    sol = prob.solve(fx.SolverConfig(nonlinear_max_iter=35, nonlinear_rtol=1e-11, nonlinear_atol=1e-12))
    assert bool(sol.solver_info.converged)

    # Bulk axial stress sigma_yy must equal cohesive normal traction t_n AND kinematic split u_top == eps*1 + delta_n
    stress_q = np.asarray(sol.compute_derived("stress").quadrature_values)
    sigma_yy = float(np.mean(stress_q[..., 1, 1]))

    coh_fields = coh.evaluate_fields(sol.u_flat, state=sol.contrib_states[0])
    delta_n = float(jnp.mean(coh_fields["delta_local"][..., 0]))
    t_n = float(jnp.mean(coh_fields["traction_local"][..., 0]))

    # Check constitutive consistency & series equilibrium: u_top = sigma_yy / E_bulk + delta_n
    t_expected, _ = law.evaluate(jnp.array([[[delta_n, 0.0]]], dtype=jnp.float64))
    np.testing.assert_allclose(t_n, float(t_expected[0, 0, 0]), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(sigma_yy, t_n, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(sigma_yy / E_bulk + delta_n, u_top, rtol=1e-10, atol=1e-11)


def test_2d_line3_and_3d_tri3_quad4_progressive_delamination_and_viscous_state():
    """Verify multi-step delamination/unloading on 2D Line3 & 3D Tri3/Quad4 and post-commit viscous state."""
    # 1. 2D quadratic Line3 interface with viscous BilinearCohesiveLaw + multi-step loading/unloading
    mesh_q2 = _tag_exterior_boundaries_2d(
        fx.rectangle_quad(1, 2, degree=2).with_regions(
            {"bot": lambda c: c[:, 1] < 0.5, "top": lambda c: c[:, 1] > 0.5}
        )
    )
    split_q2, icells_q2 = insert_cohesive_interface(mesh_q2, "bot", "top")
    assert icells_q2.shape == (1, 6)
    sp_q2 = fx.FunctionSpace(split_q2, n_components=2)
    phys_2d = fx.RegionPhysics(
        split_q2,
        {
            "bot": fx.LinearElasticity(E=5.0e3, nu=0.25, dim=2),
            "top": fx.LinearElasticity(E=3.0e3, nu=0.30, dim=2),
        },
    )
    visc_law = BilinearCohesiveLaw(
        K_n=4.0e4, K_t=4.0e4, sigma_max=20.0, tau_max=30.0, G_Ic=0.25, G_IIc=0.5, eta_visc=0.2, dim=2
    )
    coh_q2 = CohesiveInterface(split_q2, icells_q2, visc_law, quadrature_scheme="lobatto")
    prob_q2 = fx.Problem(
        sp_q2,
        phys_2d,
        dirichlet_bcs=[fx.DirichletBC.from_tag(split_q2, "bottom", value=0.0)],
        neumann_bcs=[fx.NeumannBC.from_tag(split_q2, "top", value=[4.0, 18.0])],
        contributions=[coh_q2],
    )
    sols_q2 = prob_q2.solve_load_steps([0.4, 1.05, 0.5, 0.0, 0.5])
    assert all(bool(s.solver_info.converged) for s in sols_q2)

    # Verify evaluate_fields does NOT re-advance viscous state when given committed sol.contrib_states[0]
    sol_peak = sols_q2[1]
    committed_st = sol_peak.contrib_states[0]
    f1 = coh_q2.evaluate_fields(sol_peak.u_flat, state=committed_st)
    f2 = coh_q2.evaluate_fields(sol_peak.u_flat, state=f1["state"])
    np.testing.assert_allclose(np.asarray(f1["traction_local"]), np.asarray(f2["traction_local"]), rtol=1e-14)
    np.testing.assert_allclose(
        np.asarray(f1["state"]["damage"]), np.asarray(committed_st["damage"]), rtol=1e-15
    )
    # Secant unloading at load_scale=0.5 vs reloading back to 0.5
    f_unl = coh_q2.evaluate_fields(sols_q2[2].u_flat, state=sols_q2[2].contrib_states[0])
    f_rel = coh_q2.evaluate_fields(sols_q2[4].u_flat, state=sols_q2[4].contrib_states[0])
    np.testing.assert_allclose(
        np.asarray(f_unl["traction_local"]), np.asarray(f_rel["traction_local"]), rtol=1e-9, atol=1e-9
    )

    # 2. 3D Hex8 (Quad4 8-node interface + matrix-free match) and Tet4 (Tri3 6-node interface)
    for is_hex, mesh_3d in (
        (True, fx.box_hex(1, 1, 2).with_regions({"bot": lambda c: c[:, 2] < 0.5, "top": lambda c: c[:, 2] > 0.5})),
        (False, fx.box_tet(1, 1, 2).with_regions({"bot": lambda c: c[:, 2] < 0.5, "top": lambda c: c[:, 2] > 0.5})),
    ):
        split_3d, icells_3d = insert_cohesive_interface(mesh_3d, "bot", "top")
        sp_3d = fx.FunctionSpace(split_3d, n_components=3)
        phys_3d = fx.LinearElasticity(E=4.0e3, nu=0.0, dim=3)
        law_3d = TrapezoidalCohesiveLaw(
            sigma_max=25.0, tau_max=35.0, delta_1=0.002, delta_2=0.008, delta_f=0.025, dim=3
        )
        coh_3d = CohesiveInterface(split_3d, icells_3d, law_3d)
        bcs_3d = [
            fx.DirichletBC.from_predicate(split_3d, lambda x: x[:, 2] <= 1e-12, value=0.0),
            fx.DirichletBC.from_predicate(split_3d, lambda x: x[:, 2] >= 1.0 - 1e-12, value=[0.002, 0.0, 0.007]),
        ]
        prob_3d = fx.Problem(sp_3d, phys_3d, dirichlet_bcs=bcs_3d, contributions=[coh_3d])
        sol_csr = prob_3d.solve()
        assert bool(sol_csr.solver_info.converged)
        if is_hex:
            sol_mf = prob_3d.solve(
                fx.SolverConfig(method="gmres", preconditioner="block_jacobi", operator="matrix_free", rtol=1e-11, atol=1e-13)
            )
            assert bool(sol_mf.solver_info.converged)
            np.testing.assert_allclose(np.asarray(sol_mf.u_flat), np.asarray(sol_csr.u_flat), rtol=1e-8, atol=1e-9)


def test_end_to_end_mock_ml_tsl_matches_standard_solve_and_sensitivities():
    """Verify MockMLTractionSeparationLaw matches standard TSL solve (<= 1e-9) and AD wrt='contributions'/'all'."""
    mesh = _tag_exterior_boundaries_2d(
        fx.rectangle_quad(1, 2).with_regions(
            {"bot": lambda c: c[:, 1] < 0.5, "top": lambda c: c[:, 1] > 0.5}
        )
    )
    split_mesh, icells = insert_cohesive_interface(mesh, "bot", "top")
    space = fx.FunctionSpace(split_mesh, n_components=2)
    phys = fx.LinearElasticity(E=3.0e3, nu=0.25, dim=2)
    bcs = [fx.DirichletBC.from_tag(split_mesh, "bottom", value=0.0)]
    nbcs = [fx.NeumannBC.from_tag(split_mesh, "top", value=[3.0, 12.0])]

    # 1. Exponential standard vs MockMLTractionSeparationLaw.from_exponential
    std_exp = ExponentialCohesiveLaw(sigma_c=30.0, delta_c=0.01, beta=1.1, irreversible=False, dim=2)
    mock_exp = MockMLTractionSeparationLaw.from_exponential(
        sigma_c=30.0, delta_c=0.01, beta=1.1, irreversible=False, dim=2
    )
    prob_std = fx.Problem(
        space, phys, dirichlet_bcs=bcs, neumann_bcs=nbcs, contributions=[CohesiveInterface(split_mesh, icells, std_exp)]
    )
    prob_mock = fx.Problem(
        space, phys, dirichlet_bcs=bcs, neumann_bcs=nbcs, contributions=[CohesiveInterface(split_mesh, icells, mock_exp)]
    )

    sol_std = prob_std.solve()
    sol_mock = prob_mock.solve()
    assert float(jnp.max(jnp.abs(sol_std.u_flat - sol_mock.u_flat))) <= 1.0e-11

    # 2. Multi-step stateful BilinearCohesiveLaw vs MockMLTractionSeparationLaw.from_law
    bilin = BilinearCohesiveLaw(K_n=4e4, K_t=3e4, sigma_max=22.0, tau_max=30.0, G_Ic=0.3, G_IIc=0.6, dim=2)
    mock_bilin = MockMLTractionSeparationLaw.from_law(bilin)
    coh_b = CohesiveInterface(split_mesh, icells, bilin)
    coh_mb = CohesiveInterface(split_mesh, icells, mock_bilin)
    p_b = fx.Problem(space, phys, dirichlet_bcs=bcs, neumann_bcs=nbcs, contributions=[coh_b])
    p_mb = fx.Problem(space, phys, dirichlet_bcs=bcs, neumann_bcs=nbcs, contributions=[coh_mb])

    steps_b = p_b.solve_load_steps([0.5, 1.1, 0.4, 1.15])
    steps_mb = p_mb.solve_load_steps([0.5, 1.1, 0.4, 1.15])
    for sb, smb in zip(steps_b, steps_mb):
        assert float(jnp.max(jnp.abs(sb.u_flat - smb.u_flat))) <= 1.0e-10
        fb = coh_b.evaluate_fields(sb.u_flat, state=sb.contrib_states[0])
        fmb = coh_mb.evaluate_fields(smb.u_flat, state=smb.contrib_states[0])
        assert float(jnp.max(jnp.abs(fb["traction_local"] - fmb["traction_local"]))) <= 1.0e-10

    # 3. End-to-end IFT AD checks: differentiable_solve(wrt="contributions") & wrt="all" vs FD
    solve_c_std = prob_std.differentiable_solve(wrt="contributions")
    solve_c_mock = prob_mock.differentiable_solve(wrt="contributions")
    cp0 = prob_std.default_contrib_params()

    def _comp_std(cp):
        u = solve_c_std(cp)
        return jnp.sum(u * prob_std.external_load)

    def _comp_mock(cp):
        u = solve_c_mock(cp)
        return jnp.sum(u * prob_mock.external_load)

    g_std = jax.grad(_comp_std)(cp0)[0]
    g_mock = jax.grad(_comp_mock)(cp0)[0]

    eps_sc = 1.0e-5
    cp_plus = ({**cp0[0], "sigma_c": cp0[0]["sigma_c"] + eps_sc},)
    cp_minus = ({**cp0[0], "sigma_c": cp0[0]["sigma_c"] - eps_sc},)
    fd_sigma_c = float(_comp_std(cp_plus) - _comp_std(cp_minus)) / (2.0 * eps_sc)

    np.testing.assert_allclose(float(g_std["sigma_c"]), fd_sigma_c, rtol=1e-6)
    np.testing.assert_allclose(float(g_mock["sigma_c"]), float(g_std["sigma_c"]), rtol=1e-9)

    # wrt="all" joint sensitivity wrt bulk E and cohesive MLP weights + multi-step differentiable_step
    mlp_law = MLTractionSeparationLaw.mlp(dim=2, hidden_dims=(8, 8), seed=4, softening=True)
    prob_mlp = fx.Problem(
        space,
        phys,
        dirichlet_bcs=bcs,
        neumann_bcs=nbcs,
        contributions=[CohesiveInterface(split_mesh, icells, mlp_law)],
    )
    solve_all = prob_mlp.differentiable_solve(wrt="all")
    p_phys0 = phys.default_params()
    cp_mlp0 = prob_mlp.default_contrib_params()

    def _loss_all(bundle):
        u = solve_all(bundle)
        return 0.5 * jnp.sum(u * u)

    grads_all = jax.grad(_loss_all)({"physics": p_phys0, "contributions": cp_mlp0})
    # Verify FD wrt bulk E and MLP first-layer weight W[0, 0]
    h_e = 1.0e-3
    l_ep = _loss_all({"physics": {**p_phys0, "E": p_phys0["E"] + h_e}, "contributions": cp_mlp0})
    l_em = _loss_all({"physics": {**p_phys0, "E": p_phys0["E"] - h_e}, "contributions": cp_mlp0})
    np.testing.assert_allclose(float(grads_all["physics"]["E"]), float(l_ep - l_em) / (2.0 * h_e), rtol=1e-5)

    h_w = 1.0e-6
    w0 = cp_mlp0[0]["layers"][0]["W"]
    layers_p = [{"W": w0.at[0, 0].add(h_w), "b": cp_mlp0[0]["layers"][0]["b"]}, *cp_mlp0[0]["layers"][1:]]
    layers_m = [{"W": w0.at[0, 0].add(-h_w), "b": cp_mlp0[0]["layers"][0]["b"]}, *cp_mlp0[0]["layers"][1:]]
    l_wp = _loss_all({"physics": p_phys0, "contributions": ({**cp_mlp0[0], "layers": layers_p},)})
    l_wm = _loss_all({"physics": p_phys0, "contributions": ({**cp_mlp0[0], "layers": layers_m},)})
    np.testing.assert_allclose(
        float(grads_all["contributions"][0]["layers"][0]["W"][0, 0]),
        float(l_wp - l_wm) / (2.0 * h_w),
        rtol=1e-5,
    )

    # Multi-step differentiable_step with stateful cohesive contribution
    step_fn = p_b.differentiable_step(wrt="contributions")
    cp_b0 = p_b.default_contrib_params()

    def _two_step_loss(cp_arg):
        u1, st1 = step_fn(cp_arg, None, 0.6)
        u2, _ = step_fn(cp_arg, st1, 1.05, u1)
        return jnp.sum(u2 * p_b.external_load)

    g_step = jax.grad(_two_step_loss)(cp_b0)[0]
    h_s = 1.0e-5
    fd_step = float(
        _two_step_loss(({**cp_b0[0], "sigma_max": cp_b0[0]["sigma_max"] + h_s},))
        - _two_step_loss(({**cp_b0[0], "sigma_max": cp_b0[0]["sigma_max"] - h_s},))
    ) / (2.0 * h_s)
    np.testing.assert_allclose(float(g_step["sigma_max"]), fd_step, rtol=1e-5)


def test_per_element_1d_and_2d_spatial_cohesive_parameters():
    """Verify 1D (E_c,) and 2D (E_c, Q_c) spatial cohesive parameters across E_c != Q_c, E_c == Q_c, and E_c == 1."""
    laws_and_keys = [
        (BilinearCohesiveLaw(dim=2, eta_visc=0.05), ("sigma_max", "G_Ic", "K_n")),
        (ExponentialCohesiveLaw(dim=2, irreversible=True), ("sigma_c", "delta_c")),
        (TrapezoidalCohesiveLaw(dim=2, smooth_eps=1.0e-4), ("sigma_max", "tau_max")),
    ]

    for nx in (3, 2, 1):  # E_c = 3 (!= Q_c=2), E_c = 2 (== Q_c=2), and E_c = 1
        m = fx.rectangle_quad(nx, 2, bounds=((0.0, float(nx)), (0.0, 2.0))).with_regions(
            {"b": lambda c: c[:, 1] < 1.0, "t": lambda c: c[:, 1] >= 1.0}
        )
        sm, ic = insert_cohesive_interface(m, "b", "t")
        assert ic.shape == (nx, 4)
        n_dofs = sm.n_vertices * 2
        u_probe = jnp.linspace(0.0, 0.008, n_dofs, dtype=jnp.float64)

        for law, keys in laws_and_keys:
            coh = CohesiveInterface(sm, ic, law)
            p_1d = dict(law.default_params())
            scales = jnp.linspace(0.7, 1.4, nx, dtype=jnp.float64)
            for k in keys:
                p_1d[k] = p_1d[k] * scales

            # Exact agreement between assembled element stiffness and jacfwd(assemble_residual)
            K_elem = coh.assemble_element_stiffness(u_probe, p_1d, None)
            K_asm = np.zeros((n_dofs, n_dofs), dtype=np.float64)
            for e, dofs in enumerate(coh.elem_dofs_np):
                K_asm[np.ix_(dofs, dofs)] += np.asarray(K_elem[e])

            K_ad = np.asarray(
                jax.jacfwd(lambda u: coh.assemble_residual(u, p_1d, None, n_dofs=n_dofs))(u_probe)
            )
            assert float(np.max(np.abs(K_asm - K_ad))) < 1.0e-9

            # Verify committed state post-processing & equivalent 2D (E_c, Q_c) broadcast match
            st_comm = coh.update_state(u_probe, coh.init_state(), p_1d)
            fields_1d = coh.evaluate_fields(u_probe, state=st_comm, params=p_1d)
            p_2d = {
                k_name: (jnp.broadcast_to(val[:, None], (nx, coh.n_quad)) if val.ndim == 1 else val)
                for k_name, val in p_1d.items()
            }
            fields_2d = coh.evaluate_fields(u_probe, state=st_comm, params=p_2d)
            np.testing.assert_allclose(
                np.asarray(fields_1d["traction_local"]),
                np.asarray(fields_2d["traction_local"]),
                rtol=1e-13,
                atol=1e-13,
            )

            # Constitutive law.tangent() with 1D (E_c,) parameters matches 2D (E_c, Q_c)
            d_loc = fields_1d["delta_local"]
            np.testing.assert_allclose(
                np.asarray(law.tangent(d_loc, None, p_1d)),
                np.asarray(law.tangent(d_loc, None, p_2d)),
                rtol=1e-12,
                atol=1e-12,
            )

    # Also verify end-to-end Problem.solve with heterogeneous 1D (E_c,) cohesive strength on E_c=3
    m3 = fx.rectangle_quad(3, 2, bounds=((0.0, 3.0), (0.0, 2.0))).with_regions(
        {"b": lambda c: c[:, 1] < 1.0, "t": lambda c: c[:, 1] >= 1.0}
    )
    sm3, ic3 = insert_cohesive_interface(m3, "b", "t")
    sp3 = fx.FunctionSpace(sm3, n_components=2)
    phys3 = fx.LinearElasticity(E=3.0e3, nu=0.25, dim=2)
    coh3 = CohesiveInterface(sm3, ic3, MockMLTractionSeparationLaw.from_law(BilinearCohesiveLaw(dim=2)))
    bcs3 = [
        fx.DirichletBC.from_predicate(sm3, lambda x: x[:, 1] <= 1e-12, value=0.0),
        fx.DirichletBC.from_predicate(sm3, lambda x: x[:, 1] >= 2.0 - 1e-12, value=[0.0, 0.015]),
    ]
    prob3 = fx.Problem(sp3, phys3, dirichlet_bcs=bcs3, contributions=[coh3])
    p3_het = {**coh3.default_params(), "sigma_max": jnp.array([12.0, 25.0, 40.0], dtype=jnp.float64)}
    sol3 = prob3.solve(contrib_params=(p3_het,))
    assert bool(sol3.solver_info.converged)
    f3 = coh3.evaluate_fields(sol3.u_flat, state=sol3.contrib_states[0], params=p3_het)
    assert float(jnp.mean(sol3.contrib_states[0]["damage"][0])) > 0.0
    assert float(jnp.mean(sol3.contrib_states[0]["damage"][2])) == 0.0
    # Stronger intact right element carries strictly higher normal traction than damaged left element
    assert float(jnp.mean(f3["traction_local"][2, :, 0])) > float(jnp.mean(f3["traction_local"][0, :, 0]))
