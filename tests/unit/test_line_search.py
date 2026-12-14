import pytest
import jax
import jax.numpy as jnp
from fe_jax.fea import line_search


def test_line_search_full_step_accepted():
    """Verify that a step that already satisfies the Armijo condition is accepted at alpha=1.0."""
    # Linear residual: R(u) = u - target
    # u_0 = 10.0, delta_u = -10.0 (Newton step to exact root 0)
    target = jnp.array([0.0])
    u_0 = jnp.array([10.0])
    delta_u = jnp.array([-10.0])
    
    def residual_func(u):
        return u - target

    R_0 = residual_func(u_0)
    phi_max_history = 0.5 * jnp.sum(R_0**2)

    u_next, R_next, alpha = line_search(
        u_f=u_0,
        delta_u=delta_u,
        R_f=R_0,
        residual_func=residual_func,
        phi_max_history=phi_max_history,
        max_backtracks=5,
        fallback_alpha=1.0,
        growth_scale=1.0,
        c1=1e-4,
    )

    assert jnp.isclose(alpha, 1.0)
    assert jnp.allclose(u_next, target)
    assert jnp.allclose(R_next, jnp.array([0.0]))


def test_line_search_backtracks_for_convex_nonlinear():
    """Verify that when alpha=1.0 overshoots into a high-residual region, it backtracks via quadratic fit."""
    # Nonlinear scalar residual: R(u) = u^3 - 1
    # Target root is u = 1.0. At u = 2.0, R = 7.0.
    # Suppose delta_u = -4.0 (an overshoot).
    # At alpha=1.0: u_trial = 2 - 4 = -2, R_trial = -9, phi(1) = 40.5 > phi(0) = 24.5 (rejected).
    # Quadratic interpolation backtracks to alpha ~ 0.477, which is accepted.
    u_0 = jnp.array([2.0])
    delta_u = jnp.array([-4.0])

    def residual_func(u):
        return u**3 - 1.0

    R_0 = residual_func(u_0)  # 7.0
    phi_max_history = 0.5 * jnp.sum(R_0**2)  # 24.5

    u_next, R_next, alpha = line_search(
        u_f=u_0,
        delta_u=delta_u,
        R_f=R_0,
        residual_func=residual_func,
        phi_max_history=phi_max_history,
        max_backtracks=5,
        fallback_alpha=1.0,
        growth_scale=1.0,
        c1=1e-4,
    )

    # alpha should have backtracked from 1.0 via quadratic interpolation (~0.477)
    assert alpha < 1.0
    assert 0.1 <= alpha <= 0.5
    phi_next = 0.5 * jnp.sum(R_next**2)
    assert phi_next <= phi_max_history


def test_line_search_non_monotone_accepts_spike_within_window():
    """
    Verify that a transient residual spike (e.g. from contact spring engagement)
    is ACCEPTED if it remains below growth_scale * phi_max_history.
    """
    # Suppose current residual is ||R_k|| = 1.0, but previous history had ||R_{k-1}|| = 10.0.
    # A trial step at alpha=1.0 produces ||R_trial|| = 2.0.
    # A monotone line search would REJECT this (2.0 > 1.0).
    # The non-monotone line search with phi_max_history = 0.5 * 10^2 = 50.0 should ACCEPT alpha=1.0.
    u_0 = jnp.array([0.0])
    delta_u = jnp.array([1.0])

    def residual_func(u):
        # When u=0, R=1.0; when u=1, R=2.0 (spike!)
        return jnp.where(u > 0.5, jnp.array([2.0]), jnp.array([1.0]))

    R_0 = residual_func(u_0)  # norm = 1.0
    phi_max_history = 0.5 * (10.0**2)  # previous iteration had norm = 10.0 -> phi = 50.0

    u_next, R_next, alpha = line_search(
        u_f=u_0,
        delta_u=delta_u,
        R_f=R_0,
        residual_func=residual_func,
        phi_max_history=phi_max_history,
        max_backtracks=5,
        fallback_alpha=1.0,
        growth_scale=1.0,
        c1=1e-4,
    )

    # In non-monotone line search, alpha=1.0 is accepted because phi(1) = 2.0 <= 50.0
    assert jnp.isclose(alpha, 1.0)
    assert jnp.allclose(u_next, jnp.array([1.0]))
    assert jnp.isclose(jnp.linalg.norm(R_next), 2.0)


def test_line_search_rejects_spike_exceeding_window():
    """
    Verify that a spike exceeding growth_scale * phi_max_history is REJECTED
    and forces backtracking.
    """
    u_0 = jnp.array([0.0])
    delta_u = jnp.array([1.0])

    def residual_func(u):
        # At alpha=1.0 (u=1.0): R=15.0 -> phi = 112.5 (exceeds phi_max=50.0)
        # At alpha<=0.5 (u<=0.5): R=5.0 -> phi = 12.5 (within phi_max=50.0)
        return jnp.where(u > 0.75, jnp.array([15.0]), jnp.array([5.0]))

    R_0 = jnp.array([1.0])
    phi_max_history = 0.5 * (10.0**2)  # 50.0

    u_next, R_next, alpha = line_search(
        u_f=u_0,
        delta_u=delta_u,
        R_f=R_0,
        residual_func=residual_func,
        phi_max_history=phi_max_history,
        max_backtracks=5,
        fallback_alpha=1.0,
        growth_scale=1.0,
        c1=1e-4,
    )

    # alpha=1.0 gave 112.5 > 50.0, so it backtracks into [0.1, 0.5]
    assert alpha <= 0.5
    assert jnp.isclose(jnp.linalg.norm(R_next), 5.0)


def test_line_search_fallback_on_max_backtracks():
    """Verify that when no trial step satisfies the condition, fallback_alpha is returned."""
    u_0 = jnp.array([0.0])
    delta_u = jnp.array([1.0])

    # Always terrible residual
    def residual_func(u):
        return jnp.array([1000.0])

    R_0 = jnp.array([1.0])
    phi_max_history = 0.5 * (1.0**2)
    fallback_alpha = 0.123

    u_next, R_next, alpha = line_search(
        u_f=u_0,
        delta_u=delta_u,
        R_f=R_0,
        residual_func=residual_func,
        phi_max_history=phi_max_history,
        max_backtracks=3,
        fallback_alpha=fallback_alpha,
        growth_scale=1.0,
        c1=1e-4,
    )

    assert jnp.isclose(alpha, fallback_alpha)


def test_line_search_cubic_backtrack_multi_step():
    """Verify that multiple backtracks exercise both quadratic (n=0) and cubic (n>=1) fits."""
    u_0 = jnp.array([2.0])
    delta_u = jnp.array([-4.0])

    # Construct a function where:
    # alpha=1.0 (u=-2) -> R=50.0 (rejected)
    # first backtrack ~0.47 (u~0.12) -> R=20.0 (rejected)
    # cubic backtrack -> accepted
    def residual_func(u):
        return jnp.where(u < -1.0, 50.0, jnp.where(u < 0.5, 20.0, u**3 - 1.0))

    R_0 = residual_func(u_0)  # 7.0
    phi_max_history = 0.5 * jnp.sum(R_0**2)  # 24.5

    u_next, R_next, alpha = line_search(
        u_f=u_0,
        delta_u=delta_u,
        R_f=R_0,
        residual_func=residual_func,
        phi_max_history=phi_max_history,
        max_backtracks=5,
        fallback_alpha=0.01,
        growth_scale=1.0,
        c1=1e-4,
    )

    # Should have backtracked at least twice, reaching a smaller alpha that is accepted
    assert alpha < 0.4
    assert alpha > 0.01  # Not fallback
    phi_next = 0.5 * jnp.sum(R_next**2)
    assert phi_next <= phi_max_history


def test_line_search_jit_compatible():
    """Verify that line_search executes under jax.jit without tracer errors."""
    u_0 = jnp.array([5.0])
    delta_u = jnp.array([-5.0])
    R_0 = jnp.array([5.0])

    def residual_func(u):
        return u

    @jax.jit
    def run_ls(u, du, r, phi_max):
        return line_search(
            u_f=u,
            delta_u=du,
            R_f=r,
            residual_func=residual_func,
            phi_max_history=phi_max,
            max_backtracks=5,
            fallback_alpha=1.0,
            growth_scale=1.0,
            c1=1e-4,
        )

    phi_max = 0.5 * jnp.sum(R_0**2)
    u_next, R_next, alpha = run_ls(u_0, delta_u, R_0, phi_max)
    assert jnp.isclose(alpha, 1.0)
    assert jnp.allclose(u_next, jnp.array([0.0]))
