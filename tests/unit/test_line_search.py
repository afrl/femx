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
    R_max_history = jnp.linalg.norm(R_0)

    u_next, R_next, alpha = line_search(
        u_f=u_0,
        delta_u=delta_u,
        R_f=R_0,
        residual_func=residual_func,
        R_max_history=R_max_history,
        max_backtracks=5,
        fallback_alpha=1.0,
        growth_scale=1.0,
        c1=1e-4,
    )

    assert jnp.isclose(alpha, 1.0)
    assert jnp.allclose(u_next, target)
    assert jnp.allclose(R_next, jnp.array([0.0]))


def test_line_search_backtracks_for_convex_nonlinear():
    """Verify that when alpha=1.0 overshoots into a high-residual region, it backtracks."""
    # Nonlinear scalar residual: R(u) = u^3 - 1
    # Target root is u = 1.0. At u = 2.0, R = 7.0.
    # Suppose delta_u = -4.0 (an overshoot).
    # At alpha=1.0: u_trial = 2 - 4 = -2, R_trial = -9, ||R_trial|| = 9.0 > ||R_0|| = 7.0 (rejected).
    # At alpha=0.5: u_trial = 2 - 2 = 0, R_trial = -1, ||R_trial|| = 1.0 < ||R_0|| = 7.0 (accepted).
    u_0 = jnp.array([2.0])
    delta_u = jnp.array([-4.0])

    def residual_func(u):
        return u**3 - 1.0

    R_0 = residual_func(u_0)  # 7.0
    R_max_history = jnp.linalg.norm(R_0)

    u_next, R_next, alpha = line_search(
        u_f=u_0,
        delta_u=delta_u,
        R_f=R_0,
        residual_func=residual_func,
        R_max_history=R_max_history,
        max_backtracks=5,
        fallback_alpha=1.0,
        growth_scale=1.0,
        c1=1e-4,
    )

    # alpha should have backtracked from 1.0 to 0.5 or lower
    assert alpha < 1.0
    norm_R_next = jnp.linalg.norm(R_next)
    assert norm_R_next <= R_max_history - 1e-4 * alpha * jnp.linalg.norm(R_0)


def test_line_search_non_monotone_accepts_spike_within_window():
    """
    Verify that a transient residual spike (e.g. from contact spring engagement)
    is ACCEPTED if it remains below growth_scale * R_max_history.
    """
    # Suppose current residual is ||R_k|| = 1.0, but previous history had ||R_{k-1}|| = 10.0.
    # A trial step at alpha=1.0 produces ||R_trial|| = 2.0.
    # A monotone line search would REJECT this (2.0 > 1.0).
    # The non-monotone line search with R_max_history=10.0 should ACCEPT alpha=1.0.
    u_0 = jnp.array([0.0])
    delta_u = jnp.array([1.0])

    def residual_func(u):
        # When u=0, R=1.0; when u=1, R=2.0 (spike!)
        return jnp.where(u > 0.5, jnp.array([2.0]), jnp.array([1.0]))

    R_0 = residual_func(u_0)  # norm = 1.0
    R_max_history = 10.0      # previous iteration had norm = 10.0

    u_next, R_next, alpha = line_search(
        u_f=u_0,
        delta_u=delta_u,
        R_f=R_0,
        residual_func=residual_func,
        R_max_history=R_max_history,
        max_backtracks=5,
        fallback_alpha=1.0,
        growth_scale=1.0,
        c1=1e-4,
    )

    # In non-monotone line search, alpha=1.0 is accepted because 2.0 <= 10.0 - 1e-4 * 1.0 * 1.0
    assert jnp.isclose(alpha, 1.0)
    assert jnp.allclose(u_next, jnp.array([1.0]))
    assert jnp.isclose(jnp.linalg.norm(R_next), 2.0)


def test_line_search_rejects_spike_exceeding_window():
    """
    Verify that a spike exceeding growth_scale * R_max_history is REJECTED
    and forces backtracking.
    """
    u_0 = jnp.array([0.0])
    delta_u = jnp.array([1.0])

    def residual_func(u):
        # At alpha=1.0 (u=1.0): R=15.0 (exceeds R_max=10.0)
        # At alpha=0.5 (u=0.5): R=5.0 (within R_max=10.0)
        return jnp.where(u > 0.75, jnp.array([15.0]), jnp.array([5.0]))

    R_0 = jnp.array([1.0])
    R_max_history = 10.0

    u_next, R_next, alpha = line_search(
        u_f=u_0,
        delta_u=delta_u,
        R_f=R_0,
        residual_func=residual_func,
        R_max_history=R_max_history,
        max_backtracks=5,
        fallback_alpha=1.0,
        growth_scale=1.0,
        c1=1e-4,
    )

    # alpha=1.0 gave 15.0 > 10.0, so it must backtrack to 0.5 (where R=5.0 <= 10.0)
    assert jnp.isclose(alpha, 0.5)
    assert jnp.isclose(jnp.linalg.norm(R_next), 5.0)


def test_line_search_fallback_on_max_backtracks():
    """Verify that when no trial step satisfies the condition, fallback_alpha is returned."""
    u_0 = jnp.array([0.0])
    delta_u = jnp.array([1.0])

    # Always terrible residual
    def residual_func(u):
        return jnp.array([1000.0])

    R_0 = jnp.array([1.0])
    R_max_history = 1.0
    fallback_alpha = 0.123

    u_next, R_next, alpha = line_search(
        u_f=u_0,
        delta_u=delta_u,
        R_f=R_0,
        residual_func=residual_func,
        R_max_history=R_max_history,
        max_backtracks=3,
        fallback_alpha=fallback_alpha,
        growth_scale=1.0,
        c1=1e-4,
    )

    assert jnp.isclose(alpha, fallback_alpha)


def test_line_search_jit_compatible():
    """Verify that line_search executes under jax.jit without tracer errors."""
    u_0 = jnp.array([5.0])
    delta_u = jnp.array([-5.0])
    R_0 = jnp.array([5.0])

    def residual_func(u):
        return u

    @jax.jit
    def run_ls(u, du, r, r_max):
        return line_search(
            u_f=u,
            delta_u=du,
            R_f=r,
            residual_func=residual_func,
            R_max_history=r_max,
            max_backtracks=5,
            fallback_alpha=1.0,
            growth_scale=1.0,
            c1=1e-4,
        )

    u_next, R_next, alpha = run_ls(u_0, delta_u, R_0, 5.0)
    assert jnp.isclose(alpha, 1.0)
    assert jnp.allclose(u_next, jnp.array([0.0]))
