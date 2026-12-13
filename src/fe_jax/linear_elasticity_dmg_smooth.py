"""
Smoothing (the smoothed update): a variant of the standard update damage_elastic_isotropic_vmap
(linear_elasticity_dmg.py) in which the two initiation switches are smoothed. It is a baseline for comparison
with FD, Black-box AD and the event-resolved update (linear_elasticity_dmg_resolved.py).

Both initiation switches (damage criterion, yield criterion) become a sigmoid of the lagged criterion,
s = sigmoid(c / (alpha * c_ref)), with c_ref = 2 eps_c eps_t for damage and 2 sigmay_c sigmay_t for yield
(the criterion at zero strain or stress is -c_ref). The switched update is weighted by s.

The recorded initiation values tau0 and vM0 cannot be weighted the same way, since they are recorded once.
They become smoothed first-crossing records:
    tau0 = sum_k w_k 0.999 tau_k / sum_k w_k,   with w_k = s_k prod_{j<k} (1 - s_j),
and the same for vM0 with the von Mises stress (no 0.999 factor), as in the standard update. Each is carried
as an accumulated sum and a record fraction L = sum_k w_k.
As alpha -> 0 this is the standard update. Any alpha > 0 changes the forward result, also before initiation,
where s > 0.

ISV layout (14): [eps(3), stress(3), d, Y, tau0 sum, vM0 sum, dt, L damage, L yield, alpha]

"""
import jax
import jax.numpy as jnp

from .utils import rank2_tensor_to_voigt, rank2_voigt_to_tensor
from .dmg_eqs_vmap import *

N_ISV_SMOOTH = 14


@jax.custom_jvp
def _ratio(acc, L):
    """
    acc / L, with a derivative that stays finite when L is tiny (see _ratio_jvp).
    It is a separate function only because jax.custom_jvp attaches a derivative rule to a whole function.
    """
    return acc / L


@_ratio.defjvp
def _ratio_jvp(primals, tangents):
    # JAX's own derivative of a / b multiplies by 1 / b**2. Before the criterion is reached, the record fraction L
    # is as small as 1e-200 when alpha is small, so L**2 underflows to 0 and the derivative becomes inf or nan
    # (in forward and reverse mode). The same derivative written with a single division by L stays finite:
    #     d(acc / L) = (d_acc - (acc / L) d_L) / L
    acc, L = primals
    d_acc, d_L = tangents
    value = acc / L
    d_value = (d_acc - value * d_L) / L
    return value, d_value


def _accumulate_onset_value(acc, L, s, value):
    """
    Accumulates the onset value tau0 (or vM0): the smoothed version of the standard model's one-time record.
    Standard model: the record is set to value at the first step where the criterion is > 0, then stays constant.
    Here a step can set the record only as far as the criterion is on (weight s) and the record is not yet
    set (weight 1 - L), so this step's value gets the weight w = s * (1 - L).
        L   = sum of the weights so far (0: not set, 1: fully set)
        acc = weighted sum of the values so far
        onset value = acc / L, the weighted mean of the values
    Once L = 1 the weight is 0 and the onset value stays constant, as in the standard model.
    Returns (new accumulated sum, new record fraction, current onset value).
    """
    w = s * (1 - L)
    acc = acc + w * value
    L = L + w
    # L = 0 (nothing accumulated yet, so acc = 0 too) would give 0 / 0; dividing by 1 gives onset value 0 instead
    onset_value = _ratio(acc, jnp.where(L > 0, L, 1.0))
    return acc, L, onset_value


@jax.tree_util.Partial
@jax.jit
def update_one_q_smooth(eps_dd, state_i, mat_param_m, C_ss):
        # Extract state
        prev_eps    = state_i[:3]
        prev_stress = state_i[3:6]
        d, Y, tau0_acc, vM0_acc, dt = state_i[6:11]
        L_dmg, L_yield, alpha = state_i[11:14]

        # === DAMAGE ===
        c_ref = 2 * mat_param_m[5] * mat_param_m[6]
        s_dmg = jax.nn.sigmoid(calc_dmg_crit(prev_eps, mat_param_m) / (alpha * c_ref))
        tau = calc_tau(prev_eps, C_ss)
        tau0_acc, L_dmg, tau0 = _accumulate_onset_value(tau0_acc, L_dmg, s_dmg, 0.999 * tau)

        # "On" branch: damage update of the standard model (calc_d)
        G = calc_G(tau, tau0, mat_param_m)
        Y_on, d_on = calc_d_Y(G, Y, d, dt, mat_param_m)
        # "Off" branch: d and Y unchanged
        d_off = d
        Y_off = Y
        # Blend of the two branches; replaces the jax.lax.cond(dmg_crit > 0, ...) of the standard model
        update_d = d_off * (1 - s_dmg) + d_on * s_dmg
        update_Y = Y_off * (1 - s_dmg) + Y_on * s_dmg

        # === YIELD ===
        c_ref = 2 * mat_param_m[7] * mat_param_m[8]
        s_yield = jax.nn.sigmoid(calc_yield_crit(prev_stress, mat_param_m) / (alpha * c_ref))
        von_Mises = calc_von_Mises(prev_stress)
        vM0_acc, L_yield, vM0 = _accumulate_onset_value(vM0_acc, L_yield, s_yield, von_Mises)

        # "On" branch: plastic tangent increment of the standard model (calc_update_Dmat)
        delta_C_on = calc_plastic_increment(prev_stress, vM0, mat_param_m, C_ss)
        # "Off" branch: no plastic increment (elastic)
        delta_C_off = jnp.zeros_like(C_ss)
        # Blend of the two branches; replaces the jax.lax.cond(yield_crit > 0, ...) of the standard model
        delta_C = delta_C_off * (1 - s_yield) + delta_C_on * s_yield

        # === STRESS ===
        eps_vogit = rank2_tensor_to_voigt(eps_dd)
        d_eps_vogit = eps_vogit - prev_eps

        d_stress_vogit = (C_ss + delta_C) @ d_eps_vogit
        stress_vogit = prev_stress + d_stress_vogit
        stress_dmg = (1 - update_d) * stress_vogit
        stress_dd = rank2_voigt_to_tensor(stress_dmg)

        # === Update state ===
        update_state_i = state_i.at[0:3].set(eps_vogit)
        update_state_i = update_state_i.at[3:6].set(stress_vogit)
        update_state_i = update_state_i.at[6].set(update_d)
        update_state_i = update_state_i.at[7].set(update_Y)
        update_state_i = update_state_i.at[8].set(tau0_acc)
        update_state_i = update_state_i.at[9].set(vM0_acc)
        update_state_i = update_state_i.at[11].set(L_dmg)
        update_state_i = update_state_i.at[12].set(L_yield)

        return stress_dd, update_state_i


@jax.tree_util.Partial
@jax.jit
def damage_elastic_isotropic_smooth_vmap(eps_qdd: jnp.ndarray, material_params: jnp.ndarray, internal_state_qi: jnp.ndarray):
    """
    Smoothed damage_elastic_isotropic_vmap (2D plane strain only). internal_state_qi has N_ISV_SMOOTH = 14
    columns; the last one holds the relative sigmoid width alpha.
    """
    if eps_qdd.shape[2] != 2:
        raise RuntimeError("The smoothed damage model is implemented for 2D plane strain only.")

    E  = material_params[..., 0]
    nu = material_params[..., 1]
    zero = jnp.zeros_like(nu)
    coef = E / ((1 + nu) * (1 - 2 * nu))
    C_qss = (coef * jnp.array(
            [
                [1 - nu, nu,     zero],
                [nu,     1 - nu, zero],
                [zero,   zero,   (1 - 2 * nu) / 2.0]
            ]
        )).transpose((2, 0, 1))

    update_stress_qdd, update_internal_state_qi = jax.vmap(update_one_q_smooth)(
                                                            eps_qdd,                # (Q, 2, 2)
                                                            internal_state_qi,      # (Q, 14)
                                                            material_params,        # (Q, M)
                                                            C_qss)                  # (Q, 3, 3)
    return update_stress_qdd, update_internal_state_qi
