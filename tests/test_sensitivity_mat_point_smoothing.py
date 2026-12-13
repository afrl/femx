"""
Smoothing: AD sensitivities of s11 to the 11 matrix (epoxy) parameters at a single material point, through the
whole loading history, with the smoothed update damage_elastic_isotropic_smooth_vmap
(linear_elasticity_dmg_smooth.py) in place of damage_elastic_isotropic_vmap. This is the Smoothing version of
test_sensitivity_mat_point_black_box.py.

The smoothed update replaces the two initiation switches by sigmoids of the lagged criteria, of relative width
alpha, and records tau0 and vM0 as smoothed first crossings. Any alpha > 0 changes the forward result, so this is
the derivative of a different forward model.

The loading and nominal parameters are imported from test_sensitivity_mat_point_black_box.py, so the runs can be
compared column by column.

The smoothed model carries 14 ISVs: [eps(3), stress(3), D, Y, tau0 sum, vM0 sum, dt, record fraction of tau0,
record fraction of vM0, alpha]. Slots 8 and 9 hold the weighted sums, not the recorded values, so the saved `data`
replaces them by the recorded values sum / record fraction. That keeps the (T, 22) layout and meaning of the
Black-box AD and Event-resolved runs.

Saved to tests/output/sensitivity_mat_point_smoothing/dmg_grad_smooth_mp_t{T_TOTAL}_alpha{ALPHA:g}.npz:
    data             (T, 22)  [:, 0:11]  ISV after step n (isv_names), tau0 and vM0 as recorded values
                              [:, 11:22] AD ds11_n/dp, unscaled (param_names); multiply by theta for
                                         p * ds11/dp in MPa
    columns          (22,)    names of the data columns
    s11              (T,)     damaged s11, the quantity being differentiated
    record_fraction  (T, 2)   record fraction of tau0 and of vM0 (0 = nothing recorded, 1 = fully recorded)
    applied_strain, theta, alpha, param_names, isv_names
and the figures dmg_grad_smooth_alpha{ALPHA:g}_param_grads.png and ..._isvs.png next to it. In the figures
tau0 and vM0 are drawn as 0 until their record fraction reaches 1/2, so the onset lines mark where the smoothed
switch is half on.

Run from the repo root:
    python tests/test_sensitivity_mat_point_smoothing.py
"""
import os
import time

import numpy as np
import jax
import jax.numpy as jnp
jax.config.update("jax_enable_x64", True)   # False gives incorrect results
from fe_jax.linear_elasticity_dmg_smooth import damage_elastic_isotropic_smooth_vmap, N_ISV_SMOOTH
from fe_jax.plot_results import plot_dmg_sensitivity
from test_sensitivity_mat_point_black_box import (Q, T_TOTAL, E22_RATIO, E12_RATIO, strain_path, param_names,
                                                  isv_names, nominal_params)

# ---------------------------------------------------------------- settings
OUT_DIR = "tests/output/sensitivity_mat_point_smoothing"
# Relative sigmoid width of the smoothed switches; the value used for the 1-fiber RVE (build_problem)
ALPHA = 0.03
# -------------------------------------------------------------------------

applied_strain = strain_path(T_TOTAL)


def initial_isv(t_total, alpha):
    dt = 10/t_total    # the loading always takes pseudo-time 10, so dt shrinks with the strain increment
    isv_qi = jnp.zeros(shape=(Q, N_ISV_SMOOTH))
    isv_qi = isv_qi.at[...,0:3].set(0)    # e11, e22, e12
    isv_qi = isv_qi.at[...,3:6].set(0)    # s11, s22, s12
    isv_qi = isv_qi.at[...,6]  .set(0)    # D       damage parameter
    isv_qi = isv_qi.at[...,7]  .set(0)    # Y       damage threshold
    isv_qi = isv_qi.at[...,8]  .set(0)    # weighted sum of tau0
    isv_qi = isv_qi.at[...,9]  .set(0)    # weighted sum of vM0
    isv_qi = isv_qi.at[...,10] .set(dt)   # dt
    isv_qi = isv_qi.at[...,11] .set(0)    # record fraction of tau0
    isv_qi = isv_qi.at[...,12] .set(0)    # record fraction of vM0
    isv_qi = isv_qi.at[...,13] .set(alpha)  # relative sigmoid width
    return isv_qi


def make_run(t_total, alpha):
    """Jitted run(params_qm) -> (damaged s11 (T,), ISV after each step (T, 14)) for the whole loading
    in t_total load steps, with sigmoid width alpha."""
    isv_qi = initial_isv(t_total, alpha)
    # Proportional strain path, (T, Q, 2, 2); the tensor holds half the engineering shear
    eps_dd = jnp.array([[1.0, 0.5 * E12_RATIO], [0.5 * E12_RATIO, E22_RATIO]])
    eps_tqdd = jnp.asarray(strain_path(t_total))[:, None, None, None] * eps_dd

    @jax.jit
    def run(params_qm):
        def step(isv_qi, eps_qdd):
            stress_qdd, isv_qi = damage_elastic_isotropic_smooth_vmap(eps_qdd, params_qm, isv_qi)
            return isv_qi, (stress_qdd[0, 0, 0], isv_qi[0])
        _, (s11_t, isv_ti) = jax.lax.scan(step, isv_qi, eps_tqdd)
        return s11_t, isv_ti

    return run


def recorded_values(isv_ti):
    """The 11 ISVs of the standard model from the 14 of the smoothed one: slots 8 and 9 become the recorded
    tau0 and vM0 (weighted sum / record fraction). Returns (isv (T, 11), record fractions (T, 2))."""
    isv_ti = np.asarray(isv_ti)
    record_fraction = isv_ti[:, 11:13]
    isv_11 = isv_ti[:, :11].copy()
    for j in range(2):
        L = record_fraction[:, j]
        L_safe = np.where(L > 0, L, 1.0)
        isv_11[:, 8 + j] = isv_ti[:, 8 + j] / L_safe
    return isv_11, record_fraction


def test_smoothing():
    params_qm = nominal_params()
    run = make_run(T_TOTAL, ALPHA)

    s11_t, isv_ti = run(params_qm)
    # d s11_n / d p_m at every step, (T, Q, M) -> (T, M)
    grad_tm = jax.jit(jax.jacfwd(lambda p: run(p)[0]))(params_qm)[:, 0, :]

    theta = np.asarray(params_qm[0])
    isv_11, record_fraction = recorded_values(isv_ti)
    data = np.concatenate([isv_11, np.asarray(grad_tm)], axis=1)   # (T, 22)
    columns = isv_names + [f"ds11/d{name}" for name in param_names]

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"dmg_grad_smooth_mp_t{T_TOTAL}_alpha{ALPHA:g}.npz")
    np.savez(out_path, data=data, columns=np.array(columns), s11=np.asarray(s11_t),
             record_fraction=record_fraction, applied_strain=applied_strain, theta=theta, alpha=ALPHA,
             param_names=np.array(param_names), isv_names=np.array(isv_names))

    # Onsets: first step where the record fraction reaches 1/2
    yield_step = int(np.argmax(record_fraction[:, 1] >= 0.5))
    damage_step = int(np.argmax(record_fraction[:, 0] >= 0.5))
    print(f"Saved {data.shape} to {out_path}")
    print(f"alpha = {ALPHA:g}: vM0 record half full at step {yield_step} ({100 * applied_strain[yield_step]:.2f} %), "
          f"tau0 record half full at step {damage_step} ({100 * applied_strain[damage_step]:.2f} %)")
    for k, name in enumerate(param_names):
        print(f"{name:9s} max|p ds11/dp|  Smoothing {np.max(np.abs(theta[k] * data[:, 11 + k])):10.3f}")

    # For the onset lines of the figures, tau0 and vM0 count as recorded once their record fraction reaches 1/2
    isv_plot = isv_11.copy()
    isv_plot[:, 8] = np.where(record_fraction[:, 0] >= 0.5, isv_11[:, 8], 0.0)
    isv_plot[:, 9] = np.where(record_fraction[:, 1] >= 0.5, isv_11[:, 9], 0.0)
    plot_dmg_sensitivity(applied_strain, theta * data[:, 11:22], isv_plot, OUT_DIR,
                         f'dmg_grad_smooth_alpha{ALPHA:g}', f'Smoothing, alpha = {ALPHA:g}')

    return


if __name__ == "__main__":
    t_start = time.perf_counter()
    test_smoothing()
    print("Time used:", time.perf_counter() - t_start)
