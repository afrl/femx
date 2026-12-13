"""
FD of the standard update against Event-resolved, at a single material point, with a very small load step.

FD             : central finite differences of s11 to the 11 matrix (epoxy) parameters with the standard update
                 damage_elastic_isotropic_vmap (linear_elasticity_dmg.py), at several relative FD step sizes h.
                 This is the same sweep as test_sensitivity_mat_point_fd.py.
Event-resolved : jax.jacfwd of s11 with the event-resolved update damage_elastic_isotropic_resolved_vmap
                 (linear_elasticity_dmg_resolved.py).

With the standard update, large-h FD at small load steps settles to the derivative of the model, and
small-h FD drops to the Black-box AD result (0 for the four criteria parameters). The question here is which
of the FD curves Event-resolved follows. At N_STEPS = 512000 the two forward models differ only by
O(strain increment), so their s11 curves are nearly the same; the script prints the largest gap.

The loading is the strain path of test_sensitivity_mat_point_black_box.py, which
test_sensitivity_mat_point_event_resolved.py repeats: e11 goes from 0 to STRAIN_MAX in N_STEPS load steps,
and dt = 10 / N_STEPS. The sensitivity is the change in s11 per 100 % change in the parameter p (MPa):
    FD             : p * ds11/dp ~ (s11(p (1 + h)) - s11(p (1 - h))) / (2 h)
    Event-resolved : p * ds11/dp

Saved to tests/output/fd_sensitivity_single_mat_point_resolve/:
    fd_plain_ad_resolve_t{N_STEPS}.npz
        sens            (H, 11, S)   FD p * ds11/dp at every SAVE_EVERY-th step
        sens_ad         (11, S)      Event-resolved p * ds11/dp at the same steps
        max_abs_sens    (H, 11)      max over all N_STEPS steps of |FD|
        max_abs_ad      (11,)        max over all N_STEPS steps of |Event-resolved|
        max_abs_diff    (H, 11)      max over all N_STEPS steps of |FD - Event-resolved|
        frac_off        (H, 11)      fraction of all N_STEPS steps where |FD - Event-resolved| > OFF_TOL * max
                                     |Event-resolved|
        h               (H,)
        applied_strain  (S,)         applied e11 at the saved steps
        s11             (S,)         nominal damaged s11 of the standard update at the saved steps
        s11_resolve     (S,)         nominal damaged s11 of the event-resolved update at the saved steps
        theta           (11,)        nominal parameter values
        param_names     (11,)
    fd_plain_ad_resolve_t{N_STEPS}.png
        FD along the loading, one panel per parameter, one line per h, Event-resolved on top

Run from the repo root (on the CPU, about 1.5 minutes):
    python tests/test_sensitivity_mat_point_fd_vs_event_resolved.py
"""
import os
import time

import numpy as np
import matplotlib
import jax

# ---------------------------------------------------------------- settings
# A single material point runs faster on the CPU than on a GPU (one tiny update per scan step)
RUN_ON_CPU = True
OUT_DIR = "tests/output/fd_sensitivity_single_mat_point_resolve"
# Number of load steps; the strain increment is STRAIN_MAX / N_STEPS = 1.6e-7
N_STEPS = 512000
# Relative FD step sizes, one per decade, largest first
H_FD = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]
# Keep every SAVE_EVERY-th step in the saved curves and the figure (4000 points per curve);
# max_abs_*, max_abs_diff and frac_off use every step
SAVE_EVERY = 128
# FD and AD count as different at a step when |FD - AD| is more than this fraction of max |AD|
OFF_TOL = 0.01
# -------------------------------------------------------------------------

if RUN_ON_CPU:
    jax.config.update("jax_platforms", "cpu")
jax.config.update("jax_enable_x64", True)
from fe_jax.plot_results import plot_grid_vs_strain, dmg_onsets, PARAM_NAMES, CMAP_FD, SENS_LABEL, COLOR_AD
from test_sensitivity_mat_point_black_box import STRAIN_MAX, strain_path, param_names, nominal_params
from test_sensitivity_mat_point_black_box import make_run as make_run_standard
from test_sensitivity_mat_point_event_resolved import make_run as make_run_resolve


def test_fd_vs_event_resolved():
    params_qm = nominal_params()
    theta = np.asarray(params_qm[0])
    run_standard = make_run_standard(N_STEPS)
    run_resolve = make_run_resolve(N_STEPS)
    strain = strain_path(N_STEPS)
    h = np.array(H_FD)

    # Steps kept in the saved curves and the figure
    saved_steps = np.arange(SAVE_EVERY - 1, N_STEPS, SAVE_EVERY)

    # ---- Nominal runs of both models
    s11, isv = run_standard(params_qm)
    s11 = np.asarray(s11)
    isv = np.asarray(isv)
    s11_resolve = np.asarray(run_resolve(params_qm)[0])
    print(f"max over all steps of |s11 standard - s11 event-resolved| = {np.max(np.abs(s11 - s11_resolve)):.3e} MPa "
          f"(max |s11| = {np.max(np.abs(s11)):.2f} MPa)")

    # ---- Event-resolved (AD of the event-resolved update): d s11_n / d p_m at every step
    def s11_curve_resolve(params_qm):
        s11, isv = run_resolve(params_qm)
        return s11

    t_ad = time.perf_counter()
    grad_tqm = jax.jit(jax.jacfwd(s11_curve_resolve))(params_qm)    # (T, Q, M)
    grad_tm = np.asarray(grad_tqm[:, 0, :])                         # (T, M)
    sens_ad_full = theta * grad_tm                                   # p * ds11/dp, (T, M)
    max_abs_ad = np.max(np.abs(sens_ad_full), axis=0)
    print(f"Event-resolved done in {time.perf_counter() - t_ad:.1f} s")

    # ---- FD of the standard update, every parameter at every h
    t_fd = time.perf_counter()
    sens = np.zeros((len(h), len(param_names), len(saved_steps)))
    max_abs_sens = np.zeros((len(h), len(param_names)))
    max_abs_diff = np.zeros((len(h), len(param_names)))
    frac_off = np.zeros((len(h), len(param_names)))
    for k in range(len(param_names)):
        for a in range(len(h)):
            # Central FD of the whole s11 curve
            s11_plus = np.asarray(run_standard(params_qm.at[:, k].multiply(1 + h[a]))[0])
            s11_minus = np.asarray(run_standard(params_qm.at[:, k].multiply(1 - h[a]))[0])
            sens_full = (s11_plus - s11_minus) / (2 * h[a])
            sens[a, k] = sens_full[saved_steps]
            max_abs_sens[a, k] = np.max(np.abs(sens_full))
            # Gap to the Event-resolved curve over all steps
            gap = np.abs(sens_full - sens_ad_full[:, k])
            max_abs_diff[a, k] = np.max(gap)
            frac_off[a, k] = np.mean(gap > OFF_TOL * max_abs_ad[k])
    print(f"FD done in {time.perf_counter() - t_fd:.1f} s")

    sens_ad = sens_ad_full[saved_steps].T     # (M, S)

    # ---- Save
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"fd_plain_ad_resolve_t{N_STEPS}.npz")
    np.savez(out_path, sens=sens, sens_ad=sens_ad, max_abs_sens=max_abs_sens, max_abs_ad=max_abs_ad,
             max_abs_diff=max_abs_diff, frac_off=frac_off, h=h, applied_strain=strain[saved_steps],
             s11=s11[saved_steps], s11_resolve=s11_resolve[saved_steps], theta=theta,
             param_names=np.array(param_names))
    print(f"Saved {sens.shape} to {out_path}")

    # ---- Tables
    print(f"{N_STEPS} load steps, strain increment {STRAIN_MAX / N_STEPS:.1e}")
    print("FD: standard update.  Event-resolved: AD of the event-resolved update.")
    print(f"max over all {N_STEPS} steps of |p ds11/dp| (MPa)")
    print(f"{'':16s}" + "".join(f"{name:>10s}" for name in param_names))
    print(f"{'Event-resolved':16s}" + "".join(f"{v:10.4g}" for v in max_abs_ad))
    for a in range(len(h)):
        row_label = f"FD, h = {h[a]:.0e}"
        print(f"{row_label:16s}" + "".join(f"{v:10.4g}" for v in max_abs_sens[a]))

    print(f"max over all {N_STEPS} steps of |FD - Event-resolved| / max |Event-resolved|")
    print(f"{'h':8s}" + "".join(f"{name:>10s}" for name in param_names))
    for a in range(len(h)):
        print(f"{h[a]:<8.0e}" + "".join(f"{v:10.2e}" for v in max_abs_diff[a] / max_abs_ad))

    print(f"fraction of the {N_STEPS} steps where |FD - Event-resolved| > {OFF_TOL:.0%} of max |Event-resolved|")
    print(f"{'h':8s}" + "".join(f"{name:>10s}" for name in param_names))
    for a in range(len(h)):
        print(f"{h[a]:<8.0e}" + "".join(f"{v:10.4f}" for v in frac_off[a]))

    # ---- Figure: FD h sweep of the standard update with Event-resolved on top
    # One curve per h, from the largest (dark purple) to the smallest (yellow)
    shades = matplotlib.colormaps[CMAP_FD](np.linspace(0, 0.9, len(h)))
    curves = []
    for a in range(len(h)):
        curves.append((sens[a].T, f"FD, h = {h[a]:.0e}", {'color': shades[a], 'linewidth': 2}))
    curves.append((sens_ad.T, "Event-resolved", {'color': COLOR_AD, 'linewidth': 1.5, 'linestyle': '--'}))

    # Yield and damage onsets of the nominal standard-update run, from every step
    onsets = dmg_onsets(100 * strain, isv)
    save_path = os.path.join(OUT_DIR, f"fd_plain_ad_resolve_t{N_STEPS}.png")
    plot_grid_vs_strain(100 * strain[saved_steps], curves, PARAM_NAMES, save_path, onsets, ylabel=SENS_LABEL,
                        suptitle=f"FD (standard update) and Event-resolved, {N_STEPS} load steps "
                                 f"(strain increment {STRAIN_MAX / N_STEPS:.1e})")
    print(f"Saved {save_path}")

    return


if __name__ == "__main__":
    t_start = time.perf_counter()
    test_fd_vs_event_resolved()
    print("Time used:", time.perf_counter() - t_start)
