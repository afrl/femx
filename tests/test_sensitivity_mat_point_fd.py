"""
FD: central finite-difference sensitivities of s11 to the 11 matrix (epoxy) parameters at a single
material point, with the standard update damage_elastic_isotropic_vmap (linear_elasticity_dmg.py), a very
small load step and several relative FD step sizes h.

Four of the parameters (eps_c, eps_t, sigmay_c, sigmay_t) appear only in the yield and damage
criteria, which are checked on the previous step's state. Changing one of them changes s11 only if the
change moves an onset to another load step. E and nu enter both the stress and the criteria. The other
five (P1, P2, mu_visc, H_ro, n_ro) enter only the stress update. This script checks what FD gives for
each parameter at each h when the load step is very small (N_STEPS load steps).

The loading is the strain path of test_sensitivity_mat_point_black_box.py (imported from there): e11 goes
from 0 to STRAIN_MAX in N_STEPS load steps, and dt = 10 / N_STEPS. The sensitivity is the change in s11
per 100 % change in the parameter p (MPa):
    p * ds11/dp ~ (s11(p (1 + h)) - s11(p (1 - h))) / (2 h)

Saved to tests/output/fd_sensitivity_single_mat_point/:
    fd_h_sweep_t{N_STEPS}.npz
        sens            (H, 11, S)   p * ds11/dp at every SAVE_EVERY-th step
        max_abs_sens    (H, 11)      max over all N_STEPS steps of |p * ds11/dp|
        h               (H,)
        applied_strain  (S,)         applied e11 at the saved steps
        s11             (S,)         nominal damaged s11 at the saved steps
        theta           (11,)        nominal parameter values
        param_names     (11,)
    fd_h_sweep_t{N_STEPS}.png        p * ds11/dp along the loading, one panel per parameter, one line per h

Run from the repo root (on the CPU, about 1.5 minutes):
    python tests/test_sensitivity_mat_point_fd.py
"""
import os
import time

import numpy as np
import matplotlib
import jax

# ---------------------------------------------------------------- settings
# A single material point runs faster on the CPU than on a GPU (one tiny update per scan step)
RUN_ON_CPU = True
OUT_DIR = "tests/output/fd_sensitivity_single_mat_point"
# Number of load steps; the strain increment is STRAIN_MAX / N_STEPS = 1.6e-7
N_STEPS = 512000
# Relative FD step sizes, one per decade, largest first
H_FD = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]
# Keep every SAVE_EVERY-th step in the saved curves and the figure (4000 points per curve);
# max_abs_sens uses every step
SAVE_EVERY = 128
# -------------------------------------------------------------------------

if RUN_ON_CPU:
    jax.config.update("jax_platforms", "cpu")
jax.config.update("jax_enable_x64", True)
from fe_jax.plot_results import plot_grid_vs_strain, dmg_onsets, PARAM_NAMES, CMAP_FD, SENS_LABEL
from test_sensitivity_mat_point_black_box import STRAIN_MAX, strain_path, param_names, nominal_params, make_run


def test_fd():
    params_qm = nominal_params()
    theta = np.asarray(params_qm[0])
    run = make_run(N_STEPS)
    strain = strain_path(N_STEPS)
    h = np.array(H_FD)

    # Nominal run
    s11, isv = run(params_qm)
    s11 = np.asarray(s11)
    isv = np.asarray(isv)

    # Steps kept in the saved curves and the figure
    saved_steps = np.arange(SAVE_EVERY - 1, N_STEPS, SAVE_EVERY)

    sens = np.zeros((len(h), len(param_names), len(saved_steps)))
    max_abs_sens = np.zeros((len(h), len(param_names)))
    for k in range(len(param_names)):
        for a in range(len(h)):
            # Central FD of the whole s11 curve
            s11_plus = np.asarray(run(params_qm.at[:, k].multiply(1 + h[a]))[0])
            s11_minus = np.asarray(run(params_qm.at[:, k].multiply(1 - h[a]))[0])
            sens_full = (s11_plus - s11_minus) / (2 * h[a])
            sens[a, k] = sens_full[saved_steps]
            max_abs_sens[a, k] = np.max(np.abs(sens_full))

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"fd_h_sweep_t{N_STEPS}.npz")
    np.savez(out_path, sens=sens, max_abs_sens=max_abs_sens, h=h, applied_strain=strain[saved_steps],
             s11=s11[saved_steps], theta=theta, param_names=np.array(param_names))
    print(f"Saved {sens.shape} to {out_path}")

    print(f"{N_STEPS} load steps, strain increment {STRAIN_MAX / N_STEPS:.1e}")
    print(f"max over all {N_STEPS} steps of |p ds11/dp| (MPa)")
    print(f"{'h':8s}" + "".join(f"{name:>10s}" for name in param_names))
    for a in range(len(h)):
        print(f"{h[a]:<8.0e}" + "".join(f"{v:10.4g}" for v in max_abs_sens[a]))

    # One curve per h, from the largest (dark purple) to the smallest (yellow)
    shades = matplotlib.colormaps[CMAP_FD](np.linspace(0, 0.9, len(h)))
    curves = []
    for a in range(len(h)):
        curves.append((sens[a].T, f"h = {h[a]:.0e}", {'color': shades[a], 'linewidth': 2}))

    # Yield and damage onsets of the nominal run, from every step
    onsets = dmg_onsets(100 * strain, isv)
    save_path = os.path.join(OUT_DIR, f"fd_h_sweep_t{N_STEPS}.png")
    plot_grid_vs_strain(100 * strain[saved_steps], curves, PARAM_NAMES, save_path, onsets, ylabel=SENS_LABEL,
                        suptitle=f"FD sensitivity, {N_STEPS} load steps (strain increment {STRAIN_MAX / N_STEPS:.1e})")
    print(f"Saved {save_path}")

    return


if __name__ == "__main__":
    t_start = time.perf_counter()
    test_fd()
    print("Time used:", time.perf_counter() - t_start)
