"""
The four sensitivity methods at a single material point, with a very small load step:
    FD              central finite differences of the standard update (damage_elastic_isotropic_vmap,
                    linear_elasticity_dmg.py) at several relative step sizes h
    Black-box AD    jax.jacfwd of the standard update
    Smoothing       jax.jacfwd of the smoothed update (damage_elastic_isotropic_smooth_vmap,
                    linear_elasticity_dmg_smooth.py) at several relative sigmoid widths alpha
    Event-resolved  jax.jacfwd of the event-resolved update (damage_elastic_isotropic_resolved_vmap,
                    linear_elasticity_dmg_resolved.py)

FD and Black-box AD differentiate the same forward model. Smoothing and Event-resolved each change the forward
model, so the script also prints how far their s11 is from the standard update's.

Reference: the errors in the tables are measured against FD at H_REF. It is the FD of the standard update, so it
does not use the event-resolved update. At N_STEPS = 512000, FD at h = 1e-2 and 1e-3 agree with the event-resolved
AD except in a window of width ~h around each onset (test_sensitivity_mat_point_fd_vs_event_resolved.py, 2026-11-16). Inside those
windows the FD is a secant across the onset, so the max-gap table is set by them; the fraction-of-steps table is
the one to read for agreement along the rest of the curve.

The loading is the strain path of test_sensitivity_mat_point_black_box.py: e11 goes from 0 to STRAIN_MAX in N_STEPS load steps, and
dt = 10 / N_STEPS. The sensitivity is the change in s11 per 100 % change in the parameter p (MPa):
    FD : p * ds11/dp ~ (s11(p (1 + h)) - s11(p (1 - h))) / (2 h)
    AD : p * ds11/dp

Saved to tests/output/four_methods_mat_point/:
    four_methods_t{N_STEPS}.npz
        sens_fd          (H, 11, S)   FD at every SAVE_EVERY-th step, one row per h
        sens_bb          (11, S)      Black-box AD
        sens_sm          (A, 11, S)   Smoothing AD, one row per alpha
        sens_er          (11, S)      Event-resolved AD
        sens_ref         (11, S)      the reference (FD at H_REF)
        max_abs_fd, max_abs_bb, max_abs_sm, max_abs_er, max_abs_ref
                                      max over all N_STEPS steps of |p * ds11/dp|
        max_rel_diff_fd, ..._bb, ..._sm, ..._er
                                      max over all N_STEPS steps of |method - reference| / max |reference|
        frac_off_fd, ..._bb, ..._sm, ..._er
                                      fraction of all N_STEPS steps where |method - reference| > OFF_TOL max |reference|
        s11              (S,)         nominal damaged s11 of the standard update
        s11_sm           (A, S)       nominal damaged s11 of the smoothed update, one row per alpha
        s11_er           (S,)         nominal damaged s11 of the event-resolved update
        s11_gap_sm (A,), s11_gap_er   max over all N_STEPS steps of |s11 - s11 of the standard update|
        h, alpha, h_ref, applied_strain (S,), theta (11,), param_names (11,)
    four_methods_t{N_STEPS}.png           FD at H_REF, Black-box AD, Smoothing at ALPHA_PLOT, Event-resolved
    fd_h_sweep_t{N_STEPS}.png             FD at every h, with Black-box AD and Event-resolved on top
    smoothing_alpha_sweep_t{N_STEPS}.png  Smoothing at every alpha, with Black-box AD and Event-resolved on top
    s11_t{N_STEPS}.png                    s11 of the three forward models

This replaces test_sensitivity_mat_point_fd_vs_event_resolved.py (FD and Event-resolved only), whose output is left in place.

Run from the repo root (on the CPU, about 3 minutes):
    python tests/test_four_methods_mat_point.py
"""
import os
import time

import numpy as np
import matplotlib
import jax

# ---------------------------------------------------------------- settings
# A single material point runs faster on the CPU than on a GPU (one tiny update per scan step)
RUN_ON_CPU = True
OUT_DIR = "tests/output/four_methods_mat_point"
# Number of load steps; the strain increment is STRAIN_MAX / N_STEPS = 1.6e-7
N_STEPS = 512000
# FD: relative step sizes, one per decade, largest first
H_FD = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]
# Smoothing: relative sigmoid widths, one per decade, largest first.
# At 512000 steps the sigmoid goes from 0.12 to 0.88 over about 9e5 * alpha load steps at the damage onset and
# 2e5 * alpha at first yield (alpha = 1e-5: 9 and 2 steps), so no alpha gives both switches the same width
ALPHA_SMOOTH = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
# Reference for the error tables: FD of the standard update at this h (must be one of H_FD)
H_REF = 1e-3
# The figure of the four methods shows Smoothing at this alpha (must be one of ALPHA_SMOOTH)
ALPHA_PLOT = 1e-4
# Keep every SAVE_EVERY-th step in the saved curves and the figures (4000 points per curve);
# the max and fraction tables use every step
SAVE_EVERY = 128
# A method counts as off the reference at a step when |method - reference| is more than this fraction of
# max |reference|
OFF_TOL = 0.01
# Colors of the four methods
COLOR_FD = "#285da8"
COLOR_BB = "#b0303f"
COLOR_SM = "#b5650b"
COLOR_ER = "#0d766c"
# -------------------------------------------------------------------------

if RUN_ON_CPU:
    jax.config.update("jax_platforms", "cpu")
jax.config.update("jax_enable_x64", True)
from matplotlib.figure import Figure
from fe_jax.plot_results import plot_grid_vs_strain, dmg_onsets, PARAM_NAMES, CMAP_FD, SENS_LABEL, DPI
from test_sensitivity_mat_point_black_box import STRAIN_MAX, strain_path, param_names, nominal_params
from test_sensitivity_mat_point_black_box import make_run as make_run_standard
from test_sensitivity_mat_point_event_resolved import make_run as make_run_resolved
from test_sensitivity_mat_point_smoothing import make_run as make_run_smooth


def fd_curves(run, params_qm, h):
    """p * ds11/dp of all 11 parameters at every step, by central FD of run with relative step h. (T, 11)"""
    sens_tm = np.zeros((N_STEPS, len(param_names)))
    for k in range(len(param_names)):
        s11_plus = np.asarray(run(params_qm.at[:, k].multiply(1 + h))[0])
        s11_minus = np.asarray(run(params_qm.at[:, k].multiply(1 - h))[0])
        sens_tm[:, k] = (s11_plus - s11_minus) / (2 * h)
    return sens_tm


def ad_curves(run, params_qm):
    """p * ds11/dp of all 11 parameters at every step, by forward-mode AD of run. (T, 11)"""
    def s11_curve(params_qm):
        s11, isv = run(params_qm)
        return s11

    grad_tqm = jax.jit(jax.jacfwd(s11_curve))(params_qm)    # (T, Q, M)
    theta = np.asarray(params_qm[0])
    return theta * np.asarray(grad_tqm[:, 0, :])


def compare_to_reference(sens_tm, sens_ref_tm):
    """Per parameter, for one method's curves sens_tm (T, 11) against the reference (T, 11):
    max over all steps of |sens|, max over all steps of |sens - ref| / max |ref|, and the fraction of steps
    where |sens - ref| > OFF_TOL * max |ref|."""
    max_abs_ref = np.max(np.abs(sens_ref_tm), axis=0)
    gap = np.abs(sens_tm - sens_ref_tm)
    max_abs = np.max(np.abs(sens_tm), axis=0)
    max_rel_diff = np.max(gap, axis=0) / max_abs_ref
    frac_off = np.mean(gap > OFF_TOL * max_abs_ref, axis=0)
    return max_abs, max_rel_diff, frac_off


def print_table(title, row_labels, rows, number_format):
    print(title)
    print(f"{'':20s}" + "".join(f"{name:>10s}" for name in param_names))
    for label, row in zip(row_labels, rows):
        print(f"{label:20s}" + "".join(format(v, number_format) for v in row))


def test_four_methods():
    params_qm = nominal_params()
    theta = np.asarray(params_qm[0])
    strain = strain_path(N_STEPS)
    h = np.array(H_FD)
    alpha = np.array(ALPHA_SMOOTH)
    i_ref = H_FD.index(H_REF)
    i_plot = ALPHA_SMOOTH.index(ALPHA_PLOT)

    # Steps kept in the saved curves and the figures
    saved_steps = np.arange(SAVE_EVERY - 1, N_STEPS, SAVE_EVERY)

    # Jitted runs of the whole loading, one per forward model (and one per alpha for Smoothing)
    run_standard = make_run_standard(N_STEPS)
    run_resolved = make_run_resolved(N_STEPS)
    run_smooth = []
    for a in range(len(alpha)):
        run_smooth.append(make_run_smooth(N_STEPS, alpha[a]))

    # ---- Nominal forward runs
    s11, isv = run_standard(params_qm)
    s11 = np.asarray(s11)
    isv = np.asarray(isv)
    s11_er = np.asarray(run_resolved(params_qm)[0])
    s11_gap_er = np.max(np.abs(s11_er - s11))
    s11_sm = np.zeros((len(alpha), N_STEPS))
    s11_gap_sm = np.zeros(len(alpha))
    for a in range(len(alpha)):
        s11_sm[a] = np.asarray(run_smooth[a](params_qm)[0])
        s11_gap_sm[a] = np.max(np.abs(s11_sm[a] - s11))

    # ---- FD of the standard update, every parameter at every h
    t_fd = time.perf_counter()
    sens_fd_full = []     # one (T, 11) array per h
    for a in range(len(h)):
        sens_fd_full.append(fd_curves(run_standard, params_qm, h[a]))
    print(f"FD done in {time.perf_counter() - t_fd:.1f} s")

    # The reference is the FD curve at H_REF
    sens_ref_full = sens_fd_full[i_ref]
    max_abs_ref = np.max(np.abs(sens_ref_full), axis=0)

    # Compare every FD curve with the reference
    sens_fd = np.zeros((len(h), len(param_names), len(saved_steps)))
    max_abs_fd = np.zeros((len(h), len(param_names)))
    max_rel_diff_fd = np.zeros((len(h), len(param_names)))
    frac_off_fd = np.zeros((len(h), len(param_names)))
    for a in range(len(h)):
        sens_fd[a] = sens_fd_full[a][saved_steps].T
        max_abs_fd[a], max_rel_diff_fd[a], frac_off_fd[a] = compare_to_reference(sens_fd_full[a], sens_ref_full)

    # ---- Black-box AD of the standard update
    t_ad = time.perf_counter()
    sens_bb_full = ad_curves(run_standard, params_qm)
    sens_bb = sens_bb_full[saved_steps].T
    max_abs_bb, max_rel_diff_bb, frac_off_bb = compare_to_reference(sens_bb_full, sens_ref_full)
    print(f"Black-box AD done in {time.perf_counter() - t_ad:.1f} s")

    # ---- Event-resolved AD
    t_ad = time.perf_counter()
    sens_er_full = ad_curves(run_resolved, params_qm)
    sens_er = sens_er_full[saved_steps].T
    max_abs_er, max_rel_diff_er, frac_off_er = compare_to_reference(sens_er_full, sens_ref_full)
    print(f"Event-resolved AD done in {time.perf_counter() - t_ad:.1f} s")

    # ---- Smoothing AD, one run per alpha
    t_ad = time.perf_counter()
    sens_sm = np.zeros((len(alpha), len(param_names), len(saved_steps)))
    max_abs_sm = np.zeros((len(alpha), len(param_names)))
    max_rel_diff_sm = np.zeros((len(alpha), len(param_names)))
    frac_off_sm = np.zeros((len(alpha), len(param_names)))
    for a in range(len(alpha)):
        sens_sm_full = ad_curves(run_smooth[a], params_qm)
        if not np.all(np.isfinite(sens_sm_full)):
            print(f"WARNING: Smoothing AD at alpha = {alpha[a]:.0e} has {np.sum(~np.isfinite(sens_sm_full))} "
                  f"non-finite entries")
        sens_sm[a] = sens_sm_full[saved_steps].T
        max_abs_sm[a], max_rel_diff_sm[a], frac_off_sm[a] = compare_to_reference(sens_sm_full, sens_ref_full)
    print(f"Smoothing AD done in {time.perf_counter() - t_ad:.1f} s")

    # ---- Save
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"four_methods_t{N_STEPS}.npz")
    np.savez(out_path,
             sens_fd=sens_fd, sens_bb=sens_bb, sens_sm=sens_sm, sens_er=sens_er,
             sens_ref=sens_ref_full[saved_steps].T,
             max_abs_fd=max_abs_fd, max_abs_bb=max_abs_bb, max_abs_sm=max_abs_sm, max_abs_er=max_abs_er,
             max_abs_ref=max_abs_ref,
             max_rel_diff_fd=max_rel_diff_fd, max_rel_diff_bb=max_rel_diff_bb, max_rel_diff_sm=max_rel_diff_sm,
             max_rel_diff_er=max_rel_diff_er,
             frac_off_fd=frac_off_fd, frac_off_bb=frac_off_bb, frac_off_sm=frac_off_sm, frac_off_er=frac_off_er,
             s11=s11[saved_steps], s11_sm=s11_sm[:, saved_steps], s11_er=s11_er[saved_steps],
             s11_gap_sm=s11_gap_sm, s11_gap_er=s11_gap_er,
             h=h, alpha=alpha, h_ref=H_REF, applied_strain=strain[saved_steps], theta=theta,
             param_names=np.array(param_names))
    print(f"Saved to {out_path}")

    # ---- Tables. Rows: FD at every h, Black-box AD, Smoothing at every alpha, Event-resolved
    row_labels = []
    for a in range(len(h)):
        label = f"FD h={h[a]:.0e}"
        if a == i_ref:
            label = label + " (ref)"
        row_labels.append(label)
    row_labels.append("Black-box AD")
    for a in range(len(alpha)):
        row_labels.append(f"Smoothing a={alpha[a]:.0e}")
    row_labels.append("Event-resolved")

    rows_max_abs = list(max_abs_fd) + [max_abs_bb] + list(max_abs_sm) + [max_abs_er]
    rows_max_rel_diff = list(max_rel_diff_fd) + [max_rel_diff_bb] + list(max_rel_diff_sm) + [max_rel_diff_er]
    rows_frac_off = list(frac_off_fd) + [frac_off_bb] + list(frac_off_sm) + [frac_off_er]

    print(f"{N_STEPS} load steps, strain increment {STRAIN_MAX / N_STEPS:.1e}. Reference: FD at h = {H_REF:.0e}.")
    print(f"Forward models: max over all steps of |s11 - s11 of the standard update| (max |s11| = "
          f"{np.max(np.abs(s11)):.2f} MPa)")
    print(f"{'Event-resolved':20s}{s11_gap_er:10.3e} MPa")
    for a in range(len(alpha)):
        print(f"{row_labels[len(h) + 1 + a]:20s}{s11_gap_sm[a]:10.3e} MPa")
    print_table(f"max over all {N_STEPS} steps of |p ds11/dp| (MPa)", row_labels, rows_max_abs, "10.4g")
    print_table(f"max over all {N_STEPS} steps of |method - reference| / max |reference|", row_labels,
                rows_max_rel_diff, "10.2e")
    print_table(f"fraction of the {N_STEPS} steps where |method - reference| > {OFF_TOL:.0%} of max |reference|",
                row_labels, rows_frac_off, "10.4f")

    # Yield and damage onsets of the nominal standard-update run, from every step
    onsets = dmg_onsets(100 * strain, isv)
    strain_saved = 100 * strain[saved_steps]
    step_text = f"{N_STEPS} load steps (strain increment {STRAIN_MAX / N_STEPS:.1e})"
    style_bb = {'color': COLOR_BB, 'linewidth': 1.5, 'linestyle': ':'}
    style_er = {'color': COLOR_ER, 'linewidth': 1.5, 'linestyle': '--'}

    # ---- Figure 1: the four methods
    curves = [
        (sens_fd[i_ref].T, f"FD, h = {H_REF:.0e}", {'color': COLOR_FD, 'linewidth': 3}),
        (sens_bb.T, "Black-box AD", {'color': COLOR_BB, 'linewidth': 1.5}),
        (sens_sm[i_plot].T, rf"Smoothing, $\alpha$ = {ALPHA_PLOT:.0e}", {'color': COLOR_SM, 'linewidth': 1.5}),
        (sens_er.T, "Event-resolved", style_er),
    ]
    save_path = os.path.join(OUT_DIR, f"four_methods_t{N_STEPS}.png")
    plot_grid_vs_strain(strain_saved, curves, PARAM_NAMES, save_path, onsets, ylabel=SENS_LABEL,
                        suptitle=f"Four sensitivity methods, {step_text}")
    print(f"Saved {save_path}")

    # ---- Figure 2: FD at every h, from the largest (dark purple) to the smallest (yellow).
    # The legend labels are short, since the legend has two columns
    shades = matplotlib.colormaps[CMAP_FD](np.linspace(0, 0.9, len(h)))
    curves = []
    for a in range(len(h)):
        curves.append((sens_fd[a].T, f"h = {h[a]:.0e}", {'color': shades[a], 'linewidth': 2}))
    curves.append((sens_bb.T, "Black-box AD", style_bb))
    curves.append((sens_er.T, "Event-resolved", style_er))
    save_path = os.path.join(OUT_DIR, f"fd_h_sweep_t{N_STEPS}.png")
    plot_grid_vs_strain(strain_saved, curves, PARAM_NAMES, save_path, onsets, ylabel=SENS_LABEL,
                        suptitle=f"FD of the standard update at every h, {step_text}")
    print(f"Saved {save_path}")

    # ---- Figure 3: Smoothing at every alpha, from the largest (dark) to the smallest (light)
    shades_alpha = matplotlib.colormaps['plasma'](np.linspace(0, 0.85, len(alpha)))
    curves = []
    for a in range(len(alpha)):
        curves.append((sens_sm[a].T, rf"$\alpha$ = {alpha[a]:.0e}", {'color': shades_alpha[a], 'linewidth': 2}))
    curves.append((sens_bb.T, "Black-box AD", style_bb))
    curves.append((sens_er.T, "Event-resolved", style_er))
    save_path = os.path.join(OUT_DIR, f"smoothing_alpha_sweep_t{N_STEPS}.png")
    plot_grid_vs_strain(strain_saved, curves, PARAM_NAMES, save_path, onsets, ylabel=SENS_LABEL,
                        suptitle=f"Smoothing AD at every alpha, {step_text}")
    print(f"Saved {save_path}")

    # ---- Figure 4: s11 of the three forward models, Smoothing in the colors of figure 3
    with matplotlib.rc_context({'font.size': 14}):
        fig = Figure(figsize=(9, 6))
        ax = fig.subplots()
        ax.plot(strain_saved, s11[saved_steps], color='black', linewidth=3, label="standard update")
        ax.plot(strain_saved, s11_er[saved_steps], color=COLOR_ER, linewidth=1.5, linestyle='--',
                label="event-resolved update")
        for a in range(len(alpha)):
            ax.plot(strain_saved, s11_sm[a, saved_steps], color=shades_alpha[a], linewidth=1.5,
                    label=rf"smoothed update, $\alpha$ = {alpha[a]:.0e}")
        ax.set_xlabel(r'$\epsilon_{11}$ (%)')
        ax.set_ylabel(r'$\sigma_{11}$ (MPa)')
        ax.set_title(f"Forward models, {step_text}", fontsize=12)
        ax.legend(fontsize=10)
        fig.tight_layout()
        save_path = os.path.join(OUT_DIR, f"s11_t{N_STEPS}.png")
        fig.savefig(save_path, bbox_inches='tight', dpi=DPI)
    print(f"Saved {save_path}")

    return


if __name__ == "__main__":
    t_start = time.perf_counter()
    test_four_methods()
    print("Time used:", time.perf_counter() - t_start)
