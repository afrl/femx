"""
FD: central finite-difference sensitivities of the homogenized s11 curve of the IGFEM RVE to the 11
matrix (epoxy) parameters, for several relative step sizes h.

The forward model is the one in test_fea_solve_dmg.py: uniaxial strain to 1.2 % in t_total load
steps, dx and dy locked on the left and right edges, solve_bvp with Jacobi-CG at every step. Each
forward run records the area-averaged damaged s11 at every step. The sensitivity is reported
scaled, as the change in s11 per 100 % change in the parameter p (MPa):
    p * ds11/dp ~ (s11(p (1 + h)) - s11(p (1 - h))) / (2 h)

No function is named test_*, so pytest collects nothing from this file. Set MODE at the top, then run
from the repo root:
    CUDA_VISIBLE_DEVICES=0 python tests/test_sensitivity_RVE_fd.py
MODE = "run" does the 22 forward runs of every h in H_RUN (and the nominal run if RUN_NOMINAL). Each run
is saved to tests/output/fd_sensitivity_RVE/data/runs/ and skipped if it already exists, so several
processes (one per GPU, each started with its own H_RUN) can split the h values. MODE = "plot" collects
the runs into
tests/output/fd_sensitivity_RVE/data/fd_sensitivity_t{t_total}.npz and writes the figures to
tests/output/fd_sensitivity_RVE/figures/.
"""
import os
import time
from collections import namedtuple

import numpy as np
import pyvista as pv

import jax
import jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from fe_jax import *
from fe_jax.igfem_mesh import sort_cells_by_material, igfem_element_type

# ---------------------------------------------------------------- settings
# "run": forward runs for every h in H_RUN.  "plot": collect the saved runs and write the figures
MODE = "plot"
# Relative FD step sizes to run when MODE = "run"
H_RUN = [1e-2, 1e-3]
# Also do the nominal run when MODE = "run" (skipped if it is already saved); "plot" needs it
RUN_NOMINAL = True
# -------------------------------------------------------------------------

OUT_DIR = "tests/output/fd_sensitivity_RVE"
DATA_DIR = os.path.join(OUT_DIR, "data")
RUN_DIR = os.path.join(DATA_DIR, "runs")
FIG_DIR = os.path.join(OUT_DIR, "figures")

NUM_FIB = 1
T_TOTAL = 500
STRAIN_MAX = 0.012

PARAM_NAMES = ['E', 'nu', 'P1', 'P2', 'mu_visc', 'eps_c', 'eps_t',
               'sigmay_c', 'sigmay_t', 'H_ro', 'n_ro']

# Neat 5220 Epoxy (Sepasdar & Shakiba, Compos Struct 281 (2022) 114986, Table 1)
MATRIX_PARAMS = np.array([
    3900,   # E         MPa
    0.39,   # nu
    0.95,   # P1, A
    2.0,    # P2, B     MPa^-1/2
    10.0,   # mu_visc   1/s
    0.35,   # eps_c
    0.04,   # eps_t
    79,     # sigmay_c  MPa
    62,     # sigmay_t  MPa
    2e4,    # H_ro, a   MPa
    12,     # n_ro, b
], dtype=np.float64)

# IM7 Fiber
FIBER_PARAMS = np.array([
    233e3,  # E_xx  MPa
    23.1e3, # E_yy  MPa
    0.2,    # nu_xy
    8.96e3, # G_xy  MPa
    8.27e3, # G_yz  MPa
], dtype=np.float64)

SOLVER_OPTIONS = SolverOptions(
    linear_precond_type=PreconditionerType.JACOBI,
    linear_solve_type=LinearSolverType.CG_JAX_SCIPY_W_INFO,
    linear_max_iter=10000,
)

# One element group per (material, cell shape) in the mesh
Group = namedtuple("Group", "material fe_type cells_en Q area_e")


def build_setup(num_fib=NUM_FIB, t_total=T_TOTAL, strain_max=STRAIN_MAX):
    """Read the mesh and set up everything that does not depend on the material parameters."""
    mesh = pv.read(f'tests/meshes/IGFEM_{num_fib}fib.vtk')
    points = np.array(mesh.points, dtype=np.float64)[:, 0:2]
    length = np.max(points[:, 0]) - np.min(points[:, 0])

    groups = []
    for name, shapes in sort_cells_by_material(mesh).items():
        for shape, (cells_en, cell_ids) in shapes.items():
            fe_type = igfem_element_type(shape)
            Q = get_quadrature(fe_type=fe_type)[0].shape[0]
            area_e = np.asarray(get_element_areas(cells_en, points, fe_type))
            groups.append(Group(name, fe_type, cells_en, Q, area_e))

    LHS = np.where(points[:, 0] == np.min(points[:, 0]))[0]
    RHS = np.where(points[:, 0] == np.max(points[:, 0]))[0]
    print(f"# DoFs = {2 * points.shape[0]}, t_total = {t_total}")
    return dict(points=points, LHS=LHS, RHS=RHS, groups=groups, t_total=t_total,
                dx=strain_max * length / t_total,
                applied_strain=strain_max * np.arange(1, t_total + 1) / t_total)


def make_step_outputs(groups):
    """
    Jitted per-step outputs from the internal state of every batch: the area-averaged damaged s11
    (as in calculate_global_stress), and the area fractions of the matrix that have yielded
    (vM0 > 0) and passed the damage criterion (tau0 > 0).
    """
    areas = [jnp.asarray(g.area_e) for g in groups]
    total_area = sum(float(a.sum()) for a in areas)
    matrix = [k for k, g in enumerate(groups) if g.material == "matrix"]
    matrix_area = sum(float(areas[k].sum()) for k in matrix)

    @jax.jit
    def step_outputs(internal_states, residual):
        ISV_be = calculate_element_averaged_state(internal_states)
        s11 = sum(jnp.sum(isv[:, 3] * a) for isv, a in zip(ISV_be, areas)) / total_area
        frac = lambda i: sum(jnp.sum(jnp.mean(internal_states[k][..., i] > 0, axis=1) * areas[k])
                             for k in matrix) / matrix_area
        return jnp.stack([s11, frac(9), frac(8), jnp.linalg.norm(residual)])

    return step_outputs


def forward(setup, matrix_params, step_outputs):
    """
    One full loading history with the given 11 matrix parameters.
    Returns (t_total, 4): s11, yielded and damaged matrix area fractions, residual norm.
    """
    t_total = setup['t_total']
    dt = 10 / t_total

    element_batches = []
    for g in setup['groups']:
        E = g.cells_en.shape[0]
        if g.material == "matrix":
            model, params = damage_elastic_isotropic_vmap, matrix_params
            # e11, e22, e12, s11, s22, s12, D, Y, tau0, vM0, dt
            isv = jnp.zeros((E, g.Q, 11)).at[..., 10].set(dt)
        else:
            model, params = elastic_orthotropic, FIBER_PARAMS
            # e11, e22, e12, s11, s22, s12, D (-0.2 marks fibers in the VTKs)
            isv = jnp.zeros((E, g.Q, 7)).at[..., 6].set(-0.2)
        element_batches.append(ElementBatch(
            fe_type=g.fe_type,
            connectivity_en=g.cells_en,
            constitutive_model=model,
            material_params=jnp.broadcast_to(jnp.asarray(params), (E, g.Q, params.shape[0])),
            internal_state=isv,
            n_dofs_per_basis=2,
        ))

    # dx and dy locked on LHS and RHS; RHS dx follows the applied strain
    dirichlet_bcs = [DirichletBC(index=i, component=j, value=0.0)
                     for j in range(2) for i in np.concatenate((setup['LHS'], setup['RHS']))]
    rhs = set(setup['RHS'].tolist())
    loaded_bcs = [bc for bc in dirichlet_bcs if bc.component == 0 and bc.index in rhs]

    u_prev = jnp.zeros(2 * setup['points'].shape[0])
    out = np.empty((t_total, 4))
    for i in range(1, t_total + 1):
        for bc in loaded_bcs:
            bc.value = setup['dx'] * i
        u, residual, element_batches = solve_bvp(
            element_residual_func=linear_elasticity_residual,
            vertices_vd=setup['points'],
            element_batches=element_batches,
            u_0_g=u_prev,
            boundary_conditions=dirichlet_bcs,
            solver_options=SOLVER_OPTIONS,
        )
        u_prev = u
        out[i - 1] = np.asarray(step_outputs([b.internal_state for b in element_batches], residual))
    return out


def run_path(name):
    return os.path.join(RUN_DIR, f"{name}.npz")


def perturbed_name(k, h, sign):
    return f"{PARAM_NAMES[k]}_h{h:.0e}_{'p' if sign > 0 else 'm'}"


def run(hs, nominal=False):
    os.makedirs(RUN_DIR, exist_ok=True)
    setup = build_setup()
    step_outputs = make_step_outputs(setup['groups'])

    jobs = [("nominal", MATRIX_PARAMS, dict())] if nominal else []
    for h in hs:
        for k in range(len(PARAM_NAMES)):
            for sign in (1, -1):
                theta = MATRIX_PARAMS.copy()
                theta[k] *= 1 + sign * h
                jobs.append((perturbed_name(k, h, sign), theta, dict(h=h, k=k, sign=sign)))

    for n, (name, theta, meta) in enumerate(jobs):
        if os.path.exists(run_path(name)):
            continue
        t0 = time.perf_counter()
        out = forward(setup, theta, step_outputs)
        np.savez(run_path(name), s11=out[:, 0], yielded=out[:, 1], damaged=out[:, 2], res_norm=out[:, 3],
                 theta=theta, applied_strain=setup['applied_strain'], **meta)
        print(f"[{n + 1}/{len(jobs)}] {name}: {time.perf_counter() - t0:.1f} s, "
              f"max residual {out[:, 3].max():.2e}, final s11 {out[-1, 0]:.6f}", flush=True)


def collect():
    """Gather every completed run into one npz; returns its contents."""
    nominal = np.load(run_path("nominal"))
    hs = sorted({float(np.load(os.path.join(RUN_DIR, f))['h'])
                 for f in os.listdir(RUN_DIR) if f != "nominal.npz"}, reverse=True)
    T = nominal['s11'].shape[0]
    sens = np.full((len(hs), len(PARAM_NAMES), T), np.nan)
    max_res = np.zeros((len(hs), len(PARAM_NAMES)))
    for a, h in enumerate(hs):
        for k in range(len(PARAM_NAMES)):
            paths = [run_path(perturbed_name(k, h, s)) for s in (1, -1)]
            if all(os.path.exists(p) for p in paths):
                p, m = (np.load(path) for path in paths)
                sens[a, k] = (p['s11'] - m['s11']) / (2 * h)
                max_res[a, k] = max(p['res_norm'].max(), m['res_norm'].max())
    data = dict(h=np.array(hs), sens=sens, max_res=max_res, param_names=np.array(PARAM_NAMES),
                theta=MATRIX_PARAMS, applied_strain=nominal['applied_strain'], s11=nominal['s11'],
                yielded=nominal['yielded'], damaged=nominal['damaged'])
    np.savez(os.path.join(DATA_DIR, f"fd_sensitivity_t{T}.npz"), **data)
    return data


# ---------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------
PARAM_LABELS = [r'$E$', r'$\nu$', r'$A$ (P1)', r'$B$ (P2)', r'$\mu$', r'$\varepsilon_c$', r'$\varepsilon_t$',
                r'$\sigma_{y,c}$', r'$\sigma_{y,t}$', r'$a$ (H_ro)', r'$b$ (n_ro)']
SENS_LABEL = r'$p\,\partial \bar\sigma_{11}/\partial p$ (MPa)'
STRAIN_LABEL = 'applied strain (%)'

# Figure colours
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE_RAMP = ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95",
             "#104281", "#0d366b"]
ORANGE = "#eb6834"
ORANGE_RAMP = ["#a8431b", "#eb6834", "#f3a17f"]


def _setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "text.color": INK, "axes.labelcolor": INK2, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.labelsize": 10, "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 9,
        "ytick.labelsize": 9, "legend.fontsize": 9, "legend.frameon": False, "lines.linewidth": 1.6,
    })
    return plt


def _style(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
        ax.spines[side].set_linewidth(0.8)


def _save(plt, fig, fig_dir, name):
    os.makedirs(fig_dir, exist_ok=True)
    fig.savefig(os.path.join(fig_dir, name), dpi=200, bbox_inches="tight")
    plt.close(fig)


def _onsets(data):
    """Applied strain (%) at which the first matrix point yields and passes the damage criterion."""
    strain = 100 * data['applied_strain']
    return [strain[np.argmax(data[f] > 0)] if np.any(data[f] > 0) else None for f in ("yielded", "damaged")]


def _mark_onsets(ax, onsets):
    for x, ls in zip(onsets, ("--", ":")):
        if x is not None:
            ax.axvline(x, color=MUTED, linestyle=ls, linewidth=1.0, zorder=1)


def _h_label(h):
    m, e = f"{h:.0e}".split("e")
    return rf"$h = {m}\times10^{{{int(e)}}}$" if m != "1" else rf"$h = 10^{{{int(e)}}}$"


def _param_grid(plt, n_extra=0):
    fig, axes = plt.subplots(3, 4, figsize=(15, 9.5), sharex=True)
    for k, ax in enumerate(axes.flat):
        _style(ax)
        if k < len(PARAM_NAMES):
            ax.set_title(PARAM_LABELS[k])
        if k % 4 == 0:
            ax.set_ylabel(SENS_LABEL)
        if k >= 8:
            ax.set_xlabel(STRAIN_LABEL)
    return fig, axes


def plot_curves(plt, data, fig_dir, h_ref):
    """The 11 sensitivity curves at one h, with the nominal s11 curve in the last panel."""
    a = int(np.argmin(np.abs(data['h'] - h_ref)))
    strain = 100 * data['applied_strain']
    onsets = _onsets(data)
    fig, axes = _param_grid(plt)
    for k in range(len(PARAM_NAMES)):
        ax = axes.flat[k]
        _mark_onsets(ax, onsets)
        ax.axhline(0, color=MUTED, linewidth=0.8, zorder=1)
        ax.plot(strain, data['sens'][a, k], color=BLUE_RAMP[4], zorder=3)
    ax = axes.flat[-1]
    ax.plot(strain, data['s11'], color=INK, zorder=3)
    for x, ls, lab in zip(onsets, ("--", ":"), ("first yield", "first damage")):
        if x is not None:
            ax.axvline(x, color=MUTED, linestyle=ls, linewidth=1.0, zorder=1, label=lab)
    ax.set_title(r'nominal $\bar\sigma_{11}$')
    ax.set_ylabel(r'$\bar\sigma_{11}$ (MPa)')
    ax.legend(loc="lower right")
    fig.tight_layout()
    _save(plt, fig, fig_dir, f"sensitivity_curves_h{data['h'][a]:.0e}.png")


def plot_h_families(plt, data, fig_dir, large, small):
    """The 11 curves for the largest h (blue) and the smallest h (orange); darker = larger h."""
    strain = 100 * data['applied_strain']
    onsets = _onsets(data)
    series = [(h, c) for h, c in zip(large, BLUE_RAMP[::-1][1::3])] + \
             [(h, c) for h, c in zip(small, ORANGE_RAMP)]
    fig, axes = _param_grid(plt)
    for k in range(len(PARAM_NAMES)):
        ax = axes.flat[k]
        _mark_onsets(ax, onsets)
        ax.axhline(0, color=MUTED, linewidth=0.8, zorder=1)
        for h, c in series:
            a = int(np.argmin(np.abs(data['h'] - h)))
            ax.plot(strain, data['sens'][a, k], color=c, zorder=3, label=_h_label(data['h'][a]))
    handles, labels = axes.flat[0].get_legend_handles_labels()
    _onset_handles(axes.flat[-1], handles, labels)
    fig.tight_layout()
    _save(plt, fig, fig_dir, "h_effect_large_vs_small.png")


def _onset_legend_entries():
    from matplotlib.lines import Line2D
    return ([Line2D([], [], color=MUTED, linestyle=ls, linewidth=1.0) for ls in ("--", ":")],
            ["first yield", "first damage"])


def _onset_handles(ax, handles, labels):
    """Use ax as a legend panel, adding the onset markers to the given entries."""
    onset_handles, onset_labels = _onset_legend_entries()
    ax.axis("off")
    ax.legend(handles + onset_handles, labels + onset_labels, loc="center")


def plot_h_convergence(plt, data, fig_dir):
    """Scalar sensitivities against h: of the mean of s11 over the loading and of s11 at the end."""
    mean_sens = np.trapezoid(data['sens'], data['applied_strain'], axis=-1) / (
        data['applied_strain'][-1] - data['applied_strain'][0])
    end_sens = data['sens'][..., -1]
    fig, axes = plt.subplots(3, 4, figsize=(15, 9.5), sharex=True)
    for k, ax in enumerate(axes.flat):
        if k == len(PARAM_NAMES):
            break
        _style(ax)
        ax.set_xscale("log")
        ax.axhline(0, color=MUTED, linewidth=0.8, zorder=1)
        ax.plot(data['h'], mean_sens[:, k], color=BLUE_RAMP[4], marker="o", markersize=5, zorder=3,
                label=r'mean of $\bar\sigma_{11}$ over the loading')
        ax.plot(data['h'], end_sens[:, k], color=ORANGE, marker="s", markersize=5, zorder=3,
                label=r'$\bar\sigma_{11}$ at the end of loading')
        ax.set_title(PARAM_LABELS[k])
        if k % 4 == 0:
            ax.set_ylabel(SENS_LABEL)
        if k >= 7:
            ax.set_xlabel(r'relative step $h$')
            ax.xaxis.set_tick_params(labelbottom=True)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(handles, labels, loc="center")
    fig.tight_layout()
    _save(plt, fig, fig_dir, "h_convergence.png")


def plot_h_rows(plt, data, fig_dir, k, hs):
    """One parameter, one row per h, each row on its own y-scale."""
    strain = 100 * data['applied_strain']
    onsets = _onsets(data)
    fig, axes = plt.subplots(len(hs), 1, figsize=(7, 1.6 * len(hs)), sharex=True)
    for ax, h in zip(axes, hs):
        a = int(np.argmin(np.abs(data['h'] - h)))
        _style(ax)
        _mark_onsets(ax, onsets)
        ax.axhline(0, color=MUTED, linewidth=0.8, zorder=1)
        ax.plot(strain, data['sens'][a, k], color=BLUE_RAMP[4], zorder=3)
        ax.set_ylabel(_h_label(data['h'][a]), rotation=0, ha="right", va="center")
    axes[0].set_title(PARAM_LABELS[k] + r':  $p\,\partial \bar\sigma_{11}/\partial p$ (MPa)')
    axes[-1].set_xlabel(STRAIN_LABEL)
    axes[0].legend(*_onset_legend_entries(), loc="upper right", ncol=2)
    fig.tight_layout()
    _save(plt, fig, fig_dir, f"h_rows_{PARAM_NAMES[k]}.png")


def plot_all(data, fig_dir, h_ref=1e-2):
    plt = _setup_matplotlib()
    hs = data['h']
    plot_curves(plt, data, fig_dir, h_ref)
    plot_h_families(plt, data, fig_dir, large=hs[:3], small=hs[-3:])
    plot_h_convergence(plt, data, fig_dir)
    for k in range(len(PARAM_NAMES)):
        plot_h_rows(plt, data, fig_dir, k, list(hs))


if __name__ == "__main__":
    t_start = time.perf_counter()
    if MODE == "run":
        run(H_RUN, nominal=RUN_NOMINAL)
    elif MODE == "plot":
        plot_all(collect(), FIG_DIR)
    else:
        raise ValueError(f"MODE must be 'run' or 'plot', not {MODE!r}")
    print("Total time:", time.perf_counter() - t_start)
