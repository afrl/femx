"""
Load-step convergence of the standard matrix update (the PIGFEM scheme) and the event-resolved one on the
1-fiber IGFEM RVE: strength (first peak, calculate_strength), toughness and the s11 curve for both, and the
Event-resolved sensitivities p * dJ/dp.

Reads the finished runs (those with a statistics.txt) at every N in LEVELS of
    standard:       tests/test_fea_solve_dmg.py with args['t_total'] = N        -> tests/output/CG/CG_t<N>_1fib
    event-resolved: python tests/test_IGFEM_strength_toughness_grad_resolve.py <N>  -> tests/output/strength_toughness_grad_resolve/t<N>_1fib
The standard-update test saves only VTKs, so its global s11 is rebuilt from them, area-weighted as in
calculate_global_stress (the VTK fields are float32, about 3e-7 MPa off).

Writes to studies/dt_convergence/output/:
    summary.md                       all tables
    objectives.png                   strength and toughness per N, gap between the models, successive changes
    convergence.png                  |J(N) - J(N/2)| against N for strength, toughness and the whole s11 curve
    grad_{strength|toughness}.png    resolved p * dJ/dp per N
    s11_curves.png                   s11 against the applied strain, whole curve and around the first peak and
                                     the load drop
    files/plain_s11_t<N>.npz         the rebuilt s11 curves of the standard update

Run from the repo root:
    python studies/dt_convergence/plot_dt_convergence.py
"""
import os
import textwrap
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pyvista as pv
import matplotlib
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

OUT_DIR = "studies/dt_convergence/output"
NUM_FIB = 1
STRAIN_MAX = 0.012
LEVELS = [500, 1000, 2000, 4000, 8000, 16000, 32000]
PARAM_NAMES = ['E', 'nu', 'P1', 'P2', 'mu_visc', 'eps_c', 'eps_t', 'sigmay_c', 'sigmay_t', 'H_ro', 'n_ro']
OBJECTIVES = ['strength', 'toughness']

# Colors of the two models, and of the number of load steps (light = few, dark = many)
MODEL_COLORS = {'plain': '#2a78d6', 'resolved': '#eb6834'}
MODEL_LABELS = {'plain': 'standard update (PIGFEM scheme)', 'resolved': 'event-resolved update'}
STEP_COLORS = {500: '#86b6ef', 2000: '#5598e7', 8000: '#2a78d6', 16000: '#1c5cab', 32000: '#104281'}
INK, INK_2, MUTED, GRID, AXIS, SURFACE = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7', '#fcfcfb'
DPI = 300


def plain_dir(n):
    return f"tests/output/CG/CG_t{n}_{NUM_FIB}fib"


def resolved_dir(n):
    return f"tests/output/strength_toughness_grad_resolve/t{n}_{NUM_FIB}fib"


def _area_weighted_s11(path, area):
    return np.sum(pv.read(path).cell_data['s11'] * area) / np.sum(area)


def plain_s11(n):
    """Global s11 after each of the n load steps of a plain run, rebuilt from its VTKs (cached)."""
    cache = os.path.join(OUT_DIR, "files", f"plain_s11_t{n}.npz")
    stats = os.path.join(plain_dir(n), "statistics.txt")
    if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(stats):
        return np.load(cache)['s11']
    vtk_dir = os.path.join(plain_dir(n), "vtks")
    first = pv.read(os.path.join(vtk_dir, "fea_solve_out_1.vtk"))
    area = first.compute_cell_sizes(length=False, volume=False).cell_data['Area']
    paths = [os.path.join(vtk_dir, f"fea_solve_out_{t}.vtk") for t in range(1, n + 1)]
    with ProcessPoolExecutor(max_workers=16) as pool:
        s11 = np.array(list(pool.map(partial(_area_weighted_s11, area=area), paths, chunksize=max(1, n // 64))))
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, s11=s11)
    return s11


def load_runs():
    """{model: {N: dict(s11, J, [sens])}} for every finished run."""
    from fe_jax.post_process import calculate_strength, calculate_toughness

    def objectives(s11):
        return np.array([float(calculate_strength(s11)), float(calculate_toughness(s11, STRAIN_MAX))])

    runs = {'plain': {}, 'resolved': {}}
    for n in LEVELS:
        if os.path.exists(os.path.join(plain_dir(n), "statistics.txt")):
            s11 = plain_s11(n)
            runs['plain'][n] = dict(s11=s11, J=objectives(s11))
        npz = os.path.join(resolved_dir(n), "files", f"grad_{NUM_FIB}fib_t{n}.npz")
        if os.path.exists(os.path.join(resolved_dir(n), "statistics.txt")) and os.path.exists(npz):
            d = np.load(npz)
            runs['resolved'][n] = dict(s11=d['s11'], J=objectives(d['s11']), sens=d['theta'] * d['grad'])
    return runs


def successive(levels, values):
    """|v(N) - v(N/2)| for each N whose N/2 is also present, and the observed order log2 of their ratios."""
    diff = {n: abs(values[n] - values[n // 2]) for n in levels if n // 2 in values}
    order = {n: np.log2(diff[n // 2] / diff[n]) for n in diff if n // 2 in diff and diff[n] > 0}
    return diff, order


def curve_change(runs_m):
    """max over the coarser run's strains of |s11_N - s11_{N/2}|."""
    out = {}
    for n in runs_m:
        if n // 2 in runs_m:
            out[n] = np.max(np.abs(runs_m[n]['s11'][1::2] - runs_m[n // 2]['s11']))
    return out


def fmt_order(order, n):
    return f"{order[n]:.2f}" if n in order else ""


def write_tables(runs):
    lines, tables = [], {}

    # Objectives of both models
    header = ["N"] + [f"{m} {o} (MPa)" for m in ('plain', 'resolved') for o in OBJECTIVES] \
        + [f"gap {o} (%)" for o in OBJECTIVES]
    rows = []
    for n in LEVELS:
        if n not in runs['plain'] and n not in runs['resolved']:
            continue
        row = [str(n)]
        for m in ('plain', 'resolved'):
            row += [f"{runs[m][n]['J'][o]:.6g}" if n in runs[m] else "" for o in range(2)]
        both = n in runs['plain'] and n in runs['resolved']
        row += [f"{100 * (runs['resolved'][n]['J'][o] / runs['plain'][n]['J'][o] - 1):+.3f}" if both else ""
                for o in range(2)]
        rows.append(row)
    tables['objectives'] = (header, rows, "Strength (first peak) and toughness; gap = resolved / plain - 1")

    # Successive changes and observed order, per model and quantity
    header = ["N"] + [f"{m} {q}" for m in ('plain', 'resolved') for q in ('|dS| (MPa)', 'order S', '|dG| (MPa)', 'order G',
                                                                         '|ds11|max (MPa)', 'order s11')]
    per_model = {}
    for m in ('plain', 'resolved'):
        cols = []
        for o in range(2):
            cols.append(successive(sorted(runs[m]), {n: runs[m][n]['J'][o] for n in runs[m]}))
        c = curve_change(runs[m])
        cols.append((c, {n: np.log2(c[n // 2] / c[n]) for n in c if n // 2 in c and c[n] > 0}))
        per_model[m] = cols
    rows = []
    for n in LEVELS[1:]:
        row = [str(n)]
        for m in ('plain', 'resolved'):
            for diff, order in per_model[m]:
                row += [f"{diff[n]:.3g}" if n in diff else "", fmt_order(order, n)]
        if any(row[1:]):
            rows.append(row)
    tables['changes'] = (header, rows, "Change from N/2 to N steps, and observed order log2(change(N/2) / change(N))")

    # First-order Richardson estimate of the converged values from the two finest runs
    rich = []
    for m in ('plain', 'resolved'):
        levels = sorted(runs[m])
        if len(levels) >= 2 and levels[-2] == levels[-1] // 2:
            n_f = levels[-1]
            lim = 2 * runs[m][n_f]['J'] - runs[m][n_f // 2]['J']
            rich.append([m, str(n_f)] + [f"{lim[o]:.6g}" for o in range(2)]
                        + [f"{100 * (runs[m][500]['J'][o] / lim[o] - 1):+.3f}" if 500 in runs[m] else "" for o in range(2)])
    tables['richardson'] = (["model", "finest N", "strength limit (MPa)", "toughness limit (MPa)",
                             "strength at 500 vs limit (%)", "toughness at 500 vs limit (%)"], rich,
                            "First-order Richardson estimate, 2 J(N) - J(N/2) at the finest N")

    # Resolved sensitivities per N
    levels = sorted(runs['resolved'])
    for o, objective in enumerate(OBJECTIVES):
        header = ["parameter"] + [str(n) for n in levels] + ["change at finest (%)", "order"]
        rows = []
        for k, name in enumerate(PARAM_NAMES):
            vals = {n: runs['resolved'][n]['sens'][o, k] for n in levels}
            diff, order = successive(levels, vals)
            n_f = levels[-1]
            change = f"{100 * diff[n_f] / abs(vals[n_f]):.2f}" if n_f in diff and vals[n_f] != 0 else ""
            rows.append([name] + [f"{vals[n]:.4g}" for n in levels] + [change, fmt_order(order, n_f)])
        tables[f'grad_{objective}'] = (header, rows, f"Resolved AD p * d{objective}/dp (MPa) per number of load steps N")

    for key, (header, rows, title) in tables.items():
        lines += [f"## {title}", "", "| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
        lines += ["| " + " | ".join(r) + " |" for r in rows] + [""]
    with open(os.path.join(OUT_DIR, "summary.md"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    return tables, per_model


def table_png(header, rows, title, save_path, first_col_width=1.0):
    widths = np.array([first_col_width] + [1.0] * (len(header) - 1))
    # Wrap the column labels to the column width; the header row grows with the number of label lines
    header = [textwrap.fill(h, 13) for h in header]
    header_rows = max(1.0, 0.6 * max(h.count('\n') + 1 for h in header))
    fig = Figure(figsize=(1.45 * widths.sum() + 0.4, 0.42 * (len(rows) + 1 + header_rows) + 0.4), facecolor=SURFACE)
    a = fig.subplots()
    a.axis('off')
    table = a.table(cellText=rows, colLabels=header, cellLoc='center', bbox=[0, 0, 1, 1],
                    colWidths=list(widths / widths.sum()))
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor(AXIS)
        cell.set_text_props(color=INK)
        cell.set_facecolor('#e6e6e6' if r == 0 else SURFACE)
        if r == 0:
            cell.set_height(cell.get_height() * header_rows)
    a.set_title(title, fontsize=13, color=INK)
    fig.savefig(save_path, bbox_inches='tight', dpi=DPI)
    print(f"Saved {save_path}")


def style(a):
    a.set_facecolor(SURFACE)
    a.grid(True, color=GRID, linewidth=0.6)
    a.set_axisbelow(True)
    for side in ('top', 'right'):
        a.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        a.spines[side].set_color(AXIS)
    a.tick_params(colors=INK_2, labelcolor=INK_2)


def plot_convergence(runs, per_model, save_path):
    titles = ['strength', 'toughness', r'whole s11 curve (max over strain)']
    with matplotlib.rc_context({'font.size': 13}):
        fig = Figure(figsize=(16, 5), facecolor=SURFACE)
        axes = fig.subplots(1, 3)
        for q, (a, title) in enumerate(zip(axes, titles)):
            style(a)
            for m in ('plain', 'resolved'):
                diff = per_model[m][q][0]
                ns = sorted(diff)
                if ns:
                    a.plot(ns, [diff[n] for n in ns], color=MODEL_COLORS[m], linewidth=1.5, marker='o', markersize=6,
                           label=MODEL_LABELS[m])
            all_n = sorted(set().union(*(per_model[m][q][0] for m in per_model)))
            if all_n:
                # First-order guide through the largest change at the coarsest N
                n0 = all_n[0]
                d0 = max(per_model[m][q][0].get(n0, 0) for m in per_model)
                a.plot(all_n, [d0 * n0 / n for n in all_n], color=MUTED, linewidth=1.2, linestyle='--', label='slope -1')
            a.set_xscale('log', base=2)
            a.set_yscale('log')
            a.set_xticks(all_n, [str(n) for n in all_n])
            a.set_xlabel('number of load steps N', color=INK)
            a.set_title(title, color=INK)
        axes[0].set_ylabel(r'$|J(N) - J(N/2)|$ (MPa)', color=INK)
        axes[-1].legend(frameon=False, loc='upper right', labelcolor=INK)
        fig.tight_layout()
        fig.savefig(save_path, bbox_inches='tight', dpi=DPI)
    print(f"Saved {save_path}")


def plot_curves(runs, save_path):
    finest = {m: max(runs[m]) for m in runs if runs[m]}
    # Zoom windows from the finest run of the plain model: around the first peak and the largest load drop
    ref = runs['plain'][finest['plain']] if 'plain' in finest else runs['resolved'][finest['resolved']]
    n_ref = len(ref['s11'])
    strain_ref = 100 * STRAIN_MAX * np.arange(1, n_ref + 1) / n_ref
    k_peak = int(np.argmin(np.abs(ref['s11'] - ref['J'][0])))
    k_drop = int(np.argmin(np.diff(ref['s11'])))
    windows = [(0, 100 * STRAIN_MAX), (strain_ref[k_peak] - 0.05, strain_ref[k_peak] + 0.05),
               (strain_ref[k_drop] - 0.04, strain_ref[k_drop] + 0.04)]
    col_titles = ['whole loading', 'around the first peak', 'around the load drop']
    with matplotlib.rc_context({'font.size': 13}):
        fig = Figure(figsize=(18, 10), facecolor=SURFACE)
        axes = fig.subplots(2, 3)
        for r, m in enumerate(('plain', 'resolved')):
            for c, (lo, hi) in enumerate(windows):
                a = axes[r, c]
                style(a)
                for n, color in STEP_COLORS.items():
                    if n not in runs[m]:
                        continue
                    s11 = runs[m][n]['s11']
                    strain = 100 * STRAIN_MAX * np.arange(1, len(s11) + 1) / len(s11)
                    sel = (strain >= lo) & (strain <= hi)
                    a.plot(strain[sel], s11[sel], color=color, linewidth=1.5)
                a.set_xlim(lo, hi)
                if c > 0:
                    # y range from the curves inside the window
                    vals = np.concatenate([runs[m][n]['s11'][(lambda s: (s >= lo) & (s <= hi))(
                        100 * STRAIN_MAX * np.arange(1, n + 1) / n)] for n in STEP_COLORS if n in runs[m]])
                    pad = 0.05 * (vals.max() - vals.min())
                    a.set_ylim(vals.min() - pad, vals.max() + pad)
                a.set_title(f"{MODEL_LABELS[m]}, {col_titles[c]}", color=INK)
                if c == 0:
                    a.set_ylabel(r'global $\sigma_{11}$ (MPa)', color=INK)
                if r == 1:
                    a.set_xlabel(r'applied $\epsilon_{11}$ (%)', color=INK)
        handles = [Line2D([], [], color=color, linewidth=1.5, label=f"N = {n}") for n, color in STEP_COLORS.items()
                   if any(n in runs[m] for m in runs)]
        fig.legend(handles=handles, loc='upper center', ncol=len(handles), frameon=False, labelcolor=INK,
                   bbox_to_anchor=(0.5, 1.02))
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(save_path, bbox_inches='tight', dpi=DPI)
    print(f"Saved {save_path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.perf_counter()
    runs = load_runs()
    print(f"plain runs {sorted(runs['plain'])}, resolved runs {sorted(runs['resolved'])} "
          f"({time.perf_counter() - t0:.0f} s to load)")
    tables, per_model = write_tables(runs)
    for key in tables:
        header, rows, title = tables[key]
        if rows:
            table_png(header, rows, title, os.path.join(OUT_DIR, f"{key}.png"),
                      first_col_width=1.2 if key.startswith('grad') else 1.0)
    plot_convergence(runs, per_model, os.path.join(OUT_DIR, "convergence.png"))
    plot_curves(runs, os.path.join(OUT_DIR, "s11_curves.png"))


if __name__ == "__main__":
    main()
