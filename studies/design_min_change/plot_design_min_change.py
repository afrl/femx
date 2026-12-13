"""
Figures for the target strength/toughness design (tests/test_design_min_change.py): Black-box AD vs
Event-resolved. Reads the runs from RUN_DIR and writes the figures to OUT_DIR.

plot_summary():
  (a) loss (objective()) at every gradient-descent iteration;
  (b) strength and toughness at every iteration, divided by their targets (1 = on target);
  (c) the relative parameter change r of each final design;
  (d) strength and toughness change vs nominal of each design at T_CHECK load steps (from the "check" runs).

plot_parameter_history():
  the value of every optimized parameter at every iteration, one subplot per parameter, with its bounds.

Set the settings below to match the runs, then run from the repo root:
    python studies/design_min_change/plot_design_min_change.py
"""
import os

import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- settings (same as in test_design_min_change.py)
RUN_NAME = "misfit30"   # label in the file names
T_TOTAL = 500           # load steps of the design runs
T_CHECK = 4000          # load steps of the "check" runs
MAX_CHANGE = 0.2        # bound on every relative change, |r_i| <= MAX_CHANGE
NU_MAX = 0.45           # upper bound on the matrix Poisson ratio nu_m

RUN_DIR = "tests/output/design_min_change"        # written by tests/test_design_min_change.py
OUT_DIR = "studies/design_min_change/output"
COLORS = {"plain": "#2a78d6", "resolved": "#eb6834"}
LABELS = {"plain": "Black-box AD", "resolved": "Event-resolved"}
MODEL_NAMES = {"plain": "standard update", "resolved": "event-resolved update"}   # forward models of the check runs
TEX = {"E_m": r"$E_m$", "nu_m": r"$\nu_m$", "sigmay_t": r"$\sigma_{y,t}$", "sigmay_c": r"$\sigma_{y,c}$",
       "eps_t": r"$\varepsilon_t$", "P1": r"$P_1$"}
UNITS = {"E_m": "MPa", "nu_m": "", "sigmay_t": "MPa", "sigmay_c": "MPa", "eps_t": "", "P1": ""}

# Font, and legends in a white box
STYLE = {
    "font.family": "sans-serif",
    "font.size": 13,
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "legend.frameon": True,
    "legend.framealpha": 1.0,
    "legend.facecolor": "white",
    "legend.edgecolor": "0.6",
}


def load_runs(run_name, t_total):
    """The saved Black-box AD and Event-resolved design runs."""
    runs = {}
    for m in ("plain", "resolved"):
        runs[m] = np.load(os.path.join(RUN_DIR, f"{m}_{run_name}_t{t_total}.npz"))
    return runs


def plot_summary(run_name, t_total, t_check):
    runs = load_runs(run_name, t_total)

    checks = {}
    for m in ("plain", "resolved"):
        path = os.path.join(RUN_DIR, f"check_{run_name}_t{t_total}_{m}{t_check}.npz")
        if os.path.exists(path):
            checks[m] = np.load(path)

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))

        # (a): loss over the optimization
        ax = axes[0, 0]
        for m, d in runs.items():
            iterations = np.arange(len(d["eval_loss"]))
            ax.semilogy(iterations, d["eval_loss"], "o-", color=COLORS[m], ms=4, lw=1.0,
                        label=f"{LABELS[m]} (learning rate {float(d['learning_rate']):g})")
        ax.set_xlabel("Gradient-descent iteration")
        ax.set_ylabel("Loss")
        ax.set_title("(a) Loss over the optimization", loc="left")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=11)

        # (b): strength and toughness relative to their targets
        ax = axes[0, 1]
        for m, d in runs.items():
            iterations = np.arange(len(d["eval_loss"]))
            strength_target, toughness_target = d["targets"]
            ax.plot(iterations, d["eval_strength"] / strength_target, "o-", color=COLORS[m], ms=4, lw=1.0,
                    label=f"{LABELS[m]}, strength")
            ax.plot(iterations, d["eval_toughness"] / toughness_target, "s--", color=COLORS[m], ms=4, lw=1.0,
                    mfc="white", label=f"{LABELS[m]}, toughness")
        ax.axhline(1.0, color="0.3", ls=":", lw=1.2)
        ax.set_xlabel("Gradient-descent iteration")
        ax.set_ylabel("Value / target (own model)")
        ax.set_title("(b) Strength and toughness over the optimization", loc="left")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=10)

        # (c): final designs
        ax = axes[1, 0]
        names = [str(s) for s in runs["resolved"]["names"]]
        x = np.arange(len(names))
        w = 0.38
        for j, (m, d) in enumerate(runs.items()):
            # the last iteration is the final design
            label = (f"{LABELS[m]}: |r| = {np.linalg.norm(d['r']):.3f}, loss = {d['eval_loss'][-1]:.1e}")
            ax.bar(x + (j - 0.5) * w, 100 * d["r"], w - 0.02, color=COLORS[m], label=label)
        ax.axhline(0, color="0.3", lw=0.8)
        ax.set_xticks(x, [TEX.get(s, s) for s in names])
        ax.set_ylabel("Relative change r (%)")
        ax.set_title("(c) Final designs", loc="left")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(loc="lower left", fontsize=10)

        # (d): designs at T_CHECK load steps, change vs the nominal parameters at T_CHECK steps
        ax = axes[1, 1]
        if checks:
            markers = {"resolved": "o", "plain": "s"}
            for check_model, c in checks.items():
                labels = [str(s) for s in c["labels"]]
                i_nominal = labels.index("nominal")
                for i, label in enumerate(labels):
                    if label == "nominal":
                        continue
                    m = label.split()[0]        # "plain design" -> "plain"
                    change = 100 * np.array([c["strength"][i] / c["strength"][i_nominal] - 1,
                                             c["toughness"][i] / c["toughness"][i_nominal] - 1])
                    offset = -0.08 if check_model == "resolved" else 0.08
                    side = -0.18 if m == "plain" else 0.18
                    ax.plot(np.array([0, 1]) + offset + side, change, markers[check_model], ms=9, ls="none",
                            color=COLORS[m], mfc=COLORS[m] if check_model == "resolved" else "white", mew=2,
                            label=f"{LABELS[m]} design, {MODEL_NAMES[check_model]} at {t_check} steps")
            ax.axhline(0.0, color="0.3", lw=0.8)
            ax.set_xticks([0, 1], ["Strength", "Toughness"])
            ax.set_xlim(-0.5, 1.5)
            ax.margins(y=0.25)
            ax.set_ylabel(f"Change vs nominal at {t_check} steps (%)")
            ax.legend(loc="lower right", fontsize=10)
            ax.grid(True, axis="y", alpha=0.3)
        else:
            ax.text(0.5, 0.5, "no fine-step check yet", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(f"(d) Designs at {t_check} load steps", loc="left")

        fig.tight_layout()
        path = os.path.join(OUT_DIR, f"design_min_change_{run_name}_t{t_total}.png")
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"Saved {path}")


def plot_parameter_history(run_name, t_total):
    """Value of every optimized parameter vs gradient-descent iteration, one subplot per parameter."""
    runs = load_runs(run_name, t_total)
    names = [str(s) for s in runs["resolved"]["names"]]
    theta_nominal = runs["resolved"]["theta_nom"]       # the same nominal values in both runs

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True)
        axes = axes.ravel()

        for k, name in enumerate(names):
            ax = axes[k]

            # Parameter value at every iteration: theta = theta_nominal * (1 + r)
            for m, d in runs.items():
                iterations = np.arange(len(d["eval_r"]))
                values = theta_nominal[k] * (1 + d["eval_r"][:, k])
                ax.plot(iterations, values, "o-", color=COLORS[m], ms=3, lw=1.2, label=LABELS[m])

            # Bounds: |r| <= MAX_CHANGE, and nu_m <= NU_MAX
            lower = theta_nominal[k] * (1 - MAX_CHANGE)
            upper = theta_nominal[k] * (1 + MAX_CHANGE)
            if name == "nu_m":
                upper = min(upper, NU_MAX)
            ax.axhline(lower, color="0.75", ls="--", lw=1.2, label="Bounds")
            ax.axhline(upper, color="0.75", ls="--", lw=1.2)

            if UNITS[name]:
                ax.set_ylabel(f"{TEX[name]} ({UNITS[name]})")
            else:
                ax.set_ylabel(TEX[name])
            ax.grid(True, alpha=0.3)

        for ax in axes[3:]:
            ax.set_xlabel("Gradient-descent iteration")

        # One legend for all subplots, above them
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        path = os.path.join(OUT_DIR, f"parameter_history_{run_name}_t{t_total}.png")
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"Saved {path}")


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    plot_summary(RUN_NAME, T_TOTAL, T_CHECK)
    plot_parameter_history(RUN_NAME, T_TOTAL)
