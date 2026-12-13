"""
Design of the matrix parameters for target strength and toughness.

Find matrix parameters theta that give the target strength and toughness, by minimizing the loss in
objective():

    loss = ((strength - STRENGTH_TARGET) / STRENGTH_TARGET)^2 + ((toughness - TOUGHNESS_TARGET) / TOUGHNESS_TARGET)^2

over the relative changes r of the parameters in PARAM_NAMES, theta_i = theta_nominal_i * (1 + r_i), with
-0.2 <= r_i <= 0.2 and nu_m <= 0.45. Strength is the first peak of the global s11 curve, toughness the area
under it.

design() runs gradient descent from the nominal parameters (r = 0), using the AD gradient of either the plain
or the event-resolving matrix model (1 fiber, T_TOTAL load steps). Starting from r = 0, gradient descent
tends toward the smallest change r that reaches the targets (exactly so for a linear model).

check() evaluates the loss, strength and toughness of the nominal parameters and of both final designs with
one model at a fine load stepping (T_CHECK steps), where the plain and resolved models agree.

Set MODE and the other settings below, then run from the repo root (pytest collects nothing from this file):
    python tests/test_design_min_change.py

Workflow: run MODE = "plain" and MODE = "resolved", then MODE = "check" with CHECK_MODEL = "resolved" and
with CHECK_MODEL = "plain". Results are saved in tests/output/design_min_change/ and plotted by
studies/design_min_change/plot_design_min_change.py.
"""
import os
import time

import numpy as np
import jax
import jax.numpy as jnp

from fe_jax.build_problem import build_problem
from fe_jax.post_process import calculate_strength, calculate_toughness

# ---------------------------------------------------------------- settings
MODE = "resolved"           # "plain"    : optimize with the plain model
                            # "resolved" : optimize with the event-resolving model
                            # "check"    : evaluate the saved plain and resolved designs at T_CHECK load steps
T_TOTAL = 500               # load steps of the design runs
N_ITER = 40                 # gradient-descent iterations
LEARNING_RATE = 0.2         # gradient-descent step size; above ~0.28 the plain run diverges near nominal
T_CHECK = 4000              # load steps used by "check"
CHECK_MODEL = "resolved"    # model used by "check": "plain" or "resolved"
RUN_NAME = "misfit30"       # label in the output file names; use a new one when you change objective()

# Targets: +30% of the resolved model's 500-step nominal (44.178 MPa, 0.31824 MPa). With only E_m, nu_m and P1
# (the parameters plain AD has nonzero gradients for) at their bounds, at most about +24% is reachable.
# The earlier run ("misfit") used +5%: 46.39 MPa and 0.3342 MPa.
STRENGTH_TARGET = 57.43     # MPa
TOUGHNESS_TARGET = 0.4137   # MPa

PARAM_NAMES = ["E_m", "nu_m", "sigmay_t", "sigmay_c", "eps_t", "P1"]    # parameters the design may change
MAX_CHANGE = 0.2            # bound on every relative change, |r_i| <= MAX_CHANGE
NU_MAX = 0.45               # upper bound on the matrix Poisson ratio nu_m
STRAIN_MAX = 0.012          # applied strain at the last load step
OUT_DIR = "tests/output/design_min_change"


def objective(s11):
    """
    The loss the optimizer minimizes: squared relative misfit of strength and toughness to their targets.
    s11 is the global s11 after every load step.
    """
    strength = calculate_strength(s11)                   # first peak of s11
    toughness = calculate_toughness(s11, STRAIN_MAX)     # area under the s11 vs applied strain curve

    strength_residual = (strength - STRENGTH_TARGET) / STRENGTH_TARGET
    toughness_residual = (toughness - TOUGHNESS_TARGET) / TOUGHNESS_TARGET
    return strength_residual ** 2 + toughness_residual ** 2


# ---------------------------------------------------------------- design
def design(model, t_total, n_iter, learning_rate, run_name):
    """Minimize objective() by gradient descent with the plain or resolved model ("plain" / "resolved")."""
    os.makedirs(OUT_DIR, exist_ok=True)
    forward, theta_nominal = build_problem(1, t_total, PARAM_NAMES, strain_max=STRAIN_MAX,
                                           resolved=(model == "resolved"))
    n = len(PARAM_NAMES)

    def loss_of_r(r):
        """objective() at theta = theta_nominal * (1 + r). Also returns s11, for printing and saving."""
        theta = theta_nominal * (1 + r)
        s11 = forward(theta)
        return objective(s11), s11

    # One forward solve and one adjoint solve give the loss and its gradient d(loss)/dr.
    # has_aux=True: loss_of_r returns (loss, s11), and only the loss is differentiated.
    loss_and_gradient = jax.jit(jax.value_and_grad(loss_of_r, has_aux=True))

    # Bounds on r: |r_i| <= MAX_CHANGE, and nu_m must stay below NU_MAX: nu_nominal * (1 + r) <= NU_MAX
    lower = np.full(n, -MAX_CHANGE)
    upper = np.full(n, MAX_CHANGE)
    k = PARAM_NAMES.index("nu_m")
    upper[k] = min(MAX_CHANGE, NU_MAX / float(theta_nominal[k]) - 1)

    history_r = []                  # r at every iteration
    history_loss = []
    history_gradient = []
    history_strength = []
    history_toughness = []
    t_start = time.perf_counter()

    def evaluate(r):
        """Loss and gradient at r. Also records and prints them."""
        (loss, s11), gradient = loss_and_gradient(jnp.asarray(r))
        loss = float(loss)
        gradient = np.asarray(gradient, dtype=np.float64)
        strength = float(calculate_strength(s11))
        toughness = float(calculate_toughness(s11, STRAIN_MAX))

        history_r.append(np.array(r))
        history_loss.append(loss)
        history_gradient.append(gradient)
        history_strength.append(strength)
        history_toughness.append(toughness)
        print(f"  iter {len(history_r) - 1:3d} | {time.perf_counter() - t_start:5.0f} s | loss = {loss:.3e} | "
              f"strength {strength:.4f}, toughness {toughness:.5f} | r = {np.round(r, 4)} | "
              f"d(loss)/dr = {np.array2string(gradient, precision=3)}")
        return loss, gradient

    # ------------------------------------------------------------ gradient descent
    print(f"[{model}] targets: strength {STRENGTH_TARGET} MPa, toughness {TOUGHNESS_TARGET} MPa | "
          f"learning rate {learning_rate}, {n_iter} iterations")
    r = np.zeros(n)
    for iteration in range(n_iter):
        loss, gradient = evaluate(r)
        r = r - learning_rate * gradient
        r = np.clip(r, lower, upper)        # keep r inside the bounds
    loss, _ = evaluate(r)                   # the final design

    # ------------------------------------------------------------ report and save
    print(f"[{model}] final: loss = {loss:.3e} | strength {history_strength[-1]:.4f} (target {STRENGTH_TARGET}), "
          f"toughness {history_toughness[-1]:.5f} (target {TOUGHNESS_TARGET})")
    print("  r = " + ", ".join(f"{name} {value:+.4f}" for name, value in zip(PARAM_NAMES, r)))

    out_path = os.path.join(OUT_DIR, f"{model}_{run_name}_t{t_total}.npz")
    np.savez(
        out_path,
        names=np.array(PARAM_NAMES),
        theta_nom=np.asarray(theta_nominal),
        targets=np.array([STRENGTH_TARGET, TOUGHNESS_TARGET]),
        learning_rate=learning_rate,
        r=r,                                        # final design
        eval_r=np.stack(history_r),                 # r at every iteration (the last one is the final design)
        eval_loss=np.array(history_loss),           # objective() at each of them
        eval_gradient=np.stack(history_gradient),   # d(loss)/dr at each of them
        eval_strength=np.array(history_strength),
        eval_toughness=np.array(history_toughness),
    )
    print(f"Saved {out_path}")


# ---------------------------------------------------------------- check
def check(check_model, t_check, t_total, run_name):
    """
    Loss, strength and toughness of the nominal parameters and of the plain and resolved designs (found with
    t_total load steps), all computed with check_model ("plain" or "resolved") at t_check load steps.
    """
    forward, theta_nominal = build_problem(1, t_check, PARAM_NAMES, strain_max=STRAIN_MAX,
                                           resolved=(check_model == "resolved"))

    # The parameter sets to evaluate: the nominal one and every saved design
    labels = ["nominal"]
    designs = [np.zeros(len(PARAM_NAMES))]
    for model in ("plain", "resolved"):
        path = os.path.join(OUT_DIR, f"{model}_{run_name}_t{t_total}.npz")
        if not os.path.exists(path):
            print(f"  missing {path}")
            continue
        labels.append(f"{model} design")
        designs.append(np.load(path)["r"])

    print(f"{check_model} model at {t_check} steps "
          f"(targets: strength {STRENGTH_TARGET} MPa, toughness {TOUGHNESS_TARGET} MPa)")
    losses, strengths, toughnesses = [], [], []
    for label, r in zip(labels, designs):
        s11 = forward(theta_nominal * (1 + r))
        loss = float(objective(s11))
        strength = float(calculate_strength(s11))
        toughness = float(calculate_toughness(s11, STRAIN_MAX))
        print(f"  {label:16s} | loss = {loss:.3e} | strength {strength:.4f}, toughness {toughness:.5f}")
        losses.append(loss)
        strengths.append(strength)
        toughnesses.append(toughness)

    out_path = os.path.join(OUT_DIR, f"check_{run_name}_t{t_total}_{check_model}{t_check}.npz")
    np.savez(out_path, names=np.array(PARAM_NAMES), labels=np.array(labels), r=np.stack(designs),
             loss=np.array(losses), strength=np.array(strengths), toughness=np.array(toughnesses),
             targets=np.array([STRENGTH_TARGET, TOUGHNESS_TARGET]))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    t0 = time.perf_counter()
    if MODE == "check":
        check(CHECK_MODEL, T_CHECK, T_TOTAL, RUN_NAME)
    else:
        design(MODE, T_TOTAL, N_ITER, LEARNING_RATE, RUN_NAME)
    print(f"Total time: {time.perf_counter() - t0:.0f} s")
