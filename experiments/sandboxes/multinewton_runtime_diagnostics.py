"""Opt-in forward-run profiling for the JAX multiNewton experiment.

Host callback wall times include Python/CuPy and any existing synchronization.
Progress reports synchronize small diagnostic operands and perturb timings;
these runs diagnose behavior rather than provide publication benchmarks.
"""
import json
from time import perf_counter

import fe_jax.sparse_linear_solve as linear


def install_runtime_diagnostics():
    state = {}

    def emit(kind, **values):
        print(kind, json.dumps(values, allow_nan=True), flush=True)

    def reset(temperature, options):
        state.clear()
        state.update(stage=temperature, stage_start=perf_counter(), solve=-1,
                     pc_calls=0, pc_wall=0., pc_max=0., factors=0,
                     restart=options.gmres_restart,
                     initial_registry=len(linear._OBJECT_STORE))
        emit("MULTINEWTON_CONFIG", temperature=temperature,
             nonlinear_max_updates=options.nonlinear_max_iter,
             linear_inner_budget=options.linear_max_iter,
             restart=options.gmres_restart,
             max_restart_cycles=(options.linear_max_iter + options.gmres_restart - 1)
                                // options.gmres_restart,
             linear_rtol=options.linear_relative_tol, linear_atol=options.linear_absolute_tol,
             nonlinear_rtol=options.nonlinear_relative_tol,
             nonlinear_atol=options.nonlinear_absolute_tol,
             gmres_method=options.gmres_solve_method,
             stopping=options.gmres_stopping_test,
             ilu_synchronize=options.ilu_synchronize,
             initial_registry=state["initial_registry"],
             note="step means Newton update; cycles mean GMRES restarts, not inner iterations")

    original_setup = linear.__cupy_spilu_init_impl
    original_apply = linear.__cupy_solve_impl
    original_gmres = linear.gmres_true_residual

    def setup(*args, **kwargs):
        # Setup is reached before the GMRES start report for this Newton step.
        emit("MULTINEWTON_ILU_SETUP_START", temperature=state["stage"],
             newton_step=state["solve"] + 1,
             live_factors=len(linear._OBJECT_STORE))
        start = perf_counter()
        handle = original_setup(*args, **kwargs)
        state["factors"] += 1
        emit("MULTINEWTON_ILU_SETUP_END", callback_wall_s=perf_counter() - start,
             live_factors=len(linear._OBJECT_STORE),
             new_factors_this_stage=state["factors"],
             note="callback wall time; asynchronous setup work may complete later")
        return handle

    def apply(*args, **kwargs):
        start = perf_counter()
        result = original_apply(*args, **kwargs)
        elapsed = perf_counter() - start
        state["pc_calls"] += 1
        state["pc_wall"] += elapsed
        state["pc_max"] = max(state["pc_max"], elapsed)
        if state["pc_calls"] == 1 or state["pc_calls"] % 1000 == 0:
            emit("MULTINEWTON_ILU_APPLICATIONS", calls=state["pc_calls"],
                 callback_wall_total_s=state["pc_wall"],
                 callback_wall_mean_s=state["pc_wall"] / state["pc_calls"],
                 callback_wall_max_s=state["pc_max"],
                 stage_elapsed_s=perf_counter() - state["stage_start"])
        return result

    def progress(event, cycles, true_norm, pc_norm, bound, ptol):
        event, cycles = int(event), int(cycles)
        now = perf_counter()
        if event == 0:
            state["solve"] += 1
            state["solve_start"] = now
            state["initial_norm"] = float(true_norm)
            state["last_time"], state["last_cycle"] = now, 0
            state["solve_pc_start"] = state["pc_calls"]
            state["solve_pc_wall_start"] = state["pc_wall"]
        elapsed = now - state["solve_start"]
        interval_cycles = cycles - state["last_cycle"]
        emit("MULTINEWTON_GMRES", event=("start", "progress", "finish")[event],
             temperature=state["stage"], newton_step=state["solve"],
             completed_restart_cycles=cycles,
             inner_iterations_upper_bound=cycles * state["restart"],
             gmres_wall_s=elapsed,
             interval_s_per_cycle=((now - state["last_time"]) / interval_cycles
                                   if interval_cycles else None),
             true_residual=float(true_norm), true_bound=float(bound),
             residual_ratio=(float(true_norm) / state["initial_norm"]
                             if state["initial_norm"] else None),
             pc_residual=float(pc_norm), inner_pc_bound=float(ptol),
             true_accepted=bool(float(true_norm) <= float(bound)),
             pc_threshold_met=bool(float(pc_norm) <= float(ptol)),
             pc_calls_since_start=state["pc_calls"] - state["solve_pc_start"],
             pc_callback_wall_since_start_s=state["pc_wall"] - state["solve_pc_wall_start"],
             live_factors=len(linear._OBJECT_STORE),
             stage_elapsed_s=now - state["stage_start"])
        state["last_time"], state["last_cycle"] = now, cycles

    def gmres(*args, **kwargs):
        return original_gmres(*args, **kwargs,
                              progress_callback=progress, progress_every=25)

    # Install before tracing the nonlinear solver. No global library defaults,
    # solver tolerances, failure policy or factor lifetime are changed.
    linear.__cupy_spilu_init_impl = setup
    linear.__cupy_solve_impl = apply
    linear.gmres_true_residual = gmres
    return reset
