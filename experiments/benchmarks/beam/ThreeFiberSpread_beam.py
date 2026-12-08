import argparse
import csv
import statistics
import time

from fe_jax.helper import *
import jax
import matplotlib.pyplot as plt
import numpy as np
from copy import deepcopy

from experiments.common import (
    build_custom_hex,
    create_fiber_bundle,
    pin_fiber_ends,
    apply_integrated_line_load,
    create_bc_schedule,
)
# jax.config.update("jax_disable_jit", True)


def run_threeFiberTow(
    n_elements: list[int],
    X0: list[tuple],
    XN: list[tuple],
    NeumannForce,
    contact_params,
    filename_base = None,
    pre_strain: float | None = None,
    x_shift: np.ndarray | None = None,
    y_shift: np.ndarray | None = None,
    z_shift: np.ndarray | None = None,
    debug_info: DebugInfo | NullDebugInfo = NULL_DEBUG_INFO,
    linear_solve_type: LinearSolverType = LinearSolverType.SPSOLVE_PYPARDISO,
    damp_Newton_diag: float = 0.,
    solver_options: SolverOptions | None = None,
    strain_measure: StrainMeasure = StrainMeasure.GREEN_LAGRANGE,
):
    """ """
    fabric = create_fiber_bundle(
        n_elements=n_elements,
        X0=X0,
        XN=XN,
        x_shifts=x_shift,
        y_shifts=y_shift,
        z_shifts=z_shift,
    )
    base_bcs = pin_fiber_ends(fabric, components = (0,1,2,5))
    d = np.linalg.norm(fabric.points[None,:,:3]-fabric.points[:,None,:3],axis=-1)
    min_dist = d[d.nonzero()].min()
    if solver_options is None:
        solver_options=SolverOptions(
            linear_solve_type=linear_solve_type,
            nonlinear_max_iter=500,
            # nonlinear_absolute_tol = 1e-5,
            # nonlinear_relative_tol = 1e-5,
            linear_max_iter=200,
            max_linear_displacement=min(min_dist,fabric.diameters[0])/4,
            max_backtracks=12,
            line_search_fallback_alpha=0.25,
            damp_Newton_diag=damp_Newton_diag,
        )
    f_n = lambda z, nf: nf * (np.exp(-(4 * z) ** 2) - np.exp(-16)) / (1 - np.exp(-16))
    nf_fiber = 2

    def make_step_bcs(nf):
        return [
            *base_bcs,
            *apply_integrated_line_load(
                fabric=fabric,
                force_func=lambda z: -f_n(z, nf),
                fiber_ids=nf_fiber,
                component=1,
                axis_coord_index=2,
            ),
        ]

    neumann_steps = (
        NeumannForce
        if isinstance(NeumannForce, (list, tuple, np.ndarray))
        else [NeumannForce]
    )
    dyn_bcs, _ = create_bc_schedule(
        bc_builder_fn=make_step_bcs,
        parameter_steps=neumann_steps,
        stages=("LOAD",),
    )


    E = 1e9
    A = (fabric.diameters[0]/2)**2*np.pi
    print(f"EA/N = {E*A/np.asarray(NeumannForce)}")
    print(f"{min(min_dist/2,fabric.diameters[0]/2)}")
    u, _, _ = solve_fiber_mechanics_bvp(
        fabric=fabric,
        materials=[VTMSFiberMaterial(id=0, E=E, A=A)],
        boundary_conditions=dyn_bcs,
        solver_options=solver_options,
        contact_options=contact_params,
        plot_convergence=False,
        filename_base=filename_base,
        pseudotime_iters=len(dyn_bcs),
        pre_strain=pre_strain,
        debug_info=debug_info,
        blow_up_threshold=10,
        element_type="beam",
        strain_measure=strain_measure,
    )
    u = u.reshape((-1,6))

    D_D = np.linalg.norm(fabric.points[None,:,:]-fabric.points[:,None,:],axis=-1)
    min_d = D_D[D_D.nonzero()].min()
    jax.block_until_ready(u)
    if not isinstance(debug_info, NullDebugInfo):
        print('close debug HDF5 file')
        debug_info.file.close()
    return u,fabric,dyn_bcs

# u,f = run_threeFiberTow(
#     n_elements=[10, 10, 10],
#     X0=[[0, 0, -1], [0.1, 0, -1], [0.5 * 0.1, np.sqrt(3) / 2 * 0.1, -1]],
#     XN=[[0, 0, 1], [0.1, 0, 1], [0.5 * 0.1, np.sqrt(3) / 2 * 0.1, 1]],
#     contact_search_radius=0.25,
#     NeumannForce = 1E5
# )
args = {
    'n_elements':[40]*3,
    'X0':[[i[0],i[1],-1] for i in build_custom_hex([2,1],0.1)],
    'XN':[[i[0],i[1],1] for i in build_custom_hex([2,1],0.1)],
    # 'NeumannForce':[(i+1)*1e3 for i in range(10)],
    'NeumannForce':np.linspace(1e4,1e5,10),
    'filename_base': "beam/ThreeFiberSpread/Dec8/",
    'contact_params': ContactParams(
        self_adjacency_block       = 10000,
        contact_constitutive_model = elastic_contact_truss_piecewise_quadratic,
        D_stiffness_to_E_ratio     = 1.,
        M_to_D_ratio               = 1.05,
        C_to_D_ratio               = 1.0,
        M_stiffness_to_E_ratio     = 0.0005,
        contact_search_alpha       = 1.4,
        # contact_backend = ContactBackend.NEWTON_WARP,
        # contact_backend = ContactBackend.JAX_HASH,
        contact_backend = ContactBackend.AUTO,
        # contact_backend = ContactBackend.SCIPY_KDTREE,
        # rigid_contact_max = 500,
    ),
}

CONTACT_MODEL_SCENARIOS = {
    "exponential": elastic_contact_truss_exponential,
    "tanh": elastic_contact_truss_tanh,
    "piecewise_linear": elastic_contact_truss_piecewise_linear,
    "piecewise_quadratic": elastic_contact_truss_piecewise_quadratic,
    "constant": elastic_contact_truss_constant,
}

SOLVER_SCENARIOS = {
    "pardiso_no_damp": {
        "linear_solve_type": LinearSolverType.SPSOLVE_PYPARDISO,
        "damp_Newton_diag": 0.,
    },
    "pardiso_damp_1": {
        "linear_solve_type": LinearSolverType.SPSOLVE_PYPARDISO,
        "damp_Newton_diag": 1.,
    },
    "bicgstab": {
        "linear_solve_type": LinearSolverType.BICGSTAB_JAX_SCIPY,
        "damp_Newton_diag": 0.,
    },
}

BENCHMARK_DEBUG_FLAGS = [
    (DebugOutputQuantities.NODE_SOLUTION, DebugOutputStage.NONLINEAR_SOLVE),
    (DebugOutputQuantities.NODE_RESIDUAL, DebugOutputStage.NONLINEAR_SOLVE),
]

BENCHMARK_RESULT_FIELDS = [
    "backend",
    "devices",
    "contact_model",
    "solver",
    "linear_solve_type",
    "damp_Newton_diag",
    "status",
    "cold_runtime_s",
    "cold_final_max_deflection",
    "hot_warmup_runtime_s",
    "hot_mean_runtime_s",
    "hot_min_runtime_s",
    "hot_max_runtime_s",
    "hot_std_runtime_s",
    "hot_runs",
    "hot_times_s",
    "hot_final_max_deflection",
    "cold_filename_base",
    "cold_debug_filename",
    "error",
]


def _contact_params_for_model(contact_model):
    contact_params = deepcopy(args["contact_params"])
    contact_params.contact_constitutive_model = contact_model
    return contact_params


def _scenario_kwargs(
    contact_name: str,
    solver_name: str,
    filename_base: str | None,
    debug_info: DebugInfo | NullDebugInfo = NULL_DEBUG_INFO,
):
    solver_spec = SOLVER_SCENARIOS[solver_name]
    run_args = args.copy()
    run_args["contact_params"] = _contact_params_for_model(
        CONTACT_MODEL_SCENARIOS[contact_name]
    )
    run_args["filename_base"] = filename_base
    run_args["debug_info"] = debug_info
    run_args["linear_solve_type"] = solver_spec["linear_solve_type"]
    run_args["damp_Newton_diag"] = solver_spec["damp_Newton_diag"]
    return run_args


def _final_max_deflection(u):
    return float(np.linalg.norm(np.asarray(u)[:,:3], axis=1).max())


def _timed_run(run_kwargs):
    start = time.perf_counter()
    u, _, _ = run_threeFiberTow(**run_kwargs)
    jax.block_until_ready(u)
    elapsed = time.perf_counter() - start
    return elapsed, _final_max_deflection(u)


def _close_debug_info(debug_info):
    if isinstance(debug_info, NullDebugInfo):
        return
    if debug_info.file.id.valid:
        debug_info.file.close()


def _run_benchmark_scenario(
    contact_name: str,
    solver_name: str,
    backend: str,
    devices: str,
    output_prefix: str,
    hot_runs: int,
    write_hot_output: bool,
):
    solver_spec = SOLVER_SCENARIOS[solver_name]
    scenario_base = f"{output_prefix}/{backend}/{contact_name}/{solver_name}"
    cold_filename_base = f"{scenario_base}/cold"
    cold_debug_filename = f"{scenario_base}/cold_debug.h5"
    row = {
        "backend": backend,
        "devices": devices,
        "contact_model": contact_name,
        "solver": solver_name,
        "linear_solve_type": solver_spec["linear_solve_type"].name,
        "damp_Newton_diag": solver_spec["damp_Newton_diag"],
        "status": "ok",
        "cold_runtime_s": "",
        "cold_final_max_deflection": "",
        "hot_warmup_runtime_s": "",
        "hot_mean_runtime_s": "",
        "hot_min_runtime_s": "",
        "hot_max_runtime_s": "",
        "hot_std_runtime_s": "",
        "hot_runs": hot_runs,
        "hot_times_s": "",
        "hot_final_max_deflection": "",
        "cold_filename_base": cold_filename_base,
        "cold_debug_filename": cold_debug_filename,
        "error": "",
    }

    try:
        debug_info = make_debug_info(
            flags=BENCHMARK_DEBUG_FLAGS,
            filename=cold_debug_filename,
        )
        try:
            cold_time, cold_deflection = _timed_run(
                _scenario_kwargs(
                    contact_name=contact_name,
                    solver_name=solver_name,
                    filename_base=cold_filename_base,
                    debug_info=debug_info,
                )
            )
        finally:
            _close_debug_info(debug_info)

        row["cold_runtime_s"] = cold_time
        row["cold_final_max_deflection"] = cold_deflection

        warmup_filename_base = (
            f"{scenario_base}/hot_warmup" if write_hot_output else None
        )
        hot_warmup_time, hot_final_deflection = _timed_run(
            _scenario_kwargs(
                contact_name=contact_name,
                solver_name=solver_name,
                filename_base=warmup_filename_base,
            )
        )
        row["hot_warmup_runtime_s"] = hot_warmup_time

        hot_times = []
        for hot_i in range(hot_runs):
            hot_filename_base = (
                f"{scenario_base}/hot_{hot_i}" if write_hot_output else None
            )
            hot_time, hot_final_deflection = _timed_run(
                _scenario_kwargs(
                    contact_name=contact_name,
                    solver_name=solver_name,
                    filename_base=hot_filename_base,
                )
            )
            hot_times.append(hot_time)

        row["hot_mean_runtime_s"] = statistics.fmean(hot_times)
        row["hot_min_runtime_s"] = min(hot_times)
        row["hot_max_runtime_s"] = max(hot_times)
        row["hot_std_runtime_s"] = statistics.stdev(hot_times) if len(hot_times) > 1 else 0.
        row["hot_times_s"] = ";".join(str(t) for t in hot_times)
        row["hot_final_max_deflection"] = hot_final_deflection
    except Exception as exc:
        row["status"] = "failed"
        row["error"] = repr(exc)
        print(f"FAILED {contact_name} / {solver_name}: {exc!r}")

    return row


def run_benchmarks(
    contact_models: list[str] | None = None,
    solvers: list[str] | None = None,
    hot_runs: int = 7,
    output_prefix: str = "beam/ThreeFiberSpread/benchmarks",
    write_hot_output: bool = False,
):
    if hot_runs < 1:
        raise ValueError("hot_runs must be at least 1.")
    contact_models = list(CONTACT_MODEL_SCENARIOS) if contact_models is None else contact_models
    solvers = list(SOLVER_SCENARIOS) if solvers is None else solvers
    backend = jax.default_backend()
    devices = ",".join(str(device) for device in jax.devices())
    results_filename = f"{output_prefix}/{backend}/results.csv"
    results_path = get_output(results_filename)

    with open(results_path, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=BENCHMARK_RESULT_FIELDS)
        writer.writeheader()
        for contact_name in contact_models:
            for solver_name in solvers:
                print(f"\n=== Benchmark: {contact_name} / {solver_name} on {backend} ===")
                row = _run_benchmark_scenario(
                    contact_name=contact_name,
                    solver_name=solver_name,
                    backend=backend,
                    devices=devices,
                    output_prefix=output_prefix,
                    hot_runs=hot_runs,
                    write_hot_output=write_hot_output,
                )
                writer.writerow(row)
                csv_file.flush()

    print(f"\nBenchmark results written to {results_path}")
    return results_path


def _parse_cli_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--hot-runs", type=int, default=7)
    parser.add_argument(
        "--contact-models",
        nargs="+",
        choices=tuple(CONTACT_MODEL_SCENARIOS),
        default=list(CONTACT_MODEL_SCENARIOS),
    )
    parser.add_argument(
        "--solvers",
        nargs="+",
        choices=tuple(SOLVER_SCENARIOS),
        default=list(SOLVER_SCENARIOS),
    )
    parser.add_argument(
        "--output-prefix",
        default="beam/ThreeFiberSpread/benchmarks",
    )
    parser.add_argument(
        "--write-hot-output",
        action="store_true",
        help="Also write VTK/log outputs for hot runs. This adds file I/O to the timed path.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = _parse_cli_args()
    if cli_args.benchmark:
        run_benchmarks(
            contact_models=cli_args.contact_models,
            solvers=cli_args.solvers,
            hot_runs=cli_args.hot_runs,
            output_prefix=cli_args.output_prefix,
            write_hot_output=cli_args.write_hot_output,
        )
# debug_info=make_debug_info(
#     flags = [
#         (DebugOutputQuantities.NODE_SOLUTION,DebugOutputStage.NONLINEAR_SOLVE),
#         (DebugOutputQuantities.NODE_RESIDUAL,DebugOutputStage.NONLINEAR_SOLVE),
#     ],
#     filename = 'contact/twoD_triangle.h5'
# )
def get_min(fabric,i,j):
    fi = fabric.get_fiber_points(0,i)
    fj = fabric.get_fiber_points(0,j)
    D = np.linalg.norm(fi[None,:,:] - fj[:,None,:],axis=-1)
    return D[D.nonzero()].min()

def get_mins(fabric):
    n = fe.get_n_fibers_in_bundle(0)
    M = []
    for i in range(n):
        for j in range(i+1,n):
            print(f"({i},{j}) - {get_min(fabric,i,j)}")
            M.append(get_min(fabric,i,j))
    return np.array(M).min()

# get_mins(fl)
# get_mins(fp)
# get_mins(fe)

def plot_horizontal_displacement(filename,max_range,min_range=0):
    D = []
    plt.figure(figsize=[12,8])
    plt.subplot(121)
    for i in range(0,max_range):
        mesh = meshio.read(f"output/beam/ThreeFiberSpread/{filename}_wireframe_{i}.vtk")
        center_index = np.abs(mesh.points[:,2])<0.01
        P = mesh.points[center_index]
        D.append(P)
        p = P[:,[0,1]]
        # p[:,1] -= P[2,1]
        if i>=min_range: plt.scatter(*(p).T,label = f"t_i = {i}")
    plt.grid()
    plt.legend(loc = 'center left',bbox_to_anchor=(1.02,0.5))
    plt.xlabel('x')
    plt.ylabel('y')
    plt.gca().set_aspect('equal')

    plt.subplot(122)
    H_tic = np.array(D)
    plt.plot(range(H_tic.shape[0]),H_tic[:,0,0]-H_tic[0,0,0],color='blue', label = 'node 0', marker = 'x')
    plt.plot(range(H_tic.shape[0]),H_tic[:,1,0]-H_tic[0,1,0],color='gray', label = 'node 1', marker = 'x')
    plt.plot(range(H_tic.shape[0]),H_tic[:,2,0]-H_tic[0,2,0],color='red',label = 'node 2', marker = 'x')
    plt.xlabel('pseudo-time index')
    plt.ylabel('displacement in the x direciton')
    plt.legend()
    plt.tight_layout()
    plt.savefig(get_output(f"beam/{filename}_horizontal_displacement.pdf"))
    plt.close()
