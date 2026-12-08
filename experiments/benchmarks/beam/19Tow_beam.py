import argparse
from datetime import datetime
import os
from typing import Sequence

os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.10"

import matplotlib.pyplot as plt
import numpy as np
import scipy as sp

from fe_jax.helper import *
from fe_jax.profiling import SegmentProfiler

from experiments.common import (
    pin_fiber_ends,
    create_bc_schedule,
    resolve_contact_model,
    resolve_strain_measure,
    resolve_solver,
    CONTACT_MODELS,
    SOLVERS,
)
# DEFAULT_CYLINDER_POINTS = np.array([
#     [5.000000000, 0.860000000,  2.000000000],
#     [5.000000000, 0.860000000,  1.00000000],
#     [5.000000000, 0.860000000,  .00000000],
#     [5.000000000, 0.860000000,  1.200000006],
#     [5.000000000, 0.860000000,  0.400000003],
#     [5.000000000, 0.860000000, -0.400000003],
#     [5.000000000, 0.860000000, -1.200000006],
#     [5.000000000, 0.860000000, -2.000000000],
# ])
DEFAULT_CYLINDER_POINTS = np.array([[5,0.86,i] for i in np.linspace(-2,2,21)])


def make_boundary_conditions(
    fabric,
    old_fibers_n: int,
    old_points_n: int,
    fabric_n: int,
    pin_y: float,
):
    # Fix both ends of original bundle fibers.
    bcs = pin_fiber_ends(fabric, fiber_ids=list(range(old_fibers_n)))

    # Prescribe pin/cylinder nodes.
    for i in range(old_points_n, fabric_n):
        bcs.append(DirichletBC(index=i, component=0, value=0.0, bc_type=BCType.NODE))
        bcs.append(DirichletBC(index=i, component=1, value=pin_y, bc_type=BCType.NODE))
        bcs.append(DirichletBC(index=i, component=2, value=0.0, bc_type=BCType.NODE))
        bcs.append(DirichletBC(index=i, component=3, value=0.0, bc_type=BCType.NODE))
        bcs.append(DirichletBC(index=i, component=4, value=0.0, bc_type=BCType.NODE))
        bcs.append(DirichletBC(index=i, component=5, value=0.0, bc_type=BCType.NODE))

    return bcs


def make_bc_schedule(
    fabric,
    old_fibers_n: int,
    old_points_n: int,
    fabric_n: int,
    n_load_steps: int,
    dir_step: float,
    schedule: list[str] | tuple[str, ...] = ("LOAD",),
):
    return create_bc_schedule(
        bc_builder_fn=lambda _: make_boundary_conditions(
            fabric=fabric,
            old_fibers_n=old_fibers_n,
            old_points_n=old_points_n,
            fabric_n=fabric_n,
            pin_y=dir_step,
        ),
        parameter_steps=list(range(1, n_load_steps + 1)),
        stages=schedule,
    )


def run_mold(
    fabric: VTMSBundle | VTMSFabric | None = None,
    fabric_path: str = "experiments/benchmarks/rigidmold/pin_and_bundle.bdb",
    contact_model: jax.tree_util.Partial | str = elastic_contact_truss_piecewise_quadratic,
    contact_params: ContactParams | None = None,
    strain_measure: StrainMeasure | str = StrainMeasure.GREEN_LAGRANGE,
    nonlinear_max_iter: int = 75,
    linear_max_iter: int = 300,
    linear_solve_type: str = "cg_no_damp",
    damp_Newton_diag: float = 1.0,
    pseudoT: int = 30,
    dir_step: float = -0.02,
    pre_strain: float | list[float] | None = 0.141373887,
    cylinder_points: np.ndarray | None = None,
    cylinder_diameter: float = 1.0,
    date_str: str | None = None,
    filename_base: str | None = None,
    # debug_info: DebugInfo | NullDebugInfo = NULL_DEBUG_INFO,
    debug_flags: list | None = None,
    use_profiler: bool = True,
    prof_file: str | None = None,
    schedule: Sequence[str] | tuple[str, ...] = ("LOAD", "RELAX"),
):
    """
    Executes the 19Tow rigid pin mold simulation.
    """
    if fabric is None:
        fabric = read_fib(fabric_path)

    contact_fn, contact_name = resolve_contact_model(contact_model)
    strain_enum, strain_name = resolve_strain_measure(strain_measure)

    if cylinder_points is None:
        cylinder_points = DEFAULT_CYLINDER_POINTS

    cylinder_points = np.asarray(cylinder_points, dtype=np.float64)
    if cylinder_points.ndim != 2 or cylinder_points.shape[1] != fabric.points.shape[1]:
        raise ValueError("cylinder_points must have shape (N, D), matching fabric.points")

    old_points_n = fabric.points.shape[0]
    old_fibers_n = fabric.fiber_offsets.shape[0] - 1
    old_bundles_n = fabric.get_n_bundles()
    cylinder_material_id = old_bundles_n

    if isinstance(fabric, VTMSBundle):
        fabric = VTMSFabric(
            name=fabric.name,
            material_ids=np.array([fabric.material_id, cylinder_material_id]),
            diameters=np.array([fabric.diameter, cylinder_diameter]),
            points=np.vstack([fabric.points, cylinder_points]),
            fiber_offsets=np.concatenate([
                fabric.fiber_offsets,
                [old_points_n + cylinder_points.shape[0]],
            ]),
            bundle_offsets=np.array([0, old_fibers_n, old_fibers_n + 1]),
        )
    else:
        fabric = VTMSFabric(
            name=fabric.name,
            material_ids=np.concatenate([fabric.material_ids, [cylinder_material_id]]),
            diameters=np.concatenate([fabric.diameters, [cylinder_diameter]]),
            points=np.vstack([fabric.points, cylinder_points]),
            fiber_offsets=np.concatenate([
                fabric.fiber_offsets,
                [old_points_n + cylinder_points.shape[0]],
            ]),
            bundle_offsets=np.concatenate([fabric.bundle_offsets, [old_fibers_n + 1]]),
        )

    fabric_n = fabric.points.shape[0]
    rigid_mold = None

    if contact_params is None:
        contact_params = ContactParams(
            self_adjacency_block=30000,
            contact_constitutive_model=contact_fn,
            D_stiffness_to_E_ratio=6.0,
            M_stiffness_to_E_ratio=0.001 if contact_name == "tanh" else 0.0,
            M_to_D_ratio=1.00,
            C_to_D_ratio=0.745,
            contact_search_alpha=2.0,
            contact_backend=ContactBackend.AUTO,
        )

    dyn_bcs, stage_labels = make_bc_schedule(
        fabric=fabric,
        old_fibers_n=old_fibers_n,
        old_points_n=old_points_n,
        fabric_n=fabric_n,
        n_load_steps=pseudoT,
        dir_step=dir_step,
        schedule=schedule,
    )
    schedule_str = "_".join(str(s).upper() for s in schedule)

    d = np.linalg.norm(fabric.points[None, :, :] - fabric.points[:, None, :], axis=-1)
    min_dist = d[d.nonzero()].min()
    print('dynamic boundary conditions generated!')

    E = 0.5
    tow_A = (fabric.get_diameter(0) / 2) ** 2 * np.pi
    cylinder_A = (cylinder_diameter / 2) ** 2 * np.pi
    max_disp = min(min_dist, fabric.diameters[0]) / 2
    print(f"Max linear displacement limit: {max_disp}")

    # solver_short = linear_solve_type.name.split("_")[0]
    if date_str is None:
        date_str = f"{datetime.now():%b}{datetime.now().day}"

    filepath = f"beam/19Tow/{date_str}/{linear_solve_type}/{strain_name}/{contact_name}/{schedule_str}/NL{nonlinear_max_iter:03d}/{pseudoT:02d}steps"
    if filename_base is None:
        filename_base = f"{filepath}"

    debug_path = f"debug/{filepath}_debug.h5" if debug_flags is not None else None

    if prof_file is None:
        prof_file = f"prof/{filepath}.json"

    profiler_name = f"19Tow - beam({linear_solve_type}, {contact_name}, {strain_name}, {schedule_str}, NL={nonlinear_max_iter}, steps={pseudoT})"

    linear_solve_type, damp_Newton_diag = resolve_solver(linear_solve_type)[0]
    def _execute():
        with create_debug_info(debug_path,debug_flags) as deb:
            res = solve_fiber_mechanics_bvp(
                fabric=fabric,
                rigid_mold=rigid_mold,
                materials=[
                    VTMSFiberMaterial(id=0, E=E, A=tow_A),
                    VTMSFiberMaterial(id=1, E=E, A=cylinder_A),
                ],
                boundary_conditions=dyn_bcs,
                contact_options=contact_params,
                solver_options=SolverOptions(
                    linear_solve_type=linear_solve_type,
                    nonlinear_max_iter=nonlinear_max_iter,
                    linear_max_iter=linear_max_iter,
                    damp_Newton_diag=damp_Newton_diag,
                    max_backtracks=8,
                    max_linear_displacement=max_disp,
                    nonlinear_absolute_tol=1e-5,
                    nonlinear_relative_tol=1e-3,
                    line_search_fallback_alpha=0.1,
                ),
                plot_convergence=False,
                filename_base=filename_base,
                pseudotime_iters=len(dyn_bcs),
                blow_up_threshold=10,
                pre_strain=pre_strain,
                debug_info=deb,
                strain_measure=strain_enum,
                element_type="beam",
            )
            jax.block_until_ready(res[0])
            return res

    if use_profiler:
        print(f"Running 19Tow with SegmentProfiler ('{profiler_name}')...")
        with SegmentProfiler(name=profiler_name, sync_jax=True) as prof:
            u, _, _ = _execute()
        print("\n")
        prof.print_summary()
        os.makedirs(os.path.dirname(prof_file), exist_ok=True)
        prof.to_json(prof_file)
        print(f"\nSaved profile JSON to {prof_file}")
    else:
        u, _, _ = _execute()

    u = u.reshape((-1, 6))

    return u, fabric, dyn_bcs


def _parse_cli_args():
    parser = argparse.ArgumentParser(description="Run 19Tow rigid mold simulation.")
    parser.add_argument(
        "--strain-measure",
        type=str,
        default="green_lagrange",
        choices=["green_lagrange", "linear", "engineering", "logarithmic"],
        help="Strain measure formulation (default: green_lagrange)",
    )
    parser.add_argument(
        "--contact-model",
        type=str,
        default="piecewise_quadratic",
        choices=list(CONTACT_MODELS.keys()),
        help="Contact constitutive model (default: piecewise_quadratic)",
    )
    parser.add_argument(
        "--linear-solver",
        type=str,
        default="cg_no_damp",
        choices=list(SOLVERS.keys()),
        help="Linear solver (default: cg_no_damp)",
    )
    parser.add_argument(
        "--nonlinear-max-iter",
        type=int,
        default=75,
        help="Maximum nonlinear iterations per load step (default: 75)",
    )
    parser.add_argument(
        "--pseudoT",
        type=int,
        default=30,
        help="Number of pseudotime load steps (default: 30)",
    )
    parser.add_argument(
        "--dir-step",
        type=float,
        default=-0.02,
        help="Displacement increment per step for mold pin (default: -0.02)",
    )
    # parser.add_argument(
    #     "--damp-Newton-diag",
    #     type=float,
    #     default=1.0,
    #     help="Newton diagonal damping coefficient (default: 1.0)",
    # )
    parser.add_argument(
        "--date-str",
        type=str,
        default=None,
        help="Date string folder name under beam/ (default: current DayMonth e.g. Nov3)",
    )
    parser.add_argument(
        "--filename-base",
        type=str,
        default=None,
        help="Base path/name for output files (auto-generated if not specified)",
    )
    parser.add_argument(
        "--no-profile",
        action="store_true",
        help="Disable SegmentProfiler timing breakdown",
    )
    parser.add_argument(
        "--schedule",
        nargs="+",
        default=["LOAD", "RELAX"],
        help="Stage schedule stages per parameter step, e.g. --schedule LOAD RELAX (default: ['LOAD', 'RELAX'])",
    )
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = _parse_cli_args()
    flags = [
        (DebugOutputQuantities.NODE_SOLUTION, DebugOutputStage.NONLINEAR_SOLVE),
        (DebugOutputQuantities.NODE_RESIDUAL, DebugOutputStage.NONLINEAR_SOLVE),
        (DebugOutputQuantities.LINE_SEARCH_ALPHA, DebugOutputStage.NONLINEAR_SOLVE),
        # (DebugOutputQuantities.ELEMENT_RESIDUAL,  DebugOutputStage.NONLINEAR_SOLVE),
    ]
    # flags = None
    # with cregate_debu
    run_mold(
        strain_measure=cli_args.strain_measure,
        contact_model=cli_args.contact_model,
        linear_solve_type=cli_args.linear_solver,
        nonlinear_max_iter=cli_args.nonlinear_max_iter,
        pseudoT=cli_args.pseudoT,
        dir_step=cli_args.dir_step,
        # damp_Newton_diag=cli_args.damp_Newton_diag,
        date_str=cli_args.date_str,
        filename_base=cli_args.filename_base,
        use_profiler=not cli_args.no_profile,
        schedule=cli_args.schedule,
        debug_flags=flags,
    )

