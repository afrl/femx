import argparse
from datetime import datetime
import os
import matplotlib.pyplot as plt
import numpy as np
import scipy as sp
from typing import Sequence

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

os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.95"
def make_pre_strain_schedule(
    load_steps: Sequence[float],
    schedule: Sequence[str] = ("LOAD", "RELAX", "RELAX"),
) -> list[float]:
    """Constructs a multi-stage pre-strain schedule across parameter steps.
    
    - 'LOAD': advances pre-strain to the target level of the parameter step.
    - 'RELAX' / 'HOLD': maintains the current pre-strain level for equilibrium.                    
    """                                                                                            
    strains = []                                                                                   
    current_strain = 0.0
    for target in load_steps:
        for stage in schedule:
            stage_upper = stage.upper()                                                            
            if stage_upper == "LOAD":                                                              
                current_strain = float(target)
            elif stage_upper in ("RELAX", "HOLD"):                                                 
                pass  # maintain existing strain level
            else:
                raise ValueError(f"Unknown schedule stage: '{stage}'")                             
            strains.append(current_strain)
    return strains

def make_angle_interlock_bcs(fabric): 
    bcs = [] 
    # Material 1: Angled binder fibers (X-Y plane) -> pin translation + torsion, leave in-plane bending (theta_z) free 
    bcs.extend(pin_fiber_ends(fabric, material_ids=1, components=(0, 1, 2, 3, 4))) 

    # Material 2: X-aligned fibers -> pin translation + theta_x (torsion) 
    bcs.extend(pin_fiber_ends(fabric, material_ids=2, components=(0, 1, 2, 3))) 

    # Material 3: Z-aligned fibers -> pin translation + theta_z (torsion) 
    bcs.extend(pin_fiber_ends(fabric, material_ids=3, components=(0, 1, 2, 5))) 

    return bcs

def make_bc_schedule(
    fabric,
    n_load_steps: int,
    schedule: Sequence[str] = ("LOAD", "RELAX", "RELAX"),
):
    return create_bc_schedule(
        bc_builder_fn=lambda _: make_angle_interlock_bcs(fabric),
        parameter_steps=list(range(1, n_load_steps + 1)),
        stages=schedule,
    )


def run_tension(
    fabric: VTMSBundle | VTMSFabric | None = None,
    fabric_path: str = "experiments/benchmarks/data/angle_interlock/initial_single_fiber.fab",
    contact_model: jax.tree_util.Partial | str = elastic_contact_truss_tanh,
    contact_params: ContactParams | None = None,
    strain_measure: StrainMeasure | str = StrainMeasure.GREEN_LAGRANGE,
    nonlinear_max_iter: int = 25,
    linear_max_iter: int = 200,
    linear_solve_type: str = "cg_no_damp",
    pseudoT: int = 60,
    max_pre_strain: float = 5.0,
    pre_strain: float | list[float] | np.ndarray | None = None,
    date_str: str | None = None,
    filename_base: str | None = None,
    debug_flags: list | None = None,
    rigid_mold=None,
    use_profiler: bool = True,
    prof_file: str | None = None,
    schedule: Sequence[str] | tuple[str, ...] = ("LOAD", "RELAX", "RELAX"),
):
    """
    Executes the AngleInterlock tension simulation.
    """
    schedule_str = "_".join(str(s).upper() for s in schedule)
    if fabric is None:
        fabric = read_fabric(fabric_path)

    contact_fn, contact_name = resolve_contact_model(contact_model)
    strain_enum, strain_name = resolve_strain_measure(strain_measure)

    fabric = refine_fabric(fabric, dX=0.25)
    fabric = refine_tow(fabric, [2, 3, 2])
    dx = fabric.diameters.min() / 1.5
    fabric = refine_fabric(fabric, dX=dx)
    print(f"num points: {len(fabric.points)}")

    if contact_params is None:
        contact_params = ContactParams(
            self_adjacency_block=10000,
            contact_constitutive_model=contact_fn,
            D_stiffness_to_E_ratio=8.0,
            M_stiffness_to_E_ratio=0.001 if contact_name == "tanh" else 0.0,
            M_to_D_ratio=1.0,
            C_to_D_ratio=0.9,
            contact_search_alpha=2.0,
        )

    if pre_strain is None:
       load_steps = np.linspace(0, max_pre_strain, pseudoT + 1)[1:]
       pre_strain = make_pre_strain_schedule(load_steps, schedule=schedule)   # pseudoT*=len(schedule)

    dyn_bcs, stage_labels = make_bc_schedule(                                                          
        fabric=fabric,
        n_load_steps=pseudoT,
        schedule=schedule,
    )

    # dyn_bcs = [pin_fiber_ends(fabric)] * pseudoT
    print('dynamic boundary conditions generated!')

    E = 0.5
    tow_A = (fabric.get_diameter(0) / 2) ** 2 * np.pi

    if date_str is None:
        date_str = f"{datetime.now():%b}{datetime.now().day}"

    filepath = f"beam/AngleInterlock/{date_str}/{linear_solve_type}/{strain_name}/{contact_name}/{schedule_str}/NL{nonlinear_max_iter:03d}/{pseudoT:02d}steps"
    if filename_base is None:
        filename_base = f"{filepath}"

    debug_path = f"debug/{filepath}_debug.h5" if debug_flags is not None else None

    if prof_file is None:
        prof_file = f"prof/{filepath}.json"

    profiler_name = f"Angle Interlock - beam ({linear_solve_type}, {contact_name}, {strain_name}, {schedule_str}, NL={nonlinear_max_iter}, steps={pseudoT})"

    linear_solve_type, damp_Newton_diag = resolve_solver(linear_solve_type)[0]
    def _execute():
        with create_debug_info(debug_path,debug_flags) as deb:
            res = solve_fiber_mechanics_bvp(
                fabric=fabric,
                rigid_mold=rigid_mold,
                materials=[
                    VTMSFiberMaterial(
                        id=fabric.get_material_id(i),
                        E=E,
                        A=np.pi * (fabric.get_diameter(i) / 2) ** 2,
                    )
                    for i in range(fabric.get_n_bundles())
                ],
                boundary_conditions=dyn_bcs,
                contact_options=contact_params,
                solver_options=SolverOptions(
                    linear_solve_type=linear_solve_type,
                    nonlinear_max_iter=nonlinear_max_iter,
                    nonlinear_absolute_tol=1e-5,
                    nonlinear_relative_tol=1e-3,
                    linear_max_iter=linear_max_iter,
                    max_backtracks=6,
                    max_linear_displacement=min(dx, fabric.diameters.min()) / 1,
                    line_search_fallback_alpha=0.1,
                    damp_Newton_diag=damp_Newton_diag,
                ),
                plot_convergence=False,
                filename_base=filename_base,
                pseudotime_iters=len(dyn_bcs),
                blow_up_threshold=10,
                pre_strain=pre_strain,
                debug_info=deb,
                strain_measure=strain_enum,
                element_type = 'beam',
            )
            jax.block_until_ready(res[0])
            return res

    if use_profiler:
        print(f"Running AngleInterlock with SegmentProfiler ('{profiler_name}')...")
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
    parser = argparse.ArgumentParser(description="Run AngleInterlock tension simulation.")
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
        default="tanh",
        choices=list(CONTACT_MODELS.keys()),
        help="Contact constitutive model (default: tanh)",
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
        default=25,
        help="Maximum nonlinear iterations per load step (default: 25)",
    )
    parser.add_argument(
        "--pseudoT",
        type=int,
        default=60,
        help="Number of pseudotime load steps (default: 60)",
    )
    parser.add_argument(
        "--date-str",
        type=str,
        default=None,
        help="Date string folder name under beam/AngleInterlock/ (default: current DayMonth e.g. Nov4)",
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
        default=["LOAD", "RELAX", "RELAX"],
        help="Stage schedule stages per parameter step, e.g. --schedule LOAD RELAX (default: ['LOAD', 'RELAX', 'RELAX'])",
    )
    parser.add_argument(
        "--max-pre-strain",
        type=float,
        default=5.0,
        help="Maximum pre-strain to ramp towards across load steps (default: 5.0)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = _parse_cli_args()
    flags = [
        (DebugOutputQuantities.RESIDUAL_NORM, DebugOutputStage.NONLINEAR_SOLVE),
        (DebugOutputQuantities.LINE_SEARCH_ALPHA, DebugOutputStage.NONLINEAR_SOLVE),
    ]
    run_tension(
        strain_measure=cli_args.strain_measure,
        contact_model=cli_args.contact_model,
        nonlinear_max_iter=cli_args.nonlinear_max_iter,
        pseudoT=cli_args.pseudoT,
        max_pre_strain=cli_args.max_pre_strain,
        linear_solve_type=cli_args.linear_solver,
        date_str=cli_args.date_str,
        filename_base=cli_args.filename_base,
        use_profiler=not cli_args.no_profile,
        schedule=cli_args.schedule,
        debug_flags=flags,
    )

