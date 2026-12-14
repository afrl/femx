"""
Common resolver utilities for FEA / JAX contact and mechanics experiments.
"""

from typing import Tuple, Union
import jax
from fe_jax import (
    elastic_contact_truss_constant,
    elastic_contact_truss_linear,
    elastic_contact_truss_piecewise_linear,
    elastic_contact_truss_piecewise_quadratic,
    elastic_contact_truss_exponential,
    elastic_contact_truss_tanh,
    StrainMeasure,
    LinearSolverType,
)

CONTACT_MODELS = {
    "tanh": elastic_contact_truss_tanh,
    "quadratic": elastic_contact_truss_piecewise_quadratic,
    "piecewise_quadratic": elastic_contact_truss_piecewise_quadratic,
    "piecewise_linear": elastic_contact_truss_piecewise_linear,
    "exponential": elastic_contact_truss_exponential,
    "constant": elastic_contact_truss_constant,
    "linear": elastic_contact_truss_linear,
}

SOLVERS = {
    "pardiso_no_damp": (LinearSolverType.SPSOLVE_PYPARDISO, 0.0),
    "pardiso_damp_0p1": (LinearSolverType.SPSOLVE_PYPARDISO, 0.1),
    "pardiso_damp_1p0": (LinearSolverType.SPSOLVE_PYPARDISO, 1.0),
    "cg_no_damp": (LinearSolverType.CG_JAX_SCIPY_W_INFO, 0.0),
    "cg_damp_0p1": (LinearSolverType.CG_JAX_SCIPY_W_INFO, 0.1),
    "cg_damp_1p0": (LinearSolverType.CG_JAX_SCIPY_W_INFO, 1.0),
    "bicgstab": (LinearSolverType.BICGSTAB_JAX_SCIPY, 0.0),
    "bicgstab_no_damp": (LinearSolverType.BICGSTAB_JAX_SCIPY, 0.0),
    "bicgstab_damp_0p1": (LinearSolverType.BICGSTAB_JAX_SCIPY, 0.1),
    "bicgstab_damp_1p0": (LinearSolverType.BICGSTAB_JAX_SCIPY, 1.0),
    "gmres": (LinearSolverType.GMRES_JAX_SCIPY, 0.0),
    "gmres_no_damp": (LinearSolverType.GMRES_JAX_SCIPY, 0.0),
    "gmres_damp_0p1": (LinearSolverType.GMRES_JAX_SCIPY, 0.1),
    "gmres_damp_1p0": (LinearSolverType.GMRES_JAX_SCIPY, 1.0),
}


def resolve_contact_model(contact_input: Union[jax.tree_util.Partial, str]) -> Tuple[jax.tree_util.Partial, str]:
    """Resolve a contact constitutive model from name or partial function."""
    if isinstance(contact_input, str):
        key = contact_input.lower().strip()
        if key not in CONTACT_MODELS:
            raise ValueError(
                f"Unknown contact model '{contact_input}'. Available choices: {list(CONTACT_MODELS.keys())}"
            )
        return CONTACT_MODELS[key], key

    # Extract name from Partial
    model = contact_input
    name = "custom"
    if hasattr(model, "args") and len(model.args) > 0:
        arg0 = model.args[0]
        if hasattr(arg0, "func"):
            name = arg0.func.__name__.lstrip("_").replace("contact_stiffness_", "")
        elif hasattr(arg0, "__name__"):
            name = arg0.__name__.lstrip("_").replace("contact_stiffness_", "")
    elif hasattr(model, "__name__"):
        name = model.__name__.lstrip("_")
    return model, name


def resolve_strain_measure(strain_input: Union[StrainMeasure, str]) -> Tuple[StrainMeasure, str]:
    """Resolve a strain measure from string or enum."""
    strain_measure = StrainMeasure.from_value(strain_input)
    strain_name = strain_measure.name.lower()
    return strain_measure, strain_name


def resolve_solver(
    solver_input: Union[LinearSolverType, str, Tuple[LinearSolverType, float]]
) -> Tuple[Tuple[LinearSolverType, float], str]:
    """Resolve a linear solver type and damping coefficient from string, enum, or tuple."""
    if isinstance(solver_input, LinearSolverType):
        return (solver_input, 0.0), solver_input.name.lower()

    if isinstance(solver_input, tuple) and len(solver_input) == 2:
        return solver_input, solver_input[0].name.lower()

    key = solver_input.lower().strip()
    if key in SOLVERS:
        return SOLVERS[key], key

    for member in LinearSolverType:
        if member.name.lower() == key:
            return (member, 0.0), key

    raise ValueError(f"Unknown solver '{solver_input}'. Available choices: {list(SOLVERS.keys())}")
