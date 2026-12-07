"""Shared accuracy targets and run controls for the two continuation scripts."""
import os


def enabled(name):
    value = os.environ.get(name, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1; received {value!r}.")
    return value == "1"


DETAILED_DIAGNOSTICS = enabled("FEA_MULTINEWTON_DIAGNOSTICS")
FIRST_STAGE_ONLY = enabled("FEA_MULTINEWTON_FIRST_STAGE_ONLY")
TEMPERATURES = (25.0,) if FIRST_STAGE_ONLY else (25.0, 50.0, 75.0, 100.0)
JAX_GMRES_RESTART = 100
COMMON_TOLERANCES = dict(
    nonlinear_max_iter=500,
    nonlinear_relative_tol=1e-10,
    nonlinear_absolute_tol=1e-6,
    linear_max_iter=20000,
    linear_relative_tol=1e-10,
    linear_absolute_tol=1e-10,
)
