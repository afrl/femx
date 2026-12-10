"""fe_jax: GPU-accelerated multi-physics finite element analysis library in JAX."""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

__version__ = "0.2.0"

__all__ = ["__version__"]
