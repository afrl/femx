"""Shared pytest configuration and GPU VRAM safety guard."""

from __future__ import annotations

import os

# Enforce <= 50% GPU VRAM usage on shared GPUs before any JAX import initializes XLA.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.45")
os.environ.setdefault("MPLBACKEND", "Agg")
