"""Finite element meshes, structured generators, and optional VTU I/O."""

from .io import read_mesh, write_vtu
from .mesh import (
    Mesh,
    box_hex,
    box_tet,
    rectangle_quad,
    rectangle_tri,
    unit_cube_hex,
    unit_cube_tet,
    unit_interval,
    unit_square_quad,
    unit_square_tri,
)

__all__ = [
    "Mesh",
    "unit_interval",
    "rectangle_tri",
    "unit_square_tri",
    "rectangle_quad",
    "unit_square_quad",
    "box_tet",
    "unit_cube_tet",
    "box_hex",
    "unit_cube_hex",
    "write_vtu",
    "read_mesh",
]
