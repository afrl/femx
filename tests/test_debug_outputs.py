import os
import tempfile
import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fe_jax.debug_outputs import (
    DebugFlags,
    DebugInfo,
    DebugOutputQuantities,
    DebugOutputStage,
    NullDebugInfo,
    NULL_DEBUG_INFO,
    create_debug_info,
    populate_debug_attributes,
)
from fe_jax.contact import ContactParams, elastic_contact_truss_tanh
from fe_jax.sparse_linear_solve import SolverOptions, LinearSolverType
from fe_jax.element_batch import StrainMeasure
from fe_jax.fiber_mechanics.vtms_structs import VTMSFabric


def test_null_debug_info():
    null_deb = NULL_DEBUG_INFO
    assert not null_deb.contains(DebugOutputQuantities.ELEMENT_JACOBIAN)
    assert not null_deb.stage_enabled(DebugOutputStage.TIME_STEP)
    assert null_deb.begin_stage() is None
    assert null_deb.output(DebugOutputQuantities.ELEMENT_JACOBIAN, "test", jnp.zeros(2)) is None
    null_deb.close()

    with null_deb as deb:
        assert deb is null_deb

    # populate_debug_attributes should safely no-op
    populate_debug_attributes(null_deb)


def test_create_debug_info_context_manager():
    with tempfile.TemporaryDirectory() as tmpdir:
        h5_path = os.path.join(tmpdir, "nested", "dir", "test_debug.h5")
        flags = [
            (DebugOutputQuantities.ELEMENT_JACOBIAN, DebugOutputStage.LINEAR_SOLVE),
            (DebugOutputQuantities.ELEMENT_RESIDUAL, DebugOutputStage.LINEAR_SOLVE),
        ]

        with create_debug_info(h5_path, flags=flags) as deb:
            assert isinstance(deb, DebugInfo)
            assert deb.contains(DebugOutputQuantities.ELEMENT_JACOBIAN)
            assert not deb.contains(DebugOutputQuantities.NODE_SOLUTION)

            deb.begin_stage(
                time_step=0,
                nonlinear_solve=0,
                linear_solve=0,
                current_stage=DebugOutputStage.LINEAR_SOLVE,
            )
            jax.effects_barrier()

            deb.output(DebugOutputQuantities.ELEMENT_JACOBIAN, "batch_0", jnp.ones((2, 2)))
            deb.output(DebugOutputQuantities.ELEMENT_RESIDUAL, "batch_0", -jnp.ones((2, 2)))

        # Assert file is closed upon exiting with block
        assert not deb.file.id.valid

        # Read back written data
        with h5py.File(h5_path, "r") as f:
            assert "ts_0/nl_0/linear_0/ELEMENT_JACOBIAN/batch_0" in f
            assert "ts_0/nl_0/linear_0/ELEMENT_RESIDUAL/batch_0" in f
            assert np.allclose(f["ts_0/nl_0/linear_0/ELEMENT_JACOBIAN/batch_0"][()], np.ones((2, 2)))


def test_populate_debug_attributes():
    with tempfile.TemporaryDirectory() as tmpdir:
        h5_path = os.path.join(tmpdir, "attrs_test.h5")

        fabric = VTMSFabric(
            name="test_fabric",
            material_ids=np.array([0]),
            diameters=np.array([0.1]),
            points=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 2.0]]),
            fiber_offsets=np.array([0, 3]),
            bundle_offsets=np.array([0, 1]),
        )

        contact_params = ContactParams(
            self_adjacency_block=10,
            contact_constitutive_model=elastic_contact_truss_tanh,
            D_stiffness_to_E_ratio=6.0,
            M_stiffness_to_E_ratio=0.001,
            M_to_D_ratio=1.0,
            C_to_D_ratio=0.8,
            contact_search_alpha=2.0,
        )

        solver_options = SolverOptions(
            linear_solve_type=LinearSolverType.CG_JAX_SCIPY_W_INFO,
            nonlinear_max_iter=50,
            linear_max_iter=200,
            max_linear_displacement=0.05,
        )

        with create_debug_info(h5_path) as deb:
            populate_debug_attributes(
                debug_info=deb,
                fabric=fabric,
                solver_options=solver_options,
                contact_options=contact_params,
                strain_measure=StrainMeasure.LINEAR,
                extra_attrs={"external_load": 100.0, "run_mode": "benchmark"},
            )

        with h5py.File(h5_path, "r") as f:
            # Check contact attrs
            assert f.attrs["contact_stiffness_model"] == "tanh"
            assert np.isclose(f.attrs["contact_D_stiffness_to_E_ratio"], 6.0)
            assert np.isclose(f.attrs["contact_C_to_D_ratio"], 0.8)

            # Check solver attrs
            assert f.attrs["solver_linear_solve_type"] == "CG_JAX_SCIPY_W_INFO"
            assert f.attrs["solver_nonlinear_max_iter"] == 50

            # Check strain and extra attrs
            assert f.attrs["strain_measure"] == "linear"
            assert f.attrs["external_load"] == 100.0
            assert f.attrs["run_mode"] == "benchmark"

            # Check mesh datasets
            assert "mesh/points" in f
            assert "mesh/fiber_offsets" in f
            assert np.allclose(f["mesh/points"][()], fabric.points)
