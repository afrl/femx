from igl import adjacency_list
from .contact import ContactPreprocessConfig
from .setup import *
from .utils import *
from .element_batch import StrainMeasure
from .element_batch_collection import *
from .solve_cg import cg as cg_w_info
from .sparse_matrix import *
from .sparse_linear_solve import *
from .constraints import *
from .constraint_system import *
from .dof_enumeration import *
from .boundary_conditions import *
from .load_system import *
from .contact import *
from .debug_outputs import *

import jax.numpy as jnp
import jax
import jax.experimental.sparse as jsparse

from enum import Enum
from dataclasses import dataclass
from typing import Callable, Any

from flax import struct

# os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.90"
@dataclass
class PreprocessedBVP:
    ebc: ElementBatchCollection
    assembly_map_b: list[jsparse.BCSR]
    constraint_system: ConstraintSystem
    jacobian_nnz: int
    element_residual_func: jax.tree_util.Partial
    f_ext: LoadSystem
    element_batches: list[ElementBatch]
    dof_enumeration: DofEnumeration
    n_vertices: int
    base_batch_count: int
    contact_batch_index: int | None
    contact_connectivity_en: np.ndarray | None


def _append_contact_batches(element_batches, contact_batch_generator, u_0_g):
    base_batch_count = len(element_batches)
    contact_batch_index = None
    if contact_batch_generator is not None:
        contact_batches = contact_batch_generator(u_0_g)
        if contact_batches is None:
            contact_batches = []
        if len(contact_batches) > 0:
            contact_batch_index = base_batch_count
        element_batches = [*element_batches, *contact_batches]
    return element_batches, base_batch_count, contact_batch_index


def _assert_same_batch_layout(previous: PreprocessedBVP, element_batches: list[ElementBatch]):
    E = tuple(b.connectivity_en.shape[0] for b in element_batches)
    N = tuple(b.connectivity_en.shape[1] for b in element_batches)
    U = tuple(b.n_dofs_per_basis for b in element_batches)
    M = tuple(b.material_params.shape[-1] for b in element_batches)
    if E != previous.ebc.E or N != previous.ebc.N or U != previous.ebc.U or M != previous.ebc.M:
        raise ValueError(
            "Dynamic BVP preprocess requires fixed batch layout. "
            "For Newton/Warp contact, ensure the contact batch is fixed-capacity."
        )

@partial(jax.jit, static_argnames=["i", "E", "N", "U"])
def __get_jacobian_indices(
    i: int,
    E: tuple[int, ...],
    N: tuple[int, ...],
    U: tuple[int, ...],
    connectivity: jnp.ndarray,
    EN_offsets: jnp.ndarray,
):
    dof_map = ebc_get_dof_map(
        i=i,
        E=E,
        N=N,
        U=U,
        connectivity=connectivity,
        EN_offsets=EN_offsets,
    )
    cols, rows = jax.vmap(jnp.meshgrid)(dof_map, dof_map)
    return jnp.vstack([rows.ravel(), cols.ravel()]).T

def _check_dof_limit(max_dof: int | jnp.ndarray) -> None:
    if int(max_dof) > 2_147_483_647:
        raise ValueError(
            f"Maximum degree of freedom index ({int(max_dof)}) exceeds 2,147,483,647 (2^31 - 1). "
            "64-bit bit-packed Jacobian keys require DOF indices <= 2^31 - 1 to prevent "
            "sign-bit overflow and key corruption in radix sort."
        )


@partial(jax.jit, static_argnames=["i", "E", "N", "U"])
def __get_jacobian_packed_keys(
    i: int,
    E: tuple[int, ...],
    N: tuple[int, ...],                                                                                                                                                                                            
    U: tuple[int, ...],
    connectivity: jnp.ndarray,
    EN_offsets: jnp.ndarray,
) -> jnp.ndarray:
    dof_map = ebc_get_dof_map(
        i=i,
        E=E,
        N=N,
        U=U,
        connectivity=connectivity,
        EN_offsets=EN_offsets,
    ).astype(jnp.int64)

    # Guard against DOF index exceeding 31-bit capacity (2,147,483,647)
    if dof_map.size > 0:
        jax.debug.callback(_check_dof_limit, jnp.max(dof_map))

    cols, rows = jax.vmap(jnp.meshgrid)(dof_map, dof_map)
    # Pack (row, col) into a single 64-bit integer
    return (rows.ravel() << 32) | (cols.ravel() & 0xFFFFFFFF)


@jax.jit
def _calculate_jacobian_unique_nnz_packed(
    ebc: ElementBatchCollection,
) -> jnp.ndarray:
    """
    Returns the number of non-zeros in the Jacobian for a collection of batches of elements,
    computed on GPU using 1D packed radix sort (CUB) to keep VRAM usage under ~380 MB.
    """ 
    keys = jnp.concatenate(
        [
            __get_jacobian_packed_keys(
                i, ebc.E, ebc.N, ebc.U, ebc.connectivity, ebc.EN_offsets
            )
            for i in range(ebc.B)
        ]
    )
    # 1D radix sort using NVIDIA CUB on GPU (~384 MB peak memory vs 8.81 GiB with lexsort)
    sorted_keys = jnp.sort(keys)
    diff = jnp.diff(sorted_keys)
    return jnp.sum(jnp.append(True, diff != 0))


@jax.jit
def _calculate_jacobian_unique_nnz_lexsort(
    ebc: ElementBatchCollection,
) -> jnp.ndarray:
    """
    Returns the number of non-zeros in the Jacobian using 2D coordinate lexsort.
    """
    non_zero_indices = jnp.vstack(
        [
            __get_jacobian_indices(
                i, ebc.E, ebc.N, ebc.U, ebc.connectivity, ebc.EN_offsets
            )
            for i in range(ebc.B)
        ]
    )
    # Get the permutation that sorts the non-zero entries (sorted by row then col)
    perm = jnp.lexsort((non_zero_indices[:, 1], non_zero_indices[:, 0]))
    # Sort the non-zero indices
    non_zero_indices = non_zero_indices[perm]
    # An array of non_zero_indices.shape[0]-1 that is a[i+1] - a[i]
    diff = jnp.diff(non_zero_indices, axis=0)
    # Boolean mask indicating if each (row, col) value is unique, shape=A.col.shape
    uniq_mask = jnp.append(True, (diff != 0).any(axis=1))
    return jnp.sum(uniq_mask)


def _calculate_jacobian_unique_nnz(
    ebc: ElementBatchCollection,
) -> jnp.ndarray:
    """
    Returns the number of non-zeros in the Jacobian for a collection of batches of elements.
    Method is selectable via FE_JAX_NNZ_METHOD environment variable:
      - 'packed'  (default): 1D 64-bit packed radix sort (~384 MB VRAM)
      - 'lexsort': 2D coordinate lexsort (~8.8 GiB VRAM)
    """
    method = os.environ.get("FE_JAX_NNZ_METHOD", "packed").lower()
    if method == "lexsort":
        return _calculate_jacobian_unique_nnz_lexsort(ebc)
    return _calculate_jacobian_unique_nnz_packed(ebc)

# def _calculate_jacobian_unique_nnz_jaxless_jitless(
#         ebc: ElementBatchCollection,                                                                                         
#     ) -> int:                                                                                                                
#         """                                                                                                                  
#         Returns the number of non-zeros in the Jacobian for a collection of batches of elements,                             
#         computed on CPU using NumPy to avoid GPU VRAM allocation.                                                            
#         """                                                                                                                  
#         # Bring flat connectivity to host as NumPy int64                                                                     
#         conn = np.asarray(ebc.connectivity, dtype=np.int64)                                                                  
#         offsets = np.asarray(ebc.EN_offsets)
        
#         all_keys = []
#         for i in range(ebc.B):
#             # Slice connectivity for batch i: shape (E[i], N[i])
#             batch_conn = conn[offsets[i] : offsets[i + 1]].reshape(ebc.E[i], ebc.N[i])
            
#             # Element DOF map: shape (E, N * U)
#             # e.g. for node n and DOF u: n * U + u
#             dofs = (batch_conn[:, :, None] * ebc.U[i] + np.arange(ebc.U[i])).reshape(ebc.E[i], -1)
            
#             # All pairs (row, col) within each element
#             K = dofs.shape[1]
#             rows = np.repeat(dofs, K, axis=1).ravel()
#             cols = np.tile(dofs, (1, K)).ravel()
            
#             # Pack (row, col) into a single 64-bit int for fast 1D unique
#             keys = (rows << 32) | (cols & 0xFFFFFFFF)
#             all_keys.append(keys)
            
#         return len(np.unique(np.concatenate(all_keys)))

@partial(jax.jit, static_argnames=("strain_measure",))
def _calculate_jacobian_batch_element_kernel(
    element_residual_func: jax.tree_util.Partial,
    constitutive_model: jax.tree_util.Partial,
    u_enu: jnp.ndarray,
    x_end: jnp.ndarray,
    dphi_dxi_qnp: jnp.ndarray,
    W_q: jnp.ndarray,
    material_params: jnp.ndarray,
    internal_state: jnp.ndarray,
    strain_measure: StrainMeasure,
) -> jnp.ndarray:
    """
    Calculates the element-level jacobian matrices for a batch of elements without any modification
    of the solution or residual to accomodate constraints.

    Parameters
    ----------
    element_residual_func: residual function emerging from weak form of governing equations
    constitutive_model: a partial function for the constitutive model
    u_enu: element node solution displacement array, ndarray[float, (E, N, U)]
    x_end: element node coordinate array, ndarray[float, (E, N, D)]
    dphi_dxi_qnp: basis function derivatives at quadrature points, ndarray[float, (Q, N, P)]
    W_q: quadrature weights, ndarray[float, (Q,)]
    material_params: material parameters for the batch
    internal_state: internal state variables for the batch

    Returns
    -------
    out: batch of element-level Jacobian matrices, ndarray[float, (E, N * U, N * U)]
    """

    E = x_end.shape[0]
    N = x_end.shape[1]
    D = x_end.shape[2]
    U = u_enu.shape[2]

    # Note: reshaped to be (# elements, # dofs per element) so that the jacfwd produces a
    # (# dofs per element, # dofs per element) matrix for each element.
    # Assumption: # dofs per element is N * U
    u_et = u_enu.reshape(E, N * U)

    # Note: captures dphi_dxi_qnp, W_q, and constitutive_model
    @jax.jit
    def residual_kernel(u_t, x_nd, material_params, internal_state_qi):
        u_nd = u_t.reshape(N, U)
        if is_required(element_residual_func, "strain_measure"):
            R_nu = element_residual_func(
                u_nd=u_nd,
                x_nd=x_nd,
                dphi_dxi_qnp=dphi_dxi_qnp,
                W_q=W_q,
                material_params=material_params,
                internal_state_qi=internal_state_qi,
                constitutive_model=constitutive_model,
                strain_measure=strain_measure,
            )[0]
        else:
            R_nu = element_residual_func(
                u_nd=u_nd,
                x_nd=x_nd,
                dphi_dxi_qnp=dphi_dxi_qnp,
                W_q=W_q,
                material_params=material_params,
                internal_state_qi=internal_state_qi,
                constitutive_model=constitutive_model,
            )[0]
        return R_nu.reshape(N * U)

    J_ett = jax.vmap(
        jax.jacfwd(residual_kernel, argnums=0),
        in_axes=(
            0,
            0,
            None if material_params.ndim == 1 else 0,
            None if internal_state.ndim < 3 else 0,
        ),
    )(u_et, x_end, material_params, internal_state)

    assert J_ett.shape == (
        E,
        N * U,
        N * U,
    ), f"Expected shape {(E, N * U, N * U)}, but received {J_ett.shape}"

    return J_ett


@partial(jax.jit, static_argnames=("strain_measure",))
def _calculate_jacobian_coo_terms_batch(
    element_residual_func: jax.tree_util.Partial,
    constitutive_model: jax.tree_util.Partial,
    material_params: jnp.ndarray,
    internal_state: jnp.ndarray,
    x_end: jnp.ndarray,
    dphi_dxi_qnp: jnp.ndarray,
    W_q: jnp.ndarray,
    dof_map_enu: jnp.ndarray,
    assembly_map: jsparse.BCSR,
    u_f: jnp.ndarray,
    strain_measure: StrainMeasure,
):
    u_enu = transform_global_unraveled_to_element_node(
        assembly_map, u_f, x_end.shape[0]
    )

    dof_map = dof_map_enu.reshape(x_end.shape[0], -1)
    # debug_print(dof_map)
    cols, rows = jax.vmap(jnp.meshgrid)(dof_map, dof_map)
    # debug_print(rows)
    # debug_print(cols)

    J_ett = _calculate_jacobian_batch_element_kernel(
        element_residual_func=element_residual_func,
        constitutive_model=constitutive_model,
        u_enu=u_enu,
        x_end=x_end,
        dphi_dxi_qnp=dphi_dxi_qnp,
        W_q=W_q,
        material_params=material_params,
        internal_state=internal_state,
        strain_measure=strain_measure,
    )
    # debug_print(J_ett)

    return (J_ett, rows, cols)


@partial(jax.jit, static_argnames=("debug_info", "precomputed_jacobian_nnz", "solver_options"))
def calculate_jacobian_wo_constraints(
    u_f: jnp.ndarray,
    element_residual_func: jax.tree_util.Partial,
    ebc: ElementBatchCollection,
    assembly_map_b: list[jsparse.BCSR],
    precomputed_jacobian_nnz: int,
    debug_info: DebugInfo | NullDebugInfo,
    solver_options: SolverOptions,
):

    # NOTE This could be slow, measure.  To speed up this section, it might help to
    # add a transform to a batch-level unraveled residual vector and accumulate those,
    # since that operation could be JIT compiled. Then you could loop over the batch level
    # and accumulate them into the global with one more batch-to-global transform.

    J_bett, rows, cols = zip(
        *[
            _calculate_jacobian_coo_terms_batch(
                element_residual_func=element_residual_func,
                constitutive_model=ebc.constitutive_models[i],
                material_params=ebc.get_material_params(i),
                internal_state=ebc.get_internal_state(i),
                x_end=ebc.get_x(i),
                dphi_dxi_qnp=ebc.get_dphi_dxi(i),
                W_q=ebc.get_weights(i),
                dof_map_enu=ebc.get_dof_map(i),
                assembly_map=assembly_map_b[i],
                u_f=u_f,
                strain_measure=ebc.strain_measures[i],
            )
            for i in range(ebc.B)
        ]
    )

    if debug_info.contains(DebugOutputQuantities.ELEMENT_JACOBIAN):
        for i, J_ett in enumerate(J_bett):
            debug_info.output(DebugOutputQuantities.ELEMENT_JACOBIAN, f"batch_{i}", J_bett[i])
            debug_info.output(
                DebugOutputQuantities.ELEMENT_JACOBIAN,
                f"batch_{i}_connectivity",
                ebc.get_connectivity(i)
            )

    J_ett = jnp.vstack(J_bett)
    rows = jnp.vstack(rows)
    cols = jnp.vstack(cols)

    # debug_print(J_ett)
    # debug_print(rows)
    # debug_print(cols)

    J_sparse_ff = jsparse.COO(
        (J_ett.ravel(), rows.ravel(), cols.ravel()),
        shape=(u_f.shape[0], u_f.shape[0]),
    )._sort_indices()

    J_sparse_ff = coo_sum_duplicates(
        J_sparse_ff, result_length=precomputed_jacobian_nnz
    )

    diag_mask = J_sparse_ff.row == J_sparse_ff.col
    J_sparse_ff = jsparse.COO(
        (
            jnp.where(diag_mask, J_sparse_ff.data + solver_options.damp_Newton_diag, J_sparse_ff.data),
            J_sparse_ff.row,
            J_sparse_ff.col,
        ),
        shape = J_sparse_ff.shape,
        rows_sorted = J_sparse_ff._rows_sorted,
        cols_sorted = J_sparse_ff._cols_sorted,
    )
    # J_sparse_ff.data = J_sparse_ff.data.at[J_sparse_ff.row == J_sparse_ff.col].add(1.)

    if debug_info.contains(DebugOutputQuantities.GLOBAL_JACOBIAN_COO):
        debug_info.output(DebugOutputQuantities.GLOBAL_JACOBIAN_COO, "data_wo_constraints", J_sparse_ff.data)
        debug_info.output(DebugOutputQuantities.GLOBAL_JACOBIAN_COO, "rows_wo_constraints", J_sparse_ff.row)
        debug_info.output(DebugOutputQuantities.GLOBAL_JACOBIAN_COO, "cols_wo_constraints", J_sparse_ff.col)

    return J_sparse_ff


@partial(jax.jit, static_argnames=("strain_measure",))
def _calculate_jacobian_diag_batch_element_kernel(
    element_residual_func: jax.tree_util.Partial,
    constitutive_model: jax.tree_util.Partial,
    u_enu: jnp.ndarray,
    x_end: jnp.ndarray,
    dphi_dxi_qnp: jnp.ndarray,
    W_q: jnp.ndarray,
    material_params: jnp.ndarray,
    internal_state: jnp.ndarray,
    strain_measure: StrainMeasure,
) -> jnp.ndarray:
    """
    Calculates the element-level jacobian diagonal matrices for a batch of elements without
    any modification of the solution or residual to accomodate constraints.

    Parameters
    ----------
    element_residual_func: residual function emerging from weak form of governing equations
    constitutive_model: a partial function for the constitutive model
    u_enu: element node solution displacement array, ndarray[float, (E, N, U)]
    x_end: element node coordinate array, ndarray[float, (E, N, D)]
    dphi_dxi_qnp: basis function derivatives at quadrature points, ndarray[float, (Q, N, P)]
    W_q: quadrature weights, ndarray[float, (Q,)]
    material_params: material parameters for each element batch
    internal_state: internal state variables for each element batch

    Returns
    -------
    diag_J_et: batch of element-level Jacobian diagonal vectors, ndarray[float, (E, N * U)]
    """

    E = x_end.shape[0]
    N = x_end.shape[1]
    D = x_end.shape[2]
    U = u_enu.shape[2]

    # Note: reshaped to be (# elements, # dofs per element) so that the jacfwd produces a
    # (# dofs per element, # dofs per element) matrix for each element.
    # Assumption: # dofs per element is N * U
    u_et = u_enu.reshape(E, N * U)

    # Note: captures dphi_dxi_qnp, W_q, and constitutive_model
    @jax.jit
    def residual_kernel(u_t, x_nd, material_params, internal_state):
        u_nd = u_t.reshape(N, U)
        if is_required(element_residual_func, "strain_measure"):
            R_nu = element_residual_func(
                u_nd=u_nd,
                x_nd=x_nd,
                dphi_dxi_qnp=dphi_dxi_qnp,
                W_q=W_q,
                material_params=material_params,
                internal_state_qi=internal_state,
                constitutive_model=constitutive_model,
                strain_measure=strain_measure,
            )[0]
        else:
            R_nu = element_residual_func(
                u_nd=u_nd,
                x_nd=x_nd,
                dphi_dxi_qnp=dphi_dxi_qnp,
                W_q=W_q,
                material_params=material_params,
                internal_state_qi=internal_state,
                constitutive_model=constitutive_model,
            )[0]
        return R_nu.reshape(N * U)

    def diag_J(u_t, x_nd, material_params, internal_state):
        return jnp.diagonal(
            jax.jacfwd(residual_kernel, argnums=0)(
                u_t, x_nd, material_params, internal_state
            )
        )

    diag_J_vmap = jax.vmap(
        diag_J,
        in_axes=(
            0,
            0,
            None if material_params.ndim == 1 else 0,
            None if internal_state.ndim < 3 else 0,
        ),
    )

    diag_J_et = diag_J_vmap(u_et, x_end, material_params, internal_state)

    assert diag_J_et.shape == (
        E,
        N * U,
    ), f"Expected shape {(E, N * U)}, but received {diag_J_et.shape}"

    return diag_J_et


@partial(jax.jit, static_argnames=("strain_measure",))
def _calculate_jacobian_diag_coo_terms_batch(
    element_residual_func: jax.tree_util.Partial,
    constitutive_model: jax.tree_util.Partial,
    material_params: jnp.ndarray,
    internal_state: jnp.ndarray,
    x_end: jnp.ndarray,
    dphi_dxi_qnp: jnp.ndarray,
    W_q: jnp.ndarray,
    dof_map_enu: jnp.ndarray,
    assembly_map: jsparse.BCSR,
    u_f: jnp.ndarray,
    strain_measure: StrainMeasure,
):
    u_enu = transform_global_unraveled_to_element_node(
        assembly_map, u_f, x_end.shape[0]
    )

    dof_map = dof_map_enu.reshape(x_end.shape[0], -1)
    # debug_print(dof_map)

    diag_J_et = _calculate_jacobian_diag_batch_element_kernel(
        element_residual_func=element_residual_func,
        constitutive_model=constitutive_model,
        u_enu=u_enu,
        x_end=x_end,
        dphi_dxi_qnp=dphi_dxi_qnp,
        W_q=W_q,
        material_params=material_params,
        internal_state=internal_state,
        strain_measure=strain_measure,
    )
    # debug_print(diag_J_et)

    return (diag_J_et, dof_map)


def calculate_jacobian_diag_wo_constraints(
    u_f: jnp.ndarray,
    element_residual_func: jax.tree_util.Partial,
    ebc: ElementBatchCollection,
    assembly_map_b: list[jsparse.BCSR],
):

    # NOTE This could be slow, measure.  To speed up this section, it might help to
    # add a transform to a batch-level unraveled residual vector and accumulate those,
    # since that operation could be JIT compiled. Then you could loop over the batch level
    # and accumulate them into the global with one more batch-to-global transform.

    diag_J_et, indices = zip(
        *[
            _calculate_jacobian_diag_coo_terms_batch(
                element_residual_func=element_residual_func,
                constitutive_model=ebc.constitutive_models[i],
                material_params=ebc.get_material_params(i),
                internal_state=ebc.get_internal_state(i),
                x_end=ebc.get_x(i),
                dphi_dxi_qnp=ebc.get_dphi_dxi(i),
                W_q=ebc.get_weights(i),
                dof_map_enu=ebc.get_dof_map(i),
                assembly_map=assembly_map_b[i],
                u_f=u_f,
                strain_measure=ebc.strain_measures[i],
            )
            for i in range(ebc.B)
        ]
    )
    # diag_J_et = jnp.vstack(diag_J_et).ravel()
    # indices = jnp.vstack(indices).ravel()
    diag_J_et = jnp.concatenate([x.ravel() for x in diag_J_et])
    indices = jnp.concatenate([x.ravel() for x in indices])

    # debug_print(diag_J_et)
    # debug_print(indices)

    diag_J_f = jnp.zeros_like(u_f)
    diag_J_f = diag_J_f.at[indices].add(diag_J_et)

    return diag_J_f


@partial(jax.jit, static_argnames=("strain_measure",))
def _calculate_residual_wo_constraints_batch(
    element_residual_func: jax.tree_util.Partial,
    constitutive_model: jax.tree_util.Partial,
    material_params: jnp.ndarray,
    internal_state: jnp.ndarray,
    x_end: jnp.ndarray,
    dphi_dxi_qnp: jnp.ndarray,
    W_q: jnp.ndarray,
    assembly_map: jsparse.BCSR,
    u_f: jnp.ndarray,
    strain_measure: StrainMeasure,
):
    # Extract shape constants needed for args
    E = x_end.shape[0]
    N = x_end.shape[1]
    D = x_end.shape[2]

    assert (
        N == dphi_dxi_qnp.shape[1]
    ), f"Number of nodes per element {N} must match the number of basis functions {dphi_dxi_qnp.shape[1]}."

    u_enu = transform_global_unraveled_to_element_node(assembly_map, u_f, E)

    # A vmap'ed version of the element residual function that maps over the elements
    residual_func = (
        partial(element_residual_func, strain_measure=strain_measure)
        if is_required(element_residual_func, "strain_measure")
        else element_residual_func
    )

    R_vmap = jax.vmap(
        residual_func,
        in_axes=(
            0,  # u_end -> u_nd
            0,  # x_end -> x_nd
            None,  # dphi_dxi_qnp
            None,  # W_q
            (
                None if material_params.ndim == 1 else 0
            ),  # material_params_eqm -> material_params_qm or material_params_em -> material_params_m
            (
                None if internal_state.ndim < 3 else 0
            ),  # internal_state_eqi -> internal_state_qi
            None,  # constitutive_model
        ),
    )

    R_enu, internal_state = R_vmap(
        u_enu,
        x_end,
        dphi_dxi_qnp,
        W_q,
        material_params,
        internal_state,
        constitutive_model,
    )

    return R_enu, internal_state


def calculate_residual_wo_constraints(
    element_residual_func: jax.tree_util.Partial,
    ebc: ElementBatchCollection,
    assembly_map_b: list[jsparse.BCSR],
    u_f: jnp.ndarray,
    debug_info: DebugInfo | NullDebugInfo,
):
    """
    Calculates the residual and updated internal state variables without any modification
    of the solution or residual to accomodate constraints.

    Parameters
    ----------
    element_residual_func : residual function emerging from weak form of governing equations
    ebc                   : collection of element batches containing mesh, property, and state information
    assembly_map_b        : list of assembly maps for each element batch
    u_f                   : current solution (displacement), ndarray[float, (V * D)]

    Returns
    -------
    R_f                     : residual vector evaluated at the solution, ndarray[float, (V * D)]
    new_internal_state_beqi : updated internal state variables for each element batch
    """
    # TODO change the pattern to accept donated arrays to hold R_f and new_internal_state_beqi

    # NOTE This could be slow, measure.  To speed up this section, it might help to
    # add a transform to a batch-level unraveled residual vector and accumulate those,
    # since that operation could be JIT compiled. Then you could loop over the batch level
    # and accumulate them into the global with one more batch-to-global transform.

    result = [
        _calculate_residual_wo_constraints_batch(
            element_residual_func=element_residual_func,
            constitutive_model=ebc.constitutive_models[i],
            material_params=ebc.get_material_params(i),
            internal_state=ebc.get_internal_state(i),
            x_end=ebc.get_x(i),
            dphi_dxi_qnp=ebc.get_dphi_dxi(i),
            W_q=ebc.get_weights(i),
            assembly_map=assembly_map_b[i],
            u_f=u_f,
            strain_measure=ebc.strain_measures[i],
        )
        for i in range(ebc.B)
    ]  # for each item, 0: R_end, 1: internal_state

    if debug_info.contains(DebugOutputQuantities.ELEMENT_RESIDUAL):
        for i, res in enumerate(result):
            debug_info.output(
                DebugOutputQuantities.ELEMENT_RESIDUAL,
                f"batch_{i}_residual_wo_constraints",
                res[0]
            )
            debug_info.output(
                DebugOutputQuantities.ELEMENT_RESIDUAL,
                f"batch_{i}_connectivity",
                ebc.get_connectivity(i)
            )

    R_f = jnp.zeros_like(u_f)
    for i in range(ebc.B):
        R_f += transform_element_node_to_global_unraveled_sum(
            assembly_map=assembly_map_b[i], v_en=result[i][0]
        )

    new_internal_state_beqi = [result[i][1] for i in range(ebc.B)]
    # TODO split this out into a separate call

    # NOTE here is an alternative implementation leveraging fori, but the index i is a traced
    # array and therefore cannot be used to index into the lists, such as a constitutive_model_b.
    # Keeping this implementation here to revisit for optimization.
    """
    def fori_body(i, R_f) -> jnp.ndarray:
        R_enu, internal_state = _calculate_residual_wo_dirichlet_batch(
            element_residual_func=element_residual_func,
            constitutive_model=constitutive_model_b[i],
            material_params=material_params_beqm[i],
            internal_state=internal_state_beqi[i],
            x_end=x_bend[i],
            dphi_dxi_qnp=dphi_dxi_bqnp[i],
            W_q=W_bq[i],
            assembly_map=assembly_map_b[i],
            u_f=u_f,
        )
        return R_f + transform_element_node_to_global_unraveled_sum(
            assembly_map=assembly_map_b[i], v_en=R_enu
        )

    R_f = jax.lax.fori_loop(
        lower=0, upper=B, body_fun=fori_body, init_val=jnp.zeros_like(u_f), unroll=True
    )
    """

    return R_f, new_internal_state_beqi


def calculate_residual_w_constraints(
    u_f: jnp.ndarray,
    element_residual_func: jax.tree_util.Partial,
    ebc: ElementBatchCollection,
    assembly_map_b: list[jsparse.BCSR],
    constraints: ConstraintSystem,
    f_ext,
    debug_info: DebugInfo | NullDebugInfo,
):
    """
    Compute the residual vector and updated internal state variables given the current
    solution and state information with constraints applied.

    Parameters
    ----------
    element_residual_func : residual function emerging from weak form of governing equations
    ebc                   : collection of element batches containing mesh, property, and state information
    assembly_map_b        : list of assembly maps for each element batch
    u_f                   : current solution (displacement), ndarray[float, (V * D)]
    constraints           : system of linear constraints (MultiPointConstraints and Dirichlet BCs)

    Returns
    -------
    R_f                     : residual vector evaluated at the solution with constraints applied,
                              ndarray[float, (V * D)]
    new_internal_state_beqi : updated internal state variables for each element batch
    """
    # Note: this is neccessary to ensure the Jacobian is symmetric. Without this,
    # the autodiff would result in 0's on rows (except on the diagonal) for entries
    # corresponding to Dirichlet BC's, but the columns would be non-zero.
    # debug_print(u_f)_calculate_jacobian_unique_nnz
    u_f_w_constraints = constraints.apply_to_solution(u_f)
    # debug_print(u_f_w_constraints)

    R_f, new_internal_state_beqi = calculate_residual_wo_constraints(
        element_residual_func=element_residual_func,
        ebc=ebc,
        assembly_map_b=assembly_map_b,
        u_f=u_f_w_constraints,
        debug_info = debug_info,
    )

    # Zero out terms corresponding to Dirichlet BCs and add (solution - what it should be) for those constrained DoFs.
    # This will ensure there will be a 1 on the diagonal of the Jacobian and also return the right residual.
    # debug_print(R_f)
    R_f = f_ext.apply_to_residual(R_f)
    R_f = constraints.apply_to_residual(R_f, u_f)
    # debug_print(R_f)

    return R_f, new_internal_state_beqi


def __extract_first_element(func, u_f):
    """Executes the function and extracts the first element of the returned tuple."""
    return func(u_f=u_f)[0]

def phi_outer(u,residual_func):
    return 0.5*jnp.sum(residual_func(u)**2)

def line_search(
    u_f: jnp.ndarray,
    delta_u: jnp.ndarray,
    R_f: jnp.ndarray,
    residual_func: Callable[[jnp.ndarray], jnp.ndarray],
    max_backtracks: int,
    fallback_alpha: float,
    phi_max_history: float | jnp.ndarray,
    growth_scale: float,
    c1: float,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    # norm_R0 = 1/2*jnp.linalg.norm(R_f)**2
    def phi(alpha):
        return phi_outer(u_f+alpha*delta_u,residual_func)
    phi_prime_0 = jax.grad(phi)(0.0)
    phi_0 = phi(0.0)

    def alpha_quad(alpha_curr):
        denom = 2*(phi(alpha_curr) - alpha_curr*phi_prime_0 - phi_0)
        denom_safe = jnp.where(jnp.abs(denom) < 1e-12, 1.0, denom)
        return jnp.where(                                                                                                                                                                                          
            jnp.abs(denom) < 1e-12,                                                                                                                                                                                
            0.5 * alpha_curr,                                                                                                                                                                                      
            -(alpha_curr**2 * phi_prime_0) / denom_safe,
        )
    
    def alpha_cubic(alpha_prev, alpha_curr):
        d_phi_prev = phi(alpha_prev) - (alpha_prev*phi_prime_0+phi_0)
        d_phi_curr = phi(alpha_curr) - (alpha_curr*phi_prime_0+phi_0)

        denom = alpha_prev**2*alpha_curr**2*(alpha_prev-alpha_curr)
        # Prevent 0/0 when alpha_prev == alpha_curr (at n=0)
        denom_safe = jnp.where(denom == 0.0, 1.0, denom)
        a = (alpha_curr**2*d_phi_prev - alpha_prev**2*d_phi_curr)/denom_safe
        b = (alpha_prev**3*d_phi_curr - alpha_curr**3*d_phi_prev)/denom_safe
        c = phi_prime_0

        discrim = b**2-3*a*c
        a_safe = jnp.where(jnp.abs(a) < 1e-12, 1.0, a)
        return jnp.where(
            (discrim < 0.0) | (jnp.abs(a) < 1e-12), 
            0.5 * alpha_curr, 
            (-b + jnp.sqrt(jnp.maximum(0.0, discrim))) / (3.0 * a_safe) 
        ) 
        
    def cond_fun(state):
        alpha_prev, alpha_curr, n, accepted = state
        return jnp.logical_and(n < max_backtracks, jnp.logical_not(accepted))

    def body_fun(state):
        alpha_prev, alpha_curr, n, _ = state
        alpha_next = jnp.where(
            n==0,
            alpha_quad(alpha_curr),
            alpha_cubic(alpha_prev,alpha_curr)
        )
        alpha_next = jnp.clip(alpha_next, 0.1*alpha_curr, 0.5*alpha_curr)
        # alpha_prev = alpha_curr
        # alpha_curr = jnp.clip(alpha_new,0.1*alpha_curr,0.5*alpha_curr)
        # alpha = alpha*0.5
        # u_trial = u_f + alpha*delta_u
        # R_trial = residual_func(u_trial)
        # norm_trial = jnp.linalg.norm(R_trial)                                                                                                                                                                              
        accepted = phi(alpha_next) <= growth_scale*phi_max_history + c1*alpha_next*phi_prime_0
        # accepted = jnp.linalg.norm(R_trial) <= growth_scale*norm_R0
        # jax.debug.print(
        #     'n = {n}, alpha = {a}, ||R_trial|| = {Rt}, ||R_f|| = {Rf}, ||delta_u|| = {du}',
        #     n = n,
        #     a = alpha,
        #     Rt = jnp.linalg.norm(R_trial),
        #     Rf = norm_R0,
        #     du = jnp.max(jnp.linalg.norm(delta_u.reshape((-1, 3)), axis=1)),
        # )
        return alpha_curr, alpha_next, n+1, accepted

    # alpha = jnp.minimum(jnp.array(1.0), jnp.array(2.0)*initial_alpha)
    alpha_0 = 1.0
    alpha_1 = 1.0
    # norm_trial = jnp.linalg.norm(R_trial)                                                                                                                                                                              
    accepted = phi(alpha_1) <= growth_scale*phi_max_history + c1*alpha_1*phi_prime_0
    # accepted = norm_trial <= growth_scale*R_max_history - c1*alpha*norm_R0
    # accepted = jnp.linalg.norm(R_trial) <= growth_scale*norm_R0

    init = (alpha_0, alpha_1, jnp.array(0, dtype=jnp.int32), accepted)
    _, alpha, _, accepted = jax.lax.while_loop(cond_fun, body_fun, init)
    u_trial = u_f + alpha*delta_u
    R_trial = residual_func(u_trial)
    def accept_branch(args):
        u_trial, R_trial, alpha = args
        return u_trial, R_trial, alpha
    def fallback_branch(args):
        _, _, _ = args
        # jax.debug.print( 
        #     "ERROR: Backtracking line search failed after {n} backtracks. ||R_0||={R0}", 
        #     n=max_backtracks, 
        #     R0=norm_R0, 
        # ) 

        # # Returning NaN poisons the step and safely signals failure out of JIT 
        # return jnp.full_like(u_trial, jnp.nan), R_trial, alpha 

        alpha = jnp.asarray(fallback_alpha, dtype=delta_u.dtype)
        u_trial = u_f + alpha*delta_u
        R_trial = residual_func(u_trial)

        jax.debug.print(
            "WARNING: Backtracking line search failed after {n} backtracks. "
            "Using fallback alpha={a}. ||R_trial||={Rt}, ||R_0||={R0}",
            n=max_backtracks,
            a=alpha,
            Rt=jnp.linalg.norm(R_trial),
            R0=jnp.linalg.norm(residual_func(u_f)),
        )

        return u_trial, R_trial, alpha
    return jax.lax.cond(accepted,accept_branch,fallback_branch,operand = (u_trial,R_trial,alpha),)

def solve_nonlinear_step(
    element_residual_func: jax.tree_util.Partial,
    ebc: ElementBatchCollection,
    assembly_map_b: list[jsparse.BCSR],
    jacobian_nnz: int,
    u_0_g: jnp.ndarray,
    constraints: ConstraintSystem,
    solver_options: SolverOptions,
    f_ext: LoadSystem,
    debug_info: DebugInfo | NullDebugInfo,
    element_diagnostic_outputs: Callable | None = None,
    time_step: int = 0,
):
    """
    Solve the linearized system of equations emerging from the governing equations.
    This can be used within an outer loop to solve linear PDEs across time steps with different
    boundary conditions or to solve a nonlinear problem (via Newton's method for example).

    Parameters
    ----------
    element_residual_func : residual function emerging from weak form of governing equations
    ebc                   : collection of element batches containing mesh, property, and state information
    assembly_map_b        : list of assembly maps for each element batch
    jacobian_nnz          : number of non-zeros in the Jacobian matrix
    u_0_g                 : initial solution guess, ndarray[float, (V * D)]
    constraints           : system of linear constraints (MultiPointConstraints and Dirichlet BCs)
    solver_options        : options for the linear and nonlinear solvers

    Returns
    -------
    u_f                     : solution (displacement), ndarray[float, (V * D)]
    new_internal_state_beqi : updated internal state variables for each element batch
    R_f                     : residual vector evaluated at the solution, ndarray[float, (V * D)]
    relative_error          : final relative error (L2 norm)
    info                    : solver result information
    """

    # Helpful for debugging array shapes
    # """
    print(f"Global dimensionality : {ebc.D}")
    print(f"# of batches : {ebc.B}")
    # for i in range(ebc.B):
    #     print(
    #         f"For batch {i}:\n\t",
    #         f"Number of elements : {ebc.E[i]}\n\t",
    #         f"Number of nodes / element : {ebc.N[i]}\n\t",
    #         f"Number of quadrature points : {ebc.Q[i]}\n\t",
    #         f"Parametric dimensionality: {ebc.P[i]}\n\t",
    #         f"Number of material parameters per quad point: {ebc.M[i]}",
    #     )
    # """

    debug_info.begin_stage(
        time_step=time_step,
        nonlinear_solve=0,
        linear_solve=0,
        current_stage=DebugOutputStage.NONLINEAR_SOLVE,
    )

    # Function that produces (R(u), ISVs)
    residual_isv_func_w_constraints = jax.jit(
        partial(
            calculate_residual_w_constraints,
            element_residual_func=element_residual_func,
            ebc=ebc,
            assembly_map_b=assembly_map_b,
            constraints=constraints,
            f_ext=f_ext,
            debug_info=debug_info,
        )
    )

    # Function that produces R(u)
    residual_func_w_constraints = jax.jit(
        partial(__extract_first_element, residual_isv_func_w_constraints)
    )


    # Function that produces J(u) without Dirichlet BCs and MPCs applied
    jacobian_func_wo_constraints = jax.jit(
        partial(
            calculate_jacobian_wo_constraints,
            element_residual_func=element_residual_func,
            ebc=ebc,
            assembly_map_b=assembly_map_b,
            precomputed_jacobian_nnz=jacobian_nnz,
            debug_info=debug_info,
            solver_options=solver_options,
        )
    )

    # breakpoint()
    # Function that produces diag(J(u)) without Dirichlet BCs and MPCs applied
    jacobian_diag_func_wo_constraints = jax.jit(
        partial(
            calculate_jacobian_diag_wo_constraints,
            element_residual_func=element_residual_func,
            ebc=ebc,
            assembly_map_b=assembly_map_b,
        )
    )

    R_f, new_internal_state_beqi = residual_isv_func_w_constraints(u_f=u_0_g)
    initial_R_f_norm = jnp.linalg.norm(R_f)

    phi_history = jnp.full(
        (solver_options.line_search_memory_window,),
        phi_outer(u_0_g,residual_func_w_constraints)
    )

    if element_diagnostic_outputs is not None:
        element_diagnostic_outputs()

    def while_cond(args) -> bool:
        nl_iteration, u_f, R_f, new_internal_state_beqi, info, phi_history = args
        absolute_error = jnp.linalg.norm(R_f)
        relative_error = absolute_error / initial_R_f_norm
        jax.debug.print(
            "End of iteration {x} rel error {y}, abs error {z}",
            x=nl_iteration - 1,
            y=relative_error,
            z=absolute_error,
        )
        """
        jax.debug.print(
            "Convergence criteria: {} {} {}",
            nl_iteration < solver_options.nonlinear_max_iter,
            relative_error > solver_options.nonlinear_relative_tol,
            absolute_error > solver_options.nonlinear_absolute_tol,
        )
        """
        return (
            (nl_iteration < solver_options.nonlinear_max_iter)
            & (relative_error > solver_options.nonlinear_relative_tol)
            & (absolute_error > solver_options.nonlinear_absolute_tol)
        )

    print(
        "WARNING: If using a solver that requires a Jacobian, Dirichlet BCs are being applied but multi-point constraints are NOT."
    )


    def while_body(
        args: tuple[int, jnp.ndarray, jnp.ndarray, jnp.ndarray, SolverResultInfo, jnp.ndarray],
    ) -> tuple[int, jnp.ndarray, jnp.ndarray, jnp.ndarray, SolverResultInfo, jnp.ndarray]:
        nl_iteration, u_f, R_f, new_internal_state_beqi, info, phi_history = args

        debug_info.begin_stage(
            time_step=time_step,
            nonlinear_solve=nl_iteration+1,
            linear_solve=0,
            current_stage=DebugOutputStage.LINEAR_SOLVE,
        )

        delta_u, info = linear_solve(
            residual=Residual(
                function=jax.tree_util.Partial(residual_func_w_constraints),
                dirichlet_bcs_builtin=True,
            ),
            jacobian=Jacobian(
                function=jax.tree_util.Partial(jacobian_func_wo_constraints),
                dirichlet_bcs_builtin=False,
            ),
            jacobian_diagonal=JacobianDiagonl(
                function=jax.tree_util.Partial(jacobian_diag_func_wo_constraints),
                dirichlet_bcs_builtin=False,
            ),
            constraints=constraints,
            solver_options=solver_options,
            solver_info_0=info,
            check_consistency=False,
            x_0=u_f,
            f_ext=f_ext,
        )
        # jax.debug.print('linear_iterations: {x}',x=info.linear_iterations_per_nonlinear_iteration)

        debug_info.begin_stage(
            time_step=time_step,
            nonlinear_solve=nl_iteration+1,
            linear_solve=0,
            current_stage=DebugOutputStage.NONLINEAR_SOLVE,
        )

        D = ebc.U[0]
        max_d = solver_options.max_linear_displacement
        # TODO this only words if delta_u ONLY consists of nodal values, if other global DOFs are present this, need to be update (both the norm and the reshape with D.
        max_u = jnp.max(jnp.linalg.norm(delta_u.reshape((-1, D))[:,:3], axis=1))
        scale = jnp.minimum(1.0, max_d / jnp.maximum(1e-16, max_u))
        # jax.debug.print('scale = {s}',s=scale)
        delta_u = delta_u * scale
        # u_f = u_f + delta_u
        # R_f = residual_isv_func_w_constraints(u_f=u_f)[0]

        # backtracking line search
        # jax.debug.print('||delta_u = {du}',du = jnp.max(jnp.linalg.norm(delta_u.reshape((-1, D)), axis=1)))
        M = solver_options.line_search_memory_window
        phi_max_history = jnp.max(phi_history)

        u_f_old = u_f
        u_f, R_f, alpha = line_search(
            u_f = u_f,
            delta_u = delta_u,
            R_f=R_f,
            residual_func = residual_func_w_constraints,
            max_backtracks=solver_options.max_backtracks,
            fallback_alpha=solver_options.line_search_fallback_alpha,
            growth_scale=solver_options.line_search_residual_growth_scale,
            # R_max_history=solver_options.line_search_memory_window,
            phi_max_history=phi_max_history,
            c1=solver_options.line_search_c1,
        )
        R_f, new_internal_state_beqi = residual_isv_func_w_constraints(u_f)

        phi_history = jnp.roll(phi_history, 1).at[0].set(phi_outer(u_f,residual_func_w_constraints))

        if debug_info.contains(DebugOutputQuantities.NODE_SOLUTION):
            debug_info.output(DebugOutputQuantities.NODE_SOLUTION, "u", u_f.reshape(-1,D))

        if debug_info.contains(DebugOutputQuantities.NODE_RESIDUAL):
            debug_info.output(DebugOutputQuantities.NODE_RESIDUAL, "residual", R_f.reshape(-1,D))

        if debug_info.contains(DebugOutputQuantities.RESIDUAL_NORM):
            debug_info.output(DebugOutputQuantities.RESIDUAL_NORM, "residual_norm", jnp.linalg.norm(R_f))

        if debug_info.contains(DebugOutputQuantities.MAX_DISPLACEMENT):
            debug_info.output(DebugOutputQuantities.MAX_DISPLACEMENT, "max_displacement", jnp.linalg.norm(u_f-u_f_old,axis=1))

        if debug_info.contains(DebugOutputQuantities.LINE_SEARCH_ALPHA):
            debug_info.output(DebugOutputQuantities.LINE_SEARCH_ALPHA, "alpha", alpha)

        if debug_info.contains(DebugOutputQuantities.GLOBAL_JACOBIAN_COO):
            jacobian_func_wo_constraints(u_f)
            debug_info.output(DebugOutputQuantities.GLOBAL_JACOBIAN_COO, "dep_dofs", constraints.dep_dofs)
            debug_info.output(DebugOutputQuantities.GLOBAL_JACOBIAN_COO, "n_dofs", jnp.array([u_f.shape[0]]))

        return (
            nl_iteration + 1,
            u_f,
            R_f,
            new_internal_state_beqi,
            info.increment_nl_iteration(),
            phi_history,
        )

    _, u_f, R_f, new_internal_state_beqi, info, _ = jax.lax.while_loop(
        cond_fun=while_cond,
        body_fun=while_body,
        init_val=(
            0,
            u_0_g,
            R_f,
            new_internal_state_beqi,
            init_solver_info(solver_options),
            phi_history,
        ),
    )

    absolute_error = jnp.linalg.norm(R_f)
    relative_error = absolute_error / initial_R_f_norm

    return (u_f, new_internal_state_beqi, R_f, relative_error, info)

def convert_boundary_conditions(
    boundary_conditions: List[DirichletBC | PeriodicBC],
    vertices_vd: np.ndarray[Any, np.dtype[np.floating[Any]]],
    dof_enumeration: DofEnumeration,
    n_solution_components: int,
    global_values: List[int] | None = None,
    multipoint_constraints: List[MultiPointConstraint] | None = None,
):
    fixed_point_constraints, boundary_multipoint_constraints = (
        convert_boundary_conditions_to_constraints(
            boundary_conditions=boundary_conditions,
            vertices_vd=vertices_vd,
            dof_enumeration=dof_enumeration,
            n_solution_components=n_solution_components,
            global_values=global_values,
        )
    )
    multipoint_constraints = consolidate_multipoint_constraints(
        fixed_point_constraints=fixed_point_constraints,
        multipoint_constraints=[
            *boundary_multipoint_constraints,
            *multipoint_constraints,
        ],
    )

    constraint_system = convert_constraints_to_system(
        fixed_point_constraints=fixed_point_constraints,
        multipoint_constraints=multipoint_constraints,
        n_total_dofs=dof_enumeration.n_local_dofs(),
    )

    external_load = convert_boundary_conditions_to_external_load(
        boundary_conditions=boundary_conditions,
        vertices_vd=vertices_vd,
        dof_enumeration=dof_enumeration,
        n_solution_components=n_solution_components,
        global_values=global_values,
    )

    f_ext = convert_external_load_to_system(external_load)

    return (constraint_system, f_ext)


def preprocess_bvp_initial(
    vertices_vd: np.ndarray[Any, np.dtype[np.floating[Any]]],
    element_batches: list[ElementBatch],
    element_residual_func: jax.tree_util.Partial,
    boundary_conditions: List[DirichletBC | NeumannBC | PeriodicBC] | None = None,
    multipoint_constraints: List[MultiPointConstraint] | None = None,
    global_values: List[int] | None = None,
    contact_batch_generator: Callable | None = None,
    u_0_g: jnp.ndarray | None = None,
):
    """
    Converts information from a user-facing format to a JAX-ameniable format.
    """
    if boundary_conditions is None:
        boundary_conditions = []
    if multipoint_constraints is None:
        multipoint_constraints = []
    if global_values is None:
        global_values = []

    # For 1D problems, the vertices may be given as a 1D array, so we need to reshape it to a 2D array
    if vertices_vd.ndim == 1:
        vertices_vd = np.expand_dims(vertices_vd, axis=1)

    B = len(element_batches)
    V = vertices_vd.shape[0]
    D = vertices_vd.shape[1]
    U = element_batches[0].n_dofs_per_basis
    n_total_dofs = V * U + sum(global_values)
    assert n_total_dofs <= 2_147_483_647, (
        f"Total degrees of freedom ({n_total_dofs}) exceeds 2,147,483,647 (2^31 - 1). "
        "64-bit bit-packed Jacobian keys require DOF indices <= 2^31 - 1."
    )

    element_batches, base_batch_count, contact_batch_index = _append_contact_batches(
        element_batches, contact_batch_generator, u_0_g
    )
        # TODO print how many contact elements were discovered

    # Validate input
    assert D <= 3
    assert len(boundary_conditions) <= U * V
    for b in element_batches:
        assert b.connectivity_en.shape[1] <= V
    for b in element_batches:
        assert (
            b.n_dofs_per_basis == element_batches[0].n_dofs_per_basis
        ), "The current DoF enumeration algorithm requires that the number of DoFs per a basis support point be constant across batches."

    # Enumerate degrees of freedom
    # NOTE: this currently assumes that the element_batches contains ALL elements
    # that will exist on this rank for the respective solve. If this is not the case,
    # we will need to construct the enumeration at a point where all element information
    # is known and pass it into this function.
    # NOTE assertion above ensures U is constant across batches
    dof_enumeration = DofEnumeration(
        n_owned_elements=sum([b.connectivity_en.shape[0] for b in element_batches]),
        n_owned_dofs=n_total_dofs,
        n_local_ghost_dofs=0,
        n_exclusive_ghost_dofs=0,
        n_free_global_dofs=sum(global_values),
        free_global_dof_rank_begin=V * U,
        owned_global_dof_begin=0,
        owned_global_dof_end=n_total_dofs,
        rank_to_global_map=jnp.arange(n_total_dofs),
    )

    # Convert element batch information into something ameniable to JAX transforms like JIT
    ebc = batch_to_collection(
        vertices_vd=vertices_vd,
        element_batches=element_batches,
        dof_enumeration=dof_enumeration,
    )
    # print(ebc)

    assert (
        np.array(ebc.U) == ebc.U[0]
    ).all(), """The number of DoFs per a point (U) must be the same across all batches.
    To relax this constraint much of the infrastructure code in fea.py would have to be adapted to
    support varying number of DoFs per a batch.
    """

    # Structures for mapping between cell-level arrays and global arrays
    assembly_map_b = [
        mesh_to_sparse_assembly_map(n_vertices=V, cells=b.connectivity_en)
        for b in element_batches
    ]

    # Compute the anticipated number of non-zeros for the assembled Jacobian, which
    # is only needed for solvers that actually form the Jacobian in memory.
    # NOTE: we need a concrete value to specialize for JIT of other functions
    jacobian_nnz = int(
        _calculate_jacobian_unique_nnz(ebc=ebc)
    )  # n_vertices=V, ebc=ebc))

    constraint_system, f_ext = convert_boundary_conditions(
        boundary_conditions=boundary_conditions,
        vertices_vd=vertices_vd,
        dof_enumeration=dof_enumeration,
        n_solution_components=ebc.U[0],
        global_values=global_values,
        multipoint_constraints=multipoint_constraints,
    )

    contact_connectivity_en = None
    if contact_batch_index is not None:
        contact_connectivity_en = np.asarray(
            element_batches[contact_batch_index].connectivity_en
        ).copy()

    return PreprocessedBVP(
        ebc=ebc,
        assembly_map_b=assembly_map_b,
        constraint_system=constraint_system,
        jacobian_nnz=jacobian_nnz,
        element_residual_func=element_residual_func,
        f_ext=f_ext,
        element_batches=element_batches,
        dof_enumeration=dof_enumeration,
        n_vertices=V,
        base_batch_count=base_batch_count,
        contact_batch_index=contact_batch_index,
        contact_connectivity_en=contact_connectivity_en,
    )

def preprocess_bvp_update(
    previous: PreprocessedBVP,
    vertices_vd,
    element_batches,
    boundary_conditions=None,
    multipoint_constraints=None,
    global_values=None,
    contact_batch_generator=None,
    u_0_g=None,
):
    if boundary_conditions is None:
        boundary_conditions = []
    if multipoint_constraints is None:
        multipoint_constraints = []
    if global_values is None:
        global_values = []

    if vertices_vd.ndim == 1:
        vertices_vd = np.expand_dims(vertices_vd, axis=1)

    V = vertices_vd.shape[0]
    if V != previous.n_vertices:
        raise ValueError("Dynamic BVP preprocess cannot change the number of vertices.")

    element_batches, base_batch_count, contact_batch_index = _append_contact_batches(
        element_batches, contact_batch_generator, u_0_g
    )
    if base_batch_count != previous.base_batch_count:
        raise ValueError("Dynamic BVP preprocess cannot change the number of base batches.")
    if contact_batch_index != previous.contact_batch_index:
        raise ValueError("Dynamic BVP preprocess cannot add/remove the contact batch.")

    _assert_same_batch_layout(previous, element_batches)

    ebc = batch_to_collection(
        vertices_vd=vertices_vd,
        element_batches=element_batches,
        dof_enumeration=previous.dof_enumeration,
    )

    contact_connectivity_en = None
    contact_topology_changed = False

    if previous.contact_batch_index is not None:
        i = previous.contact_batch_index
        contact_connectivity_en = np.asarray(
            element_batches[i].connectivity_en
        ).copy()
        contact_topology_changed = (
            previous.contact_connectivity_en is None
            or not np.array_equal(
                contact_connectivity_en,
                previous.contact_connectivity_en,
            )
        )
    assembly_map_b = list(previous.assembly_map_b)
    if previous.contact_batch_index is not None and contact_topology_changed:
        i = previous.contact_batch_index
        assembly_map_b[i] = mesh_to_sparse_assembly_map(
            n_vertices=V,
            cells=element_batches[i].connectivity_en,
        )

    jacobian_nnz = (
        int(_calculate_jacobian_unique_nnz(ebc=ebc))
        if contact_topology_changed
        else previous.jacobian_nnz
    )

    constraint_system, f_ext = convert_boundary_conditions(
        boundary_conditions=boundary_conditions,
        vertices_vd=vertices_vd,
        dof_enumeration=previous.dof_enumeration,
        n_solution_components=ebc.U[0],
        global_values=global_values,
        multipoint_constraints=multipoint_constraints,
    )

    return PreprocessedBVP(
        **{
            **previous.__dict__,
            "ebc": ebc,
            "assembly_map_b": assembly_map_b,
            "constraint_system": constraint_system,
            "jacobian_nnz": jacobian_nnz,
            "f_ext": f_ext,
            "element_batches": element_batches,
            "contact_connectivity_en": contact_connectivity_en,
        }
    )

def preprocess_bvp(*args, **kwargs):
    preprocessed = preprocess_bvp_initial(*args, **kwargs)
    return (
        preprocessed.ebc,
        preprocessed.assembly_map_b,
        preprocessed.constraint_system,
        preprocessed.jacobian_nnz,
        preprocessed.element_residual_func,
        preprocessed.f_ext,
    )

def solve_preprocessed_bvp(
    preprocessed: PreprocessedBVP,
    vertices_vd,
    u_0_g=None,
    solver_options: SolverOptions = SolverOptions(),
    plot_convergence: bool = False,
    profile_memory: bool = False,
    element_diagnostic_outputs: Callable | None = None,
    debug_info: DebugInfo | None = None,
    time_step: int = 0,
):
    debug_info = NULL_DEBUG_INFO if debug_info is None else debug_info

    ebc = preprocessed.ebc
    assembly_map_b = preprocessed.assembly_map_b
    constraint_system = preprocessed.constraint_system
    jacobian_nnz = preprocessed.jacobian_nnz
    element_residual_func = preprocessed.element_residual_func
    f_ext = preprocessed.f_ext
    element_batches = list(preprocessed.element_batches)

    # move the existing solve_bvp body from after preprocess_bvp(...) down here
    # n_total_dofs = vertices_vd.shape[0] * ebc.U[0] + sum(global_values)
    n_total_dofs = preprocessed.dof_enumeration.n_owned_dofs

    # If an initial guess was not provided, then use zeros
    if u_0_g is None:
        u_0_g = jnp.zeros(shape=(n_total_dofs,))
    else:
        assert u_0_g.shape == (n_total_dofs,)

    # inner_solve = solve_nonlinear_step
    # if ebc.is_homogeneous:
    #     print("Batches are homogeneous, using JIT compilation for solve_linear_step")
    inner_solve = jax.jit(
        solve_nonlinear_step,
        # donate_argnames="internal_state_beqi",
        static_argnames=["solver_options", "jacobian_nnz"],
    )

    # capture memory usage before
    if profile_memory:
        start_memory_profile("solve_linear_step")

    u, internal_state_beqi, residual, relative_error, info = inner_solve(
        element_residual_func=element_residual_func,
        ebc=ebc,
        assembly_map_b=assembly_map_b,
        jacobian_nnz=jacobian_nnz,
        u_0_g=u_0_g,
        constraints=constraint_system,
        solver_options=solver_options,
        f_ext=f_ext,
        element_diagnostic_outputs=element_diagnostic_outputs,
        debug_info = debug_info,
        time_step = time_step,
    )

    # Update internal state variables for the element batches
    # TODO need to update
    # for i, b in enumerate(element_batches):
    # #    b.internal_state = internal_state_beqi[i]
    #    b = b.replace(internal_state=internal_state_beqi[i])

    # What Chennie did for last summer, it worked but not well tested
    for i in range(len(element_batches)):
        element_batches[i] = element_batches[i].replace(
            internal_state=internal_state_beqi[i]
        )

    # capture memory usage after and analyze
    if profile_memory:
        u.block_until_ready()
        stop_memory_profile("solve_linear_step")

    if info.cumulative_linear_iterations > 0:
        print(
            f"Cumulative # of linear solver iterations: {info.cumulative_linear_iterations}"
        )
        if plot_convergence:
            plot_solver_info(opts=solver_options, info=info)

    return (u, residual, element_batches)


def solve_bvp(
    vertices_vd: np.ndarray[Any, np.dtype[np.floating[Any]]],
    element_batches: list[ElementBatch],
    element_residual_func: jax.tree_util.Partial,
    boundary_conditions: List[DirichletBC | NeumannBC | PeriodicBC] | None = None,
    multipoint_constraints: List[MultiPointConstraint] | None = None,
    global_values: List[int] | None = None,
    u_0_g: jnp.ndarray | None = None,
    solver_options: SolverOptions = SolverOptions(),
    plot_convergence: bool = False,
    profile_memory: bool = False,
    contact_batch_generator: Callable | None = None,
    element_diagnostic_outputs: Callable | None = None,
    debug_info: DebugInfo | None = None,
    time_step: int = 0,
) -> tuple[jnp.ndarray, jnp.ndarray, list[ElementBatch]]:
    """
    Solve a boundary value problem for static linear elasticity.

    Parameters
    ----------
    vertices_vd          : vertices needed for all cells on the rank, ndarray[float, (V, D)]
    element_batches      : batch of elements for this rank
    element_residual_func: residual function emerging from weak form of governing equations
    dirichlet_bcs        : Dirichlet boundary conditions, list[DirichletConstraint]
    multipoint_constraints : Linear constraints between degrees of freedom, list[MultiPointConstraint]
    global_values        : Length of list indicates number of global solution vector-values that will
                           added to the global system (e.g. for periodic BCs). Each entry in the list
                           indicates the number of components for each vector-value.
    u_0_g                : initial guess for the solution, ndarray[float, (V * D)] or None (default, zeros will be used)
    solver_options       : options for the linear/nonlinear solvers
    plot_convergence     : indicates if the convergence history for the linear solver should be
                           plotted via matplotlib as a figure
    profile_memory       : indicates if GPU memory usage should be profiled, which will create *.prof
                           files in the current directory

    Returns
    -------
    u               : solution (displacement), ndarray[float, (V * D)]
    R               : residual vector evaluated at the solution, ndarray[float, (V * D)]
    element_batches : element batches with updated internal state variables
    """
    if boundary_conditions is None:
        boundary_conditions = []
    if multipoint_constraints is None:
        multipoint_constraints = []
    if global_values is None:
        global_values = []

    debug_info = NULL_DEBUG_INFO if debug_info is None else debug_info

    preprocessed = preprocess_bvp_initial(
        vertices_vd=vertices_vd,
        element_batches=element_batches,
        element_residual_func=element_residual_func,
        boundary_conditions=boundary_conditions,
        multipoint_constraints=multipoint_constraints,
        global_values=global_values,
        contact_batch_generator=contact_batch_generator,
        u_0_g=u_0_g,
    )

    u, residual, solved_element_batches = solve_preprocessed_bvp(
        preprocessed=preprocessed,
        vertices_vd=vertices_vd,
        u_0_g=u_0_g,
        solver_options=solver_options,
        plot_convergence=plot_convergence,
        profile_memory=profile_memory,
        element_diagnostic_outputs=element_diagnostic_outputs,
        debug_info=debug_info,
        time_step=time_step,
    )

    for i in range(len(element_batches)):
        element_batches[i] = solved_element_batches[i]

    return u, residual, element_batches
