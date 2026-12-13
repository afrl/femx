"""
Differentiable forward model of the uniaxial-strain damage benchmark on an IGFEM RVE.

build_problem() does the setup once (mesh, boundary conditions, element batches, constraint system)
and returns a function forward(theta). forward runs all load steps and returns the global s11 after
every step. theta holds the values of the material parameters you chose by name from PARAMS, so JAX
can differentiate s11 with respect to them. Example:

    forward, theta0 = build_problem(num_fib=1, t_total=500, param_names=["E_m", "sigmay_t"])
    s11 = forward(theta0)                        # shape (500,)
    ds11_dtheta = jax.jacrev(forward)(theta0)    # shape (500, 2)
"""
import numpy as np
import pyvista as pv
import jax
import jax.numpy as jnp

from .basis_quadrature import get_quadrature
from .boundary_conditions import DirichletBC
from .element_batch import ElementBatch
from .fea import preprocess_bvp, _bc_time_series, calculate_element_averaged_state
from .implicit_differentiation import solve_nonlinear_quasi_step_autodiff_vjp
from .sparse_linear_solve import SolverOptions, LinearSolverType
from .post_process import calculate_global_stress
from .utils import get_element_areas
from .linear_elasticity_dmg import linear_elasticity_residual, damage_elastic_isotropic_vmap, elastic_orthotropic
from .linear_elasticity_dmg_resolved import damage_elastic_isotropic_resolved_vmap, N_ISV_RESOLVED
from .linear_elasticity_dmg_smooth import damage_elastic_isotropic_smooth_vmap, N_ISV_SMOOTH
from .igfem_mesh import sort_cells_by_material, igfem_element_type


# Neat 5220 Epoxy
MATRIX_PARAMS = jnp.array([
    3900,   # 0  E         MPa
    0.39,   # 1  nu
    0.95,   # 2  P1, A
    2.0,    # 3  P2, B
    10.0,   # 4  mu_visc
    0.35,   # 5  eps_c
    0.04,   # 6  eps_t
    79,     # 7  sigmay_c  MPa
    62,     # 8  sigmay_t  MPa
    2e4,    # 9  H_ro, a
    12,     # 10 n_ro, b
], dtype=jnp.float64)

# IM7 Fiber
FIBER_PARAMS = jnp.array([
    233e3,  # 0  E_xx      MPa
    23.1e3, # 1  E_yy      MPa
    0.2,    # 2  nu_xy
    8.96e3, # 3  G_xy      MPa
    8.27e3, # 4  G_yz      MPa
], dtype=jnp.float64)

NOMINAL = {"matrix": MATRIX_PARAMS, "fiber": FIBER_PARAMS}

# Parameters that can go into theta: name -> (material, position in that material's parameter vector above)
PARAMS = {
    "E_m":      ("matrix", 0),
    "nu_m":     ("matrix", 1),
    "P1":       ("matrix", 2),
    "P2":       ("matrix", 3),
    "mu_visc":  ("matrix", 4),
    "eps_c":    ("matrix", 5),
    "eps_t":    ("matrix", 6),
    "sigmay_c": ("matrix", 7),
    "sigmay_t": ("matrix", 8),
    "H_ro":     ("matrix", 9),
    "n_ro":     ("matrix", 10),
    "E_xx_f":   ("fiber", 0),
}


def build_problem(num_fib, t_total, param_names, strain_max=0.012, solver_options=None, resolved=False,
                  return_damage=False, field_param=None, mesh_file=None, smooth_alpha=None):
    """
    Set up the uniaxial-strain damage benchmark once and return a jitted forward(theta).

    num_fib       : number of fibers; the mesh is tests/meshes/IGFEM_{num_fib}fib.vtk unless mesh_file is given
                    (a relative path is read from the current directory, normally the repo root)
    t_total       : number of load steps
    param_names   : names from PARAMS; theta holds their values in this order
    strain_max    : applied strain at the last load step
    resolved      : True uses the event-resolved matrix model (linear_elasticity_dmg_resolved),
                    False the standard update (damage_elastic_isotropic_vmap)
    return_damage : forward returns (s11, damage), where damage is the matrix damage of every matrix element
                    after every step (averaged over its quadrature points), shape (t_total, n_matrix_elements)
    field_param   : a name from PARAMS; forward then takes (theta, field), and field multiplies that
                    parameter separately at every quadrature point of its material
    smooth_alpha  : a number alpha > 0 uses the smoothing matrix model (linear_elasticity_dmg_smooth), whose
                    initiation switches are sigmoids of relative width alpha. None (default) does not.
                    Cannot be combined with resolved=True.

    Returns
        default            : forward, theta_nominal
        return_damage=True : forward, theta_nominal, matrix_element_areas
        field_param given  : forward, theta_nominal, field_size (number of entries forward expects in field).
                             With return_damage=True as well, forward still returns (s11, damage), but
                             matrix_element_areas is not returned.

    forward(theta) returns the global s11 after every load step, shape (t_total,).
    theta_nominal holds the nominal values (NOMINAL) of param_names.
    """
    if solver_options is None:
        # A dense direct solve is fast for the small 1-fiber mesh
        solver_options = SolverOptions(linear_solve_type=LinearSolverType.DENSE_INVERSE_JNP)
    if mesh_file is None:
        mesh_file = f"tests/meshes/IGFEM_{num_fib}fib.vtk"

    # The loading runs from time 0 to 10. The matrix model stores dt in its internal state and uses it
    # in the viscous damage update (mu_visc).
    dt = 10 / t_total

    if resolved and smooth_alpha is not None:
        raise ValueError("Choose either resolved=True or smooth_alpha, not both.")
    if resolved:
        matrix_model = damage_elastic_isotropic_resolved_vmap
        n_isv_matrix = N_ISV_RESOLVED
    elif smooth_alpha is not None:
        matrix_model = damage_elastic_isotropic_smooth_vmap
        n_isv_matrix = N_ISV_SMOOTH
    else:
        matrix_model = damage_elastic_isotropic_vmap
        n_isv_matrix = 11

    # ---------------------------------------------------------------- mesh
    mesh = pv.read(mesh_file)
    points = np.array(mesh.points, dtype=np.float64)[:, 0:2]
    n_total_dofs = 2 * points.shape[0]

    # ---------------------------------------------------------------- boundary conditions
    dirichlet_bcs = uniaxial_strain_bcs(points, strain_max, t_total)

    # ---------------------------------------------------------------- element batches
    # One batch per (material, cell shape) in the mesh, e.g. matrix tri, matrix quad, fiber tri, ...
    element_batches = []
    batch_material = []     # "matrix" or "fiber" for each batch
    for material, cells_by_shape in sort_cells_by_material(mesh).items():
        for shape, (connectivity_en, _) in cells_by_shape.items():
            fe_type = igfem_element_type(shape)
            E = connectivity_en.shape[0]                        # number of elements
            Q = get_quadrature(fe_type=fe_type)[0].shape[0]     # quadrature points per element
            M = NOMINAL[material].shape[0]                      # material parameters

            if material == "matrix":
                constitutive_model = matrix_model
                # e11, e22, e12, s11, s22, s12, D, Y, tau0, vM0, dt
                # (the event-resolved model stores 6 more: the previous strain and stress;
                #  the smoothing model keeps weighted sums in the tau0 and vM0 slots and stores 3 more:
                #  the two record fractions and alpha)
                internal_state = jnp.zeros((E, Q, n_isv_matrix))
                internal_state = internal_state.at[:, :, 10].set(dt)
                if smooth_alpha is not None:
                    internal_state = internal_state.at[:, :, 13].set(smooth_alpha)
            else:
                constitutive_model = elastic_orthotropic
                # e11, e22, e12, s11, s22, s12, D
                internal_state = jnp.zeros((E, Q, 7))

            element_batches.append(ElementBatch(
                fe_type=fe_type,
                connectivity_en=connectivity_en,
                constitutive_model=constitutive_model,
                material_params=jnp.broadcast_to(NOMINAL[material], (E, Q, M)),
                internal_state=internal_state,
                n_dofs_per_basis=2,
            ))
            batch_material.append(material)

    # ---------------------------------------------------------------- preprocessing (done once)
    (
        ebc,
        assembly_map_b,
        constraint_system,
        jacobian_nnz,
        element_residual_func,
        f_ext,
    ) = preprocess_bvp(
        element_residual_func=linear_elasticity_residual,
        vertices_vd=points,
        element_batches=element_batches,
        boundary_conditions=dirichlet_bcs,
    )
    # Prescribed displacements (g) and external loads, one row per load step
    g_history, loads_history = _bc_time_series(constraint_system, f_ext)

    theta_nominal = jnp.array([NOMINAL[PARAMS[name][0]][PARAMS[name][1]] for name in param_names])

    if field_param is not None:
        field_material = PARAMS[field_param][0]
        field_size = 0
        for batch, material in zip(element_batches, batch_material):
            if material == field_material:
                E, Q, M = batch.material_params.shape
                field_size += E * Q

    # ---------------------------------------------------------------- material parameters from theta
    def material_params_from_theta(theta, field):
        """
        The material parameters of every quadrature point, in the flat layout of ebc.material_params:
        each batch's (E, Q, M) array raveled, batches one after another.
        """
        # Each material's parameter vector, with the values from theta put in
        params = {"matrix": MATRIX_PARAMS, "fiber": FIBER_PARAMS}
        for k, name in enumerate(param_names):
            material, position = PARAMS[name]
            params[material] = params[material].at[position].set(theta[k])

        flat_params = []
        field_start = 0     # where the current batch's entries begin in field
        for batch, material in zip(element_batches, batch_material):
            E, Q, M = batch.material_params.shape
            params_eqm = jnp.broadcast_to(params[material], (E, Q, M))

            if field is not None and material == field_material:
                field_eq = field[field_start : field_start + E * Q].reshape(E, Q)
                position = PARAMS[field_param][1]
                params_eqm = params_eqm.at[:, :, position].multiply(field_eq)
                field_start += E * Q

            flat_params.append(params_eqm.ravel())
        return jnp.concatenate(flat_params)

    # ---------------------------------------------------------------- forward model
    def forward(theta, field=None):
        ebc_initial = ebc.replace(material_params=material_params_from_theta(theta, field))
        u_initial = jnp.zeros(n_total_dofs)

        # One load step. lax.scan carries (u, ebc) from step to step; ebc holds the internal state.
        # (lax.scan instead of a Python loop: one compiled step, and reverse-mode AD works through it.)
        def load_step(carry, bc_values):
            u_previous, ebc_current = carry
            g, loads = bc_values
            u, new_internal_state_beqi, _, _, _ = solve_nonlinear_quasi_step_autodiff_vjp(
                element_residual_func=element_residual_func,
                ebc=ebc_current,
                assembly_map_b=assembly_map_b,
                jacobian_nnz=jacobian_nnz,
                u_0_g=u_previous,
                constraints=constraint_system.replace(g=g),
                solver_options=solver_options,
                f_ext=f_ext.replace(loads=loads),
            )
            # Store the updated internal state for the next step (same flat layout as material_params)
            ebc_next = ebc_current.replace(
                internal_state=jnp.hstack([isv.ravel() for isv in new_internal_state_beqi]))
            # Per batch: (strain 3, stress 3, damage 1) of every element, averaged over quadrature points
            element_state = calculate_element_averaged_state(new_internal_state_beqi)
            return (u, ebc_next), element_state

        _, element_state_history = jax.lax.scan(
            load_step, (u_initial, ebc_initial), (g_history, loads_history))
        # element_state_history: one array per batch, shape (t_total, E, 7)

        s11_global, _, _ = calculate_global_stress(element_state_history, element_batches, points)
        if not return_damage:
            return s11_global

        matrix_damage = []
        for history, material in zip(element_state_history, batch_material):
            if material == "matrix":
                matrix_damage.append(history[:, :, 6])
        return s11_global, jnp.concatenate(matrix_damage, axis=1)

    print(f"# DoFs = {n_total_dofs}, t_total = {t_total}, params = {list(param_names)}, resolved = {resolved}, smooth_alpha = {smooth_alpha}, "
          f"field = {field_param}")

    forward = jax.jit(forward)
    if field_param is not None:
        return forward, theta_nominal, field_size
    if return_damage:
        matrix_element_areas = []
        for batch, material in zip(element_batches, batch_material):
            if material == "matrix":
                matrix_element_areas.append(np.asarray(get_element_areas(batch.connectivity_en, points, batch.fe_type)))
        return forward, theta_nominal, np.concatenate(matrix_element_areas)
    return forward, theta_nominal


def uniaxial_strain_bcs(points, strain_max, t_total):
    """
    Dirichlet BCs for uniaxial strain: x and y fixed on the left and right edges, except that the right
    edge moves in x by strain_max * length * step / t_total at every load step.
    """
    x = points[:, 0]
    length = np.max(x) - np.min(x)
    left_nodes = np.where(x == np.min(x))[0]
    right_nodes = np.where(x == np.max(x))[0]

    steps = jnp.arange(1, t_total + 1, dtype=jnp.float64)
    right_dx = strain_max * length / t_total * steps    # x displacement of the right edge at every step

    dirichlet_bcs = []
    for component in (0, 1):    # 0 = x, 1 = y
        for node in np.concatenate((left_nodes, right_nodes)):
            if component == 0 and node in right_nodes:
                value = right_dx
            else:
                value = 0.0
            dirichlet_bcs.append(DirichletBC(index=node, component=component, value=value))
    return dirichlet_bcs
