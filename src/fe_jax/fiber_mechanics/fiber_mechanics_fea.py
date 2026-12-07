from .vtms_structs import *
from .vtk_exporter import *
from ..postprocess import write_fabric_mold_contact
from ..postprocess import write_simulation_log
from ..paths import get_output
from ..fea import *
from ..contact import *
from ..linear_elasticity import *
from ..profiling import profile_segment, StandardSegment
from typing import List, Literal, Callable
from copy import deepcopy

@dataclass
class VTMSFiberMaterial:
    id: int
    E: float
    A: float
    nu: float = 0.3
    G: float | None = None
    Iy: float | None = None
    Iz: float | None = None
    J: float | None = None

    def __post_init__(self):
        if self.G is None:
            self.G = 0.5 * self.E / (1.0 + self.nu)
        if self.Iy is None or self.Iz is None:
            r2 = self.A / np.pi
            I_circ = 0.25 * np.pi * (r2 ** 2)
            if self.Iy is None:
                self.Iy = float(I_circ)
            if self.Iz is None:
                self.Iz = float(I_circ)
        if self.J is None:
            self.J = float(self.Iy + self.Iz)

    def to_element_params(self, element_type: str = "truss") -> jnp.ndarray:
        if element_type == "beam":
            return jnp.array([self.E, self.G, self.A, self.Iy, self.Iz, self.J])
        elif element_type == "truss":
            return jnp.array([self.E, self.A])
        raise ValueError(f"Unsupported element_type '{element_type}'. Expected 'truss' or 'beam'.")

@dataclass
class RigidMold:
    points: np.ndarray
    connections: np.ndarray
    point_ids: np.ndarray | None = None
    point_diameter: float = 0.0 # "cloud" diameter around the points for identifying contact, 0 indicates the points are surface points. 
    material_id: int = 1


def solve_fiber_mechanics_bvp(
    fabric: VTMSFabric,
    materials: list[VTMSFiberMaterial],
    boundary_conditions: list[DirichletBC | NeumannBC | PeriodicBC] | list[list[DirichletBC | NeumannBC| PeriodicBC]],
    solver_options: SolverOptions,
    pseudotime_iters: int = 1,
    plot_convergence: bool = False,
    blow_up_threshold: float = jnp.inf,
    filename_base: str | None = None,
    write_wireframe: bool = False,
    rigid_mold: RigidMold | None = None,
    pre_strain: float | list | None = None,
    contact_options: ContactParams | None = None,
    debug_info: DebugInfo | None = None,
    profile_memory: bool = False,
    strain_measure: StrainMeasure | str = StrainMeasure.GREEN_LAGRANGE,
    element_type: Literal["truss", "beam"] = "truss",
    step_callback: Callable[[int, np.ndarray, np.ndarray, list], None] | None = None,
):
    if debug_info is None:
        debug_info = NULL_DEBUG_INFO
    else:
        populate_debug_attributes(
            debug_info=debug_info,
            fabric=fabric,
            solver_options=solver_options,
            contact_options=contact_options,
            strain_measure=strain_measure,
        )

    with profile_segment(StandardSegment.IO_SETUP):
        fe_type = FiniteElementType(
            cell_type=CellType.interval,
            family=ElementFamily.P,
            basis_degree=1,
            lagrange_variant=LagrangeVariant.equispaced,
            quadrature_type=QuadratureType.default,
            quadrature_degree=2,
        )

        n_dofs_per_basis = 6 if element_type == "beam" else fabric.points.shape[1]
        constitutive_model = elastic_beam if element_type == "beam" else elastic_truss
        element_residual_func = linear_beam_residual if element_type == "beam" else linear_truss_residual

        print(f"fabric.get_n_elements(): {fabric.get_n_elements()}")
        connectivity_en = np.zeros((fabric.get_n_elements(), 2), dtype=np.uint64)
        element_index = 0
        for i in range(fabric.fiber_offsets.shape[0] - 1):
            for j in range(fabric.fiber_offsets[i + 1] - fabric.fiber_offsets[i] - 1):
                connectivity_en[element_index] = [
                    fabric.fiber_offsets[i] + j,
                    fabric.fiber_offsets[i] + j + 1,
                ]
                element_index += 1

        n_mat_params = 6 if element_type == "beam" else 2
        material_params = np.zeros((connectivity_en.shape[0], n_mat_params), dtype=np.float64)
        element_index = 0
        for b_i in range(fabric.get_n_bundles()):
            mat = materials[fabric.get_material_id(b_i)]
            params = mat.to_element_params(element_type)
            for f_i in range(fabric.get_n_fibers_in_bundle(b_i)):
                for e_i in range(fabric.get_fiber_n_elements(b_i, f_i)):
                    material_params[element_index] = params
                    element_index += 1
                
        internal_state = jnp.zeros((
            connectivity_en.shape[0],
            get_quadrature(fe_type=fe_type)[0].shape[0],
            14 if element_type == "beam" else 2,
        ))
        if pre_strain is not None:
            if isinstance(pre_strain, (int, float, np.number)):
                pre_strain = [float(pre_strain)] * pseudotime_iters
            elif isinstance(pre_strain, (list, tuple, np.ndarray, jnp.ndarray)):
                if hasattr(pre_strain, "ndim") and pre_strain.ndim == 0:
                    pre_strain = [float(pre_strain)] * pseudotime_iters
                elif len(pre_strain) != pseudotime_iters:
                    raise ValueError(
                        f"Length of pre_strain ({len(pre_strain)}) must match "
                        f"pseudotime_iters ({pseudotime_iters})."
                    )
                else:
                    pre_strain = list(pre_strain)
            else:
                raise TypeError(
                    f"pre_strain must be a scalar (int/float) or a sequence of length {pseudotime_iters}, "
                    f"got unexpected type '{type(pre_strain).__name__}'."
                )
        element_batches = [
            ElementBatch(
                fe_type            = fe_type,
                n_dofs_per_basis   = n_dofs_per_basis,
                connectivity_en    = connectivity_en,
                constitutive_model = constitutive_model,
                material_params    = jnp.array(material_params),
                internal_state     = jnp.array(internal_state),
                strain_measure     = strain_measure,
            )
        ]

        point_fiber_ids = np.concatenate(
            [
                np.full((fabric.fiber_offsets[i + 1] - fabric.fiber_offsets[i],), i)
                for i in range(fabric.fiber_offsets.shape[0] - 1)
            ]
        )
        point_diameters = []
        global_fiber_i = 0
        for b_i in range(fabric.get_n_bundles()):
            for _ in range(fabric.get_n_fibers_in_bundle(b_i)):
                n_points = fabric.fiber_offsets[global_fiber_i + 1] - fabric.fiber_offsets[global_fiber_i]
                point_diameters.append(np.full((n_points,), fabric.get_diameter(b_i)))
                global_fiber_i += 1
        point_diameters = np.concatenate(point_diameters)

        if rigid_mold is not None:
            point_diameters = np.concatenate([point_diameters, np.full((rigid_mold.points.shape[0],),rigid_mold.point_diameter)])


            point_fiber_ids = np.concatenate([point_fiber_ids,rigid_mold.point_ids])
            mold_params = mold_mat.to_element_params(element_type)
            mat_by_id = {m.id: m for m in materials}                                                                                                                                                                           
          
            if rigid_mold.material_id not in mat_by_id:
                # If only one material was provided, explicitly reuse it, otherwise fail loudly
                if len(materials) == 1:
                    mold_mat = materials[0]
                else:
                    raise ValueError(
                        f"RigidMold material_id {rigid_mold.material_id} not found in materials: "
                        f"{list(mat_by_id.keys())}"
                    )
            else:
                mold_mat = mat_by_id[rigid_mold.material_id]
            mold_internal_state = jnp.zeros((
                rigid_mold.connections.shape[0],
                get_quadrature(fe_type=fe_type)[0].shape[0],
                14 if element_type == "beam" else 2,
            ))
            element_batches += [
                ElementBatch(
                    fe_type=fe_type,
                    n_dofs_per_basis=n_dofs_per_basis,
                    connectivity_en=rigid_mold.connections + fabric.points.shape[0],
                    constitutive_model=constitutive_model,
                    material_params=jnp.tile(mold_params, (rigid_mold.connections.shape[0], 1)),
                    internal_state=mold_internal_state,
                    strain_measure=strain_measure,
                )
            ]

        def assemble_vertices_vd(fabric, rigid_mold):
            fabric_n = fabric.points.shape[0]
            if rigid_mold is None:
                return fabric.points.copy(), fabric_n, None
            mold_n = rigid_mold.points.shape[0]
            vertices_vd = np.vstack([fabric.points.copy(), rigid_mold.points.copy()])
            return vertices_vd, fabric_n, slice(fabric_n, fabric_n + mold_n)
        vertices_vd, fabric_n, mold_slice = assemble_vertices_vd(fabric,rigid_mold)

        if contact_options is not None:
            contact_backend = resolve_contact_backend(
                contact_options.contact_backend,
                auto_uses_newton_warp=False,
            )
            fixed_capacity_backend = contact_backend in (
                ContactBackend.NEWTON_WARP,
                ContactBackend.CUPYX_KDTREE,
                # ContactBackend.JAX_HASH,
                # ContactBackend.JZTREE,
            )
            contact_output_params = {
                'self_adjacency_block': contact_options.self_adjacency_block,
                'contact_search_radius': contact_options.contact_search_alpha,
                'point_diameters': point_diameters,
                'surface_contact_alpha': contact_options.contact_search_alpha,
            }
            contact_pair_generator = create_contact_element_generator(
                contact_options=contact_options,
                vertices_vd=lambda: vertices_vd,
                point_diameters=point_diameters,
                point_fiber_ids=point_fiber_ids,
                contact_fe_type=fe_type,
                n_dofs_per_basis=n_dofs_per_basis,
                max_material_E=float(max(mat.E for mat in materials)),
                max_material_A=float(max(mat.A for mat in materials)),
            )
        else:
            fixed_capacity_backend = False
            contact_output_params = None
            contact_pair_generator = None

    reference_frame_log = {
        "scheme": "updated_reference_per_pseudotime_step",
        "step_unknown": "incremental displacement from current reference vertices",
        "accumulated_displacement": "total displacement from input geometry",
        "current_vertices": "reference geometry for the next pseudo-time step",
        "neumann_bc_values": "total load values for each pseudo-time step",
        "dirichlet_bc_values": "relative to current reference vertices",
    }
    internal_state_schema = {
        "elastic_truss": {
            "shape": "(n_elements, n_quadrature_points, 2)",
            "slots": {
                "0": "eps_pre",
                "1": "accumulated axial strain carried between pseudo-time steps",
            },
        },
        "elastic_beam": {
            "shape": "(n_elements, n_quadrature_points, 14)",
            "slots": {
                "0": "eps_pre",
                "1": "accumulated axial strain carried between pseudo-time steps",
                "2..13": "accumulated local internal force vector (12 DOFs)",
            },
        },
    }

    if filename_base is not None:
        write_simulation_log(
            get_output(filename=f"{filename_base}_run.json"),
            fabric=fabric,
            materials=materials,
            boundary_conditions=boundary_conditions,
            solver_options=solver_options,
            pseudotime_iters=pseudotime_iters,
            plot_convergence=plot_convergence,
            blow_up_threshold=blow_up_threshold,
            rigid_mold=rigid_mold,
            pre_strain=pre_strain,
            contact_options=contact_options,
            reference_frame=reference_frame_log,
            internal_state_schema=internal_state_schema,
        )

        write_vtk(fabric,get_output(filename=f"{filename_base}_0.vtk"))
        if write_wireframe:
            write_fabric_mold_contact(
                fabric = fabric,
                mold = rigid_mold,
                filename = get_output(filename = f"{filename_base}_wireframe_0.vtk"),
                contact_params = contact_output_params,
            )

    # Normalize boundary_conditions to a per-step schedule.
    # Static input: [bc1, bc2, ...] -> [[bc1, bc2, ...], ..., [bc1, bc2, ...]]
    # Dynamic input: [[...], [...], ...] stays as-is.
    if len(boundary_conditions) == 0:
        boundary_conditions = [[] for _ in range(pseudotime_iters)]
    elif isinstance(boundary_conditions[0], (DirichletBC, NeumannBC, PeriodicBC)):
        boundary_conditions = [
            list(boundary_conditions) for _ in range(pseudotime_iters)
        ]
    else:
        if len(boundary_conditions) != pseudotime_iters:
            raise ValueError(
                "If boundary_conditions is already a per-step schedule, it must have "
                f"exactly pseudotime_iters={pseudotime_iters} entries."
            )

    u_total = np.zeros((vertices_vd.shape[0], n_dofs_per_basis), dtype=np.float64)
    preprocessed_bvp = None
    for i in range(pseudotime_iters):
        print(f"\n \n   pseudo-timestep i = {i+1}\n \n")

        debug_info.begin_stage(
            time_step=i,
            nonlinear_solve=0,
            linear_solve=0,
            current_stage=DebugOutputStage.TIME_STEP,
        )

        if pre_strain is not None:
            fiber_batch = element_batches[0]
            updated_is = fiber_batch.internal_state.at[..., 0].set(pre_strain[i])
            element_batches[0] = fiber_batch.replace(internal_state=updated_is)

        if fixed_capacity_backend:
            if preprocessed_bvp is None:
                with profile_segment(StandardSegment.CONTACT_SEARCH, step_index=i):
                    preprocessed_bvp = preprocess_bvp_initial(
                        element_residual_func=element_residual_func,
                        vertices_vd=vertices_vd,
                        u_0_g=None,
                        element_batches=element_batches,
                        boundary_conditions=boundary_conditions[i],
                        contact_batch_generator=contact_pair_generator,
                    )
            else:
                with profile_segment(StandardSegment.CONTACT_SEARCH, step_index=i):
                    preprocessed_bvp = preprocess_bvp_update(
                        previous=preprocessed_bvp,
                        vertices_vd=vertices_vd,
                        element_batches=element_batches,
                        boundary_conditions=boundary_conditions[i],
                        contact_batch_generator=contact_pair_generator,
                        u_0_g=None,
                    )

            with profile_segment(StandardSegment.NONLINEAR_SOLVE, step_index=i):
                du_truss, residual_truss, element_batches_truss = solve_preprocessed_bvp(
                    preprocessed=preprocessed_bvp,
                    vertices_vd=vertices_vd,
                    u_0_g=None,
                    solver_options=solver_options,
                    plot_convergence=plot_convergence,
                    profile_memory=profile_memory,
                    element_diagnostic_outputs=None,
                    debug_info=debug_info,
                    time_step=i,
                )
        else:
            with profile_segment(StandardSegment.NONLINEAR_SOLVE, step_index=i):
                du_truss, residual_truss, element_batches_truss = solve_bvp(
                    element_residual_func=element_residual_func,
                    vertices_vd=vertices_vd,
                    # u_0_g=None if i==0 else u_truss,
                    u_0_g = None,
                    element_batches=element_batches,
                    boundary_conditions=boundary_conditions[i],
                    solver_options=solver_options,
                    plot_convergence=plot_convergence,
                    contact_batch_generator=contact_pair_generator,
                    debug_info=debug_info,
                    time_step = i,
                )
        for b_i in range(len(element_batches)):
            element_batches[b_i] = element_batches_truss[b_i]

        du_truss_vd = np.array(du_truss.reshape((-1, n_dofs_per_basis)))
        vertices_vd = vertices_vd + du_truss_vd[:, :vertices_vd.shape[1]]
        u_total = u_total + du_truss_vd

        if step_callback is not None:
            step_callback(i, vertices_vd, u_total, element_batches)

        debug_info.begin_stage(
            time_step=i+1,
            nonlinear_solve=0,
            linear_solve=0,
            current_stage=DebugOutputStage.TIME_STEP,
        )

        if debug_info.contains(DebugOutputQuantities.NODE_SOLUTION):
            debug_info.output(
                DebugOutputQuantities.NODE_SOLUTION,
                "u_total",
                u_total
            )
            debug_info.output(
                DebugOutputQuantities.NODE_SOLUTION,
                "du",
                du_truss_vd
            )
        if debug_info.contains(DebugOutputQuantities.NODE_RESIDUAL):
            debug_info.output(
                DebugOutputQuantities.NODE_RESIDUAL,
                "residual",
                residual_truss.reshape((-1, n_dofs_per_basis))
            )

        print(f"\nmax(||u||) = {np.linalg.norm(du_truss_vd[:, :vertices_vd.shape[1]], axis=1).max()}\n")
        print(f"\nmax(||u_t||) = {np.linalg.norm(u_total[:, :vertices_vd.shape[1]], axis=1).max()}\n")

        if filename_base is not None:
            with profile_segment(StandardSegment.POST_PROCESS, step_index=i):
                temp_fab = deepcopy(fabric)
                temp_fab.points = vertices_vd[:fabric_n].copy()
                temp_mold = deepcopy(rigid_mold)
                if rigid_mold is not None:
                    temp_mold.points = vertices_vd[mold_slice].copy()
                write_vtk(temp_fab,get_output(filename=f"{filename_base}_{i+1}.vtk"))
                if write_wireframe:
                    write_fabric_mold_contact(
                        fabric = temp_fab,
                        mold = temp_mold,
                        filename = get_output(filename = f"{filename_base}_wireframe_{i+1}.vtk"),
                        contact_params = contact_output_params,
                    )
        if jnp.isnan(du_truss).any() or jnp.isinf(du_truss).any() or np.linalg.norm(du_truss_vd[:, :vertices_vd.shape[1]], axis=1).max()>blow_up_threshold:
            raise RuntimeError(f"Nonlinear solve diverged: displacement magnitude exceeded threshold ({blow_up_threshold})")

    if filename_base is not None:
        write_simulation_log(
            get_output(filename=f"{filename_base}_restart.json"),
            pseudotime_iters=pseudotime_iters,
            reference_frame=reference_frame_log,
            internal_state_schema=internal_state_schema,
            restart_state={
                "vertices_vd": np.asarray(vertices_vd),
                "fabric_points": np.asarray(vertices_vd[:fabric_n]),
                "mold_points": (
                    None
                    if mold_slice is None
                    else np.asarray(vertices_vd[mold_slice])
                ),
                "u_total_vd": np.asarray(u_total),
                "persistent_element_internal_state": [
                    (
                        None
                        if b.internal_state is None
                        else np.asarray(b.internal_state)
                    )
                    for b in element_batches
                ],
                "last_residual": np.asarray(residual_truss),
            },
        )

    return u_total.reshape(-1), residual_truss, element_batches_truss
