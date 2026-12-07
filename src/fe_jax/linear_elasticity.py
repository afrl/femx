import jax
import jax.numpy as jnp
from functools import partial
from enum import IntEnum
from .element_batch import StrainMeasure
from .utils import (
    rank2_tensor_to_voigt,
    rank2_voigt_to_tensor,
    is_required,
    debug_print,
)

@jax.tree_util.Partial
@jax.jit
def elastic_isotropic(eps_dd: jnp.ndarray, material_params_m: jnp.ndarray):
    """
    A constitive relation for a linear elastic isotropic material.

    Parameters
    ----------
    eps_dd       : infinitesimal strain tensor, ndarray[float, (D, D)]
    material_params_m : material parameters, ndarray[float, (M,)]

    Returns
    -------
    stress_dd  : stress tensor, ndarray[float, (D, D)]
    """

    E = material_params_m[..., 0]
    nu = material_params_m[..., 1]
    G = 0.5 * E / (1.0 + nu)
    if eps_dd.shape[1] == 1:  # 1D
        C_ss = jnp.array([[E]])
    elif eps_dd.shape[1] == 2:  # 2D
        S_ss = jnp.array(
            [
                [1.0 / E, -nu / E, 0.0],
                [-nu / E, 1.0 / E, 0.0],
                [0.0, 0.0, 1.0 / G],
            ]
        )
        #C_ss = jnp.linalg.inv(S_ss)
        C_ss = E/((1.0-2.0*nu)*(1.0+nu))*jnp.array(
            [
                [1.0-nu, nu    , 0.0            ],
                [nu    , 1.0-nu, 0.0            ],
                [0.0   , 0.0   , (1.0-2.0*nu)/nu]
            ]
        )
    elif eps_dd.shape[1] == 3:  # 3D
        S_ss = jnp.array(
            [
                [1.0 / E, -nu / E, -nu / E, 0.0, 0.0, 0.0],
                [-nu / E, 1.0 / E, -nu / E, 0.0, 0.0, 0.0],
                [-nu / E, -nu / E, 1.0 / E, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0 / G, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 1.0 / G, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / G],
            ]
        )
        #C_ss = jnp.linalg.inv(S_ss)
        C_ss = E/((1.0-2.0*nu)*(1.0+nu))*jnp.array(
            [
                [1.0-nu, nu    , nu    , 0.0            , 0.0             , 0.0             ],
                [nu    , 1.0-nu, nu    , 0.0            , 0.0             , 0.0             ],
                [nu    , nu    , 1.0-nu, 0.0            , 0.0             , 0.0             ],
                [0.0   , 0.0   , 0.0   , (1.0-2.0*nu)/nu, 0.0             , 0.0             ],
                [0.0   , 0.0   , 0.0   , 0.0            , (1.0-2.0*nu)/2.0, 0.0             ],
                [0.0   , 0.0   , 0.0   , 0.0            , 0.0             , (1.0-2.0*nu)/2.0]
            ]
        )
    else:
        raise RuntimeError("Strain must be 1D, 2D or 3D to compute stress.")

    stress_dd = rank2_voigt_to_tensor(
        jnp.einsum("si,i->s", C_ss, rank2_tensor_to_voigt(eps_dd))
    )
    return stress_dd, jnp.array([])  # no internal state


@jax.tree_util.Partial
@jax.jit
def elastic_orthotropic(eps_dd: jnp.ndarray, material_params_m: jnp.ndarray):
    """
    A constitive relation for a linear elastic orthotropic material.

    Parameters
    ----------
    eps_dd       : infinitesimal strain tensor, ndarray[float, (D, D)]
    mat_params_m : material parameters, ndarray[float, (M,)]

    Returns
    -------
    stress_dd  : stress tensor, ndarray[float, (D, D)]
    """
    if eps_dd.shape[1] == 1:  # 1D
        assert (
            material_params_m.shape[-1] == 1
        ), f"Orthotropic elasticity in 1D requires 1 material parameter, received {material_params_m.shape[-1]}"

        C_ss = material_params_m[0]

    elif eps_dd.shape[1] == 2:  # 2D
        assert (
            material_params_m.shape[-1] == 4
        ), f"Orthotropic elasticity in 2D requires 4 material parameters, received {material_params_m.shape[-1]}"

        E_xx = material_params_m[0]
        E_yy = material_params_m[1]
        nu_xy = material_params_m[2]
        G_xy = material_params_m[3]

        S_ss = jnp.array(
            [
                [1.0 / E_xx, -nu_xy / E_xx, 0.0],
                [-nu_xy / E_xx, 1.0 / E_yy, 0.0],
                [0.0, 0.0, 1.0 / G_xy],
            ]
        )
        #C_ss = jnp.linalg.inv(S_ss)
        # For the direct def'n of C_ss we also need nu_yx, nu_zy, and nu_zx.
        # These can be determined from the above parameters along with symmetry. 
        nu_yx = E_yy/E_xx*nu_xy

        Delta =  (1 - nu_xy*nu_yx)/(E_xx*E_yy)
        C_ss = (1/Delta)*jnp.array(
            [
                [1.0/E_yy  , nu_yx/E_yy, 0.0       ],
                [nu_xy/E_xx, 1.0/E_xx  , 0.0       ],
                [0.0       , 0.0       , Delta*G_xy]
            ]
        )

    elif eps_dd.shape[1] == 3:  # 3D
        assert (
            material_params_m.shape[-1] == 9
        ), f"Orthotropic elasticity in 3D requires 9 material parameters, received {material_params_m.shape[-1]}"

        E_xx = material_params_m[0]
        E_yy = material_params_m[1]
        E_zz = material_params_m[2]
        nu_xy = material_params_m[3]
        nu_yz = material_params_m[4]
        nu_xz = material_params_m[5]
        G_xy = material_params_m[6]
        G_yz = material_params_m[7]
        G_xz = material_params_m[9]
        # Note: inv could be avoided if it is a bottleneck, see:
        # https://www.efunda.com/formulae/solid_mechanics/mat_mechanics/hooke_orthotropic.cfm
        S_ss = jnp.array(
            [
                [1.0 / E_xx, -nu_xy / E_xx, -nu_xz / E_xx, 0.0, 0.0, 0.0],
                [-nu_xy / E_xx, 1.0 / E_yy, -nu_yz / E_yy, 0.0, 0.0, 0.0],
                [-nu_xz / E_xx, -nu_yz / E_yy, 1.0 / E_zz, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0 / G_yz, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 1.0 / G_xz, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / G_xy],
            ]
        )
        # For the direct def'n of C_ss we also need nu_yx, nu_zy, and nu_zx.
        # These can be determined from the above parameters along with symmetry. 
        nu_yx = E_yy/E_xx*nu_xy
        nu_zy = E_zz/E_yy*nu_yz
        nu_zx = E_zz/E_xx*nu_xz

        Delta =  (1 - nu_xy*nu_yx - nu_yz*nu_zy - nu_xz*nu_zx - 2*nu_xy*nu_yz*nu_zx)/(E_xx*E_yy*E_zz)
        #C_ss = jnp.linalg.inv(S_ss)
        C_ss = (1/Delta)*jnp.array(
            [
                [(1.0-nu_yz*nu_zy)/(E_yy*E_zz)  , (nu_yx+nu_zx*nu_yz)/(E_yy*E_zz), (nu_zx+nu_yx*nu_zy)/(E_yy*E_zz), 0.0, 0.0, 0.0],
                [(nu_xy+nu_xz*nu_zy)/(E_xx*E_zz), (1.0-nu_zx*nu_xz)/(E_xx*E_zz)  , (nu_zy+nu_zx*nu_xy)/(E_xx*E_zz), 0.0, 0.0, 0.0],
                [(nu_xz+nu_xy*nu_yz)/(E_xx*E_yy), (nu_yz+nu_xz*nu_yx)/(E_xx*E_yy), (1.0-nu_xy*nu_yx)/(E_xx*E_yy)  , 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0 , Delta*G_yz ,0.0       , 0.0],
                [0.0, 0.0, 0.0 , 0.0        ,Delta*G_xz, 0.0],
                [0.0, 0.0, 0.0 , 0.0        ,0.0       , Delta*G_xy],
            ]
        )
    else:
        raise RuntimeError("Strain must be 1D, 2D or 3D to compute stress.")

    stress_dd = rank2_voigt_to_tensor(
        jnp.einsum("si,i->s", C_ss, rank2_tensor_to_voigt(eps_dd))
    )
    return stress_dd, jnp.array([])  # no internal state


@jax.tree_util.Partial
@jax.jit
def linear_elasticity_residual(
    u_nd: jnp.ndarray,
    x_nd: jnp.ndarray,
    dphi_dxi_qnp: jnp.ndarray,
    W_q: jnp.ndarray,
    material_params: jnp.ndarray,
    internal_state_qi: jnp.ndarray,
    constitutive_model: jax.tree_util.Partial,
):
    """
    Residual function that computes the residual for the weak form corresponding to linear
    elasticity.

    Parameters
    ----------
    u_nd          : solution vector, ndarray[float, (N, D)]
    x_nd          : coordinates, ndarray[float, (N, D)]
    dphi_dxi_qnp  : derivative of basis functions in parametric coordinate system at
                    quadrature points, ndarray[float, (Q, N, P)]
    W_q           : quadrature weights, ndarray[float, (Q,)]
    material_params : material parameters, ndarray[float, (Q, M)] or ndarray[float, (M,)]
    constitutive_relation : constitutive stress-strain relation, function with arguments
                  (eps_dd: jnp.ndarray, material_params: jnp.ndarray)

    Returns
    -------
    R_nd  : residual vector, ndarray[float, (N, D)]
    """

    D = u_nd.shape[1]
    P = dphi_dxi_qnp.shape[2]
    assert (
        P == D
    ), f"Number of dimensions in the parametric coordinate system of the element must match the dimension of the problem, {P} != {D}"
    # Formulation assumes solid elements otherwise a different approach is needed (i.e. shells)

    J_qpd = jnp.einsum("nd,qnp->qpd", x_nd, dphi_dxi_qnp)

    G_qpd = jnp.linalg.inv(J_qpd).transpose(0, 2, 1)
    det_J_q = jnp.linalg.det(J_qpd)
    dphi_dx_qnd = jnp.einsum("qpd,qnp->qnd", G_qpd, dphi_dxi_qnp)

    du_dx_qdd = jnp.einsum("qnd,ni->qid", dphi_dx_qnd, u_nd)
    eps_qdd = 0.5 * (du_dx_qdd + du_dx_qdd.transpose((0, 2, 1)))

    constitutive_args = []
    in_axes = []

    if is_required(constitutive_model, "eps_dd"):
        constitutive_args.append(eps_qdd)
        in_axes.append(0)

    if is_required(constitutive_model, "material_params_m"):
        constitutive_args.append(material_params)
        if material_params.ndim == 1:
            in_axes.append(None)
        else:
            in_axes.append(0)

    if is_required(constitutive_model, "internal_state_i"):
        constitutive_args.append(internal_state_qi)
        if internal_state_qi.ndim >= 2 and internal_state_qi.shape[0] == eps_qdd.shape[0]:
            in_axes.append(0)
        else:
            in_axes.append(None)

    constitutive_model_vmap = jax.vmap(constitutive_model, in_axes=tuple(in_axes))
    stress_qdd, new_internal_state_qi = constitutive_model_vmap(*constitutive_args)

    grad_dphi_dx_stress_qnd = jnp.einsum("qni,qid->qnd", dphi_dx_qnd, stress_qdd)
    det_JxW_q = jnp.einsum("q,q->q", det_J_q, W_q)
    R_nd = jnp.einsum("qnd,q->nd", grad_dphi_dx_stress_qnd, det_JxW_q)

    return R_nd, new_internal_state_qi

@jax.tree_util.Partial
@partial(jax.jit, static_argnames=("strain_measure",))
def elastic_truss(
        eps_dd: jnp.ndarray,
        material_params_m: jnp.ndarray,
        internal_state_i: jnp.ndarray,
        x_nd: jnp.ndarray,
        u_nd: jnp.ndarray,
        strain_measure: StrainMeasure | str = StrainMeasure.GREEN_LAGRANGE,
):
    """
    A constitive relation for a an elastic truss.

    Parameters
    ----------
    eps_dd       : infinitesimal strain tensor, ndarray[float, (D, D)]
    material_params_m : material parameters, ndarray[float, (M,)]
    x_nd          : coordinates, ndarray[float, (N, D)]

    Returns
    -------
    stress_dd  : stress tensor, ndarray[float, (D, D)]
    """

    eps_pre = internal_state_i[..., 0] if internal_state_i.size >= 1 else 0
    eps_accum = internal_state_i[..., 1] if internal_state_i.size >= 2 else 0

    E = material_params_m[..., TrussMaterialParams.E]
    A = material_params_m[..., TrussMaterialParams.A]
    # Assumes the node number puts the endpoints as first and last entries. 
    dx_cur = (x_nd+u_nd)[-1,:]-(x_nd+u_nd)[0,:]
    L_cur = jnp.linalg.norm(dx_cur)
    l_cur = dx_cur/L_cur

    dx_ref = x_nd[-1,:]-x_nd[0,:]
    L_ref = jnp.linalg.norm(dx_ref)
    l_ref = dx_ref/L_ref

    # P_dd = jnp.outer(l_cur,l_cur)
    P_dd = jnp.outer(l_ref,l_cur)
    # P_dd = jnp.outer(l_ref,l_ref)
    #jax.debug.print("eps_dd = \n{eps_dd}", eps_dd=eps_dd)


    strain_measure = StrainMeasure.from_value(strain_measure)

    if strain_measure == StrainMeasure.GREEN_LAGRANGE:
        # eps_a = jnp.einsum("i,ij,j->", l_ref, eps_dd, l_ref)
        eps_a = (L_cur**2 - L_ref**2)/(2*L_ref**2)
        eps_total_internal = eps_accum + eps_a + 2*eps_accum*eps_a
    elif strain_measure == StrainMeasure.LINEAR:
        eps_a = jnp.einsum("i,ij,j->", l_cur, eps_dd, l_cur)
        eps_total_internal = eps_accum + eps_a
    elif strain_measure == StrainMeasure.ENGINEERING:
        eps_a = L_cur / L_ref - 1.0
        eps_total_internal = (1.0 + eps_accum) * (1.0 + eps_a) - 1.0
        # eps_total_internal = eps_accum + eps_a
    elif strain_measure == StrainMeasure.LOGARITHMIC:
        eps_a = jnp.log(L_cur/L_ref)
        eps_total_internal = eps_accum + eps_a
    else:
        raise ValueError(f"Option {strain_measure} is not a valid choice for StrainMeasure.")

    stress_dd = E*A*(eps_total_internal + eps_pre)*P_dd


    if internal_state_i.size >= 2:
        internal_state_i = internal_state_i.at[..., 1].set(eps_total_internal)
    return stress_dd, internal_state_i  # no internal state

@jax.tree_util.Partial
@partial(jax.jit, static_argnames=("strain_measure",))
def linear_truss_residual(
    u_nd: jnp.ndarray,
    x_nd: jnp.ndarray,
    dphi_dxi_qnp: jnp.ndarray,
    W_q: jnp.ndarray,
    material_params: jnp.ndarray,
    internal_state_qi: jnp.ndarray,
    constitutive_model: jax.tree_util.Partial,
    strain_measure: StrainMeasure | str = StrainMeasure.GREEN_LAGRANGE,
    contact_stiffness_model: jax.tree_util.Partial | None = None,
):
    """
    Residual function that computes the residual for the weak form corresponding to linear
    elasticity.

    Parameters
    ----------
    u_nd          : solution vector, ndarray[float, (N, D)]
    x_nd          : coordinates, ndarray[float, (N, D)]
    dphi_dxi_qnp  : derivative of basis functions in parametric coordinate system at
                    quadrature points, ndarray[float, (Q, N, P)]
    W_q           : quadrature weights, ndarray[float, (Q,)]
    material_params : material parameters, ndarray[float, (Q, M)] or ndarray[float, (M,)]
    constitutive_relation : constitutive stress-strain relation, function with arguments
                  (eps_dd: jnp.ndarray, material_params: jnp.ndarray)

    Returns
    -------
    R_nd  : residual vector, ndarray[float, (N, D)]
    """
    J_qpd = jnp.einsum("nd,qnp->qpd", x_nd, dphi_dxi_qnp)

    g_q11 = jnp.einsum("qpd,qrd->qpr",J_qpd,J_qpd)
    det_J_q = jnp.sqrt(jnp.linalg.det(g_q11))
    dphi_dx_qnd = (dphi_dxi_qnp@J_qpd)/g_q11
    # def lstsq_one(J_pd,dphi_dxi_np):
    #     dphi_dx_nd = jnp.linalg.lstsq(J_pxit() dphi_dxi_np.T)[0]
    #     return dphi_dx_nd.T

    # dphi_dx_qnd = jax.vmap(lstsq_one, in_axes=(0,0))(J_qpd,dphi_dxi_qnp)

    du_dx_qdd = jnp.einsum("qnd,ni->qid", dphi_dx_qnd, u_nd)
    strain_measure = StrainMeasure.from_value(strain_measure)

    if strain_measure == StrainMeasure.GREEN_LAGRANGE:
        eps_qdd = 0.5 * (du_dx_qdd + du_dx_qdd.transpose((0, 2, 1)) + du_dx_qdd.transpose((0, 2, 1))@du_dx_qdd )
    elif strain_measure in (
        StrainMeasure.LINEAR,
        StrainMeasure.LOGARITHMIC,
        StrainMeasure.ENGINEERING,
    ):
        eps_qdd = 0.5 * (du_dx_qdd + du_dx_qdd.transpose((0, 2, 1)))
    else:
        raise ValueError(f"Option {strain_measure} is not a valid choice for StrainMeasure.")

    constitutive_args = []
    in_axes = []

    if is_required(constitutive_model, "eps_dd"):
        constitutive_args.append(eps_qdd)
        in_axes.append(0)

    if is_required(constitutive_model, "material_params_m"):
        constitutive_args.append(material_params)
        if material_params.ndim == 1:
            in_axes.append(None)
        else:
            in_axes.append(0)

    if is_required(constitutive_model, "internal_state_i"):
        constitutive_args.append(internal_state_qi)
        if internal_state_qi.ndim >= 2 and internal_state_qi.shape[0] == eps_qdd.shape[0]:
            in_axes.append(0)
        else:
            in_axes.append(None)

    if is_required(constitutive_model, "x_nd"):
        constitutive_args.append(x_nd)
        in_axes.append(None)

    if is_required(constitutive_model, "u_nd"):
        constitutive_args.append(u_nd)
        in_axes.append(None)

    if is_required(constitutive_model, "strain_measure"):
        constitutive_args.append(strain_measure)
        in_axes.append(None)

    if is_required(constitutive_model, "contact_stiffness_model"):
        constitutive_args.append(contact_stiffness_model)
        in_axes.append(None)

    constitutive_model_vmap = jax.vmap(constitutive_model, in_axes=tuple(in_axes))
    stress_qdd, new_internal_state_qi = constitutive_model_vmap(*constitutive_args)

    grad_dphi_dx_stress_qnd = jnp.einsum("qni,qid->qnd", dphi_dx_qnd, stress_qdd)
    det_JxW_q = jnp.einsum("q,q->q", det_J_q, W_q)
    R_nd = jnp.einsum("qnd,q->nd", grad_dphi_dx_stress_qnd, det_JxW_q)

    return R_nd, new_internal_state_qi


def stiff_matrix(material_params_m: jnp.ndarray, x_nd: jnp.ndarray):
    """
    Compute the stiffness matrix directly from John Whitcomb's notes.

    Parameters
    ----------
    material_params_m : material parameters, ndarray[float, (M,)]
    x_nd          : coordinates, ndarray[float, (N, D)]

    Returns
    -------
    K_global  : stiffness matrix, ndarray[float, (D, D)]
    """

    E = material_params_m[..., TrussMaterialParams.E]
    A = material_params_m[..., TrussMaterialParams.A]
    # Assumes the node number puts the endpoints as first and last entries. 
    dx_d = x_nd[-1,:]-x_nd[0,:]
    L = jnp.linalg.norm(dx_d)

    if x_nd.shape[1] == 1:  # 1D
        K_global = E*A/L*jnp.array([[1,-1],[-1,1]])
    elif x_nd.shape[1] == 2:  # 2D
        K_global =  (E*A/L**3)*jnp.array(
            [
                [ dx_d[0]*dx_d[0], dx_d[0]*dx_d[1],-dx_d[0]*dx_d[0],-dx_d[0]*dx_d[1]],
                [ dx_d[0]*dx_d[1], dx_d[1]*dx_d[1],-dx_d[0]*dx_d[1],-dx_d[1]*dx_d[1]],
                [-dx_d[0]*dx_d[0],-dx_d[0]*dx_d[1], dx_d[0]*dx_d[0], dx_d[0]*dx_d[1]],
                [-dx_d[0]*dx_d[1],-dx_d[1]*dx_d[1], dx_d[0]*dx_d[1], dx_d[1]*dx_d[1]],
            ]
        )
    elif x_nd.shape[1] == 3:  # 3D
        K_global = (E*A/L**3)*jnp.array(
            [
                [ dx_d[0]*dx_d[0], dx_d[0]*dx_d[1], dx_d[0]*dx_d[2],-dx_d[0]*dx_d[0],-dx_d[0]*dx_d[1],-dx_d[0]*dx_d[2]],
                [ dx_d[0]*dx_d[1], dx_d[1]*dx_d[1], dx_d[1]*dx_d[2],-dx_d[0]*dx_d[1],-dx_d[1]*dx_d[1],-dx_d[1]*dx_d[2]],
                [ dx_d[0]*dx_d[2], dx_d[1]*dx_d[2], dx_d[2]*dx_d[2],-dx_d[0]*dx_d[2],-dx_d[1]*dx_d[2],-dx_d[2]*dx_d[2]],
                [-dx_d[0]*dx_d[0],-dx_d[0]*dx_d[1],-dx_d[0]*dx_d[2], dx_d[0]*dx_d[0], dx_d[0]*dx_d[1], dx_d[0]*dx_d[2]],
                [-dx_d[0]*dx_d[1],-dx_d[1]*dx_d[1],-dx_d[1]*dx_d[2], dx_d[0]*dx_d[1], dx_d[1]*dx_d[1], dx_d[1]*dx_d[2]],
                [-dx_d[0]*dx_d[2],-dx_d[1]*dx_d[2],-dx_d[2]*dx_d[2], dx_d[0]*dx_d[2], dx_d[1]*dx_d[2], dx_d[2]*dx_d[2]],
            ]
        )
    else:
        raise RuntimeError("Strain must be 1D, 2D or 3D to compute stress.")

    return K_global


@jax.tree_util.Partial
@jax.jit
def stiffness_residual(
    u_nd: jnp.ndarray,
    x_nd: jnp.ndarray,
    dphi_dxi_qnp: jnp.ndarray,
    W_q: jnp.ndarray,
    material_params: jnp.ndarray,
    internal_state_qi: jnp.ndarray,
    constitutive_model: jax.tree_util.Partial,
    # u_nd: jnp.ndarray,
    # x_nd: jnp.ndarray,
    # material_params: jnp.ndarray,
    # internal_state_qi: jnp.ndarray,
):
    """
    Residual function that computes the residual for the weak form corresponding to linear
    elasticity using the stiffness matrix.

    Parameters
    ----------
    u_nd          : solution vector, ndarray[float, (N, D)]
    x_nd          : coordinates, ndarray[float, (N, D)]
    material_params : material parameters, ndarray[float, (Q, M)] or ndarray[float, (M,)]
                  (eps_dd: jnp.ndarray, material_params: jnp.ndarray)

    Returns
    -------
    R_nd  : residual vector, ndarray[float, (N, D)]
    """
    E = material_params[..., TrussMaterialParams.E]
    A = material_params[..., TrussMaterialParams.A]
    dx = x_nd[1,:]-x_nd[0,:]
    L = jnp.linalg.norm(dx)

    T= jnp.vstack((jnp.hstack((dx/L,0*dx)),jnp.hstack((0*dx,dx/L))))
    K = E*A/L*jnp.array([[1,-1],[-1,1]])
    K_global = jnp.einsum("ni,ij,jm->nm",T.T,K,T)
    #K_direct = stiff_matrix(material_params_m=material_params,x_nd=x_nd)

    #assert jnp.isclose(K_direct,K_global).all(), "Computing stiffness matrix from T^T K T and direct element-by-element implementation do not match."
    R_nd = jnp.einsum("dk,k->d",K_global,u_nd.reshape((-1))).reshape((-1,x_nd.shape[1]))

    new_internal_state_qi = internal_state_qi
    return R_nd, new_internal_state_qi


class BeamDof(IntEnum):
    U_X = 0
    U_Y = 1
    U_Z = 2
    THETA_X = 3
    THETA_Y = 4
    THETA_Z = 5


class BeamInternalStateSlot(IntEnum):
    EPS_PRE = 0
    EPS_ACCUM = 1
    GLOBAL_REACTIONS_START = 2
    GLOBAL_REACTIONS_END = 14


class BeamMaterialParams(IntEnum):
    E = 0
    G = 1
    A = 2
    I_Y = 3
    I_Z = 4
    J = 5

class TrussMaterialParams(IntEnum):
    E = 0
    A = 1

def compute_frozen_frame_triad(x_nd: jnp.ndarray) -> jnp.ndarray:
    """
    Constructs the 3x3 orthonormal frozen frame triad R_loc = [e1, e2, e3]^T
    from reference nodal positions x_nd with stop_gradient to prevent
    unphysical geometric buckling derivatives.

    Parameters
    ----------
    x_nd : reference nodal coordinates, shape (2, 3)

    Returns
    -------
    R_loc : 3x3 rotation matrix from global to local frozen frame coordinates
    """
    x_ref = jax.lax.stop_gradient(x_nd)
    dx_ref = x_ref[-1, :] - x_ref[0, :]
    L_ref = jnp.linalg.norm(dx_ref)
    e1 = dx_ref / L_ref
    p = jnp.where(jnp.abs(e1[2]) < 0.9, jnp.array([0.0, 0.0, 1.0]), jnp.array([0.0, 1.0, 0.0]))
    p_cross_e1 = jnp.cross(p, e1)
    e2 = p_cross_e1 / jnp.linalg.norm(p_cross_e1)
    e3 = jnp.cross(e1, e2)
    return jnp.stack([e1, e2, e3], axis=0)


def beam_local_stiffness(material_params: jnp.ndarray, L: float | jnp.ndarray) -> jnp.ndarray:
    """
    Constructs the 12x12 local Euler-Bernoulli beam stiffness matrix with torsion.
    Degrees of freedom at each node: [u, v, w, theta_x, theta_y, theta_z].

    Parameters
    ----------
    material_params : material parameters [E, G, A, Iy, Iz, J], shape (6,)
    L : beam element length

    Returns
    -------
    K : 12x12 local stiffness matrix
    """
    E = material_params[BeamMaterialParams.E]
    G = material_params[BeamMaterialParams.G]
    A = material_params[BeamMaterialParams.A]
    Iy = material_params[BeamMaterialParams.I_Y]
    Iz = material_params[BeamMaterialParams.I_Z]
    J = material_params[BeamMaterialParams.J]

    L2 = L * L
    L3 = L2 * L

    k_axial = E * A / L
    k_torsion = G * J / L
    k_v_12 = 12.0 * E * Iz / L3
    k_v_6 = 6.0 * E * Iz / L2
    k_v_4 = 4.0 * E * Iz / L
    k_v_2 = 2.0 * E * Iz / L

    k_w_12 = 12.0 * E * Iy / L3
    k_w_6 = 6.0 * E * Iy / L2
    k_w_4 = 4.0 * E * Iy / L
    k_w_2 = 2.0 * E * Iy / L

    K = jnp.zeros((12, 12), dtype=material_params.dtype)
    K = K.at[0, 0].set(k_axial).at[0, 6].set(-k_axial).at[6, 0].set(-k_axial).at[6, 6].set(k_axial)
    K = K.at[3, 3].set(k_torsion).at[3, 9].set(-k_torsion).at[9, 3].set(-k_torsion).at[9, 9].set(k_torsion)

    K = K.at[1, 1].set(k_v_12).at[1, 5].set(k_v_6).at[1, 7].set(-k_v_12).at[1, 11].set(k_v_6)
    K = K.at[5, 1].set(k_v_6).at[5, 5].set(k_v_4).at[5, 7].set(-k_v_6).at[5, 11].set(k_v_2)
    K = K.at[7, 1].set(-k_v_12).at[7, 5].set(-k_v_6).at[7, 7].set(k_v_12).at[7, 11].set(-k_v_6)
    K = K.at[11, 1].set(k_v_6).at[11, 5].set(k_v_2).at[11, 7].set(-k_v_6).at[11, 11].set(k_v_4)

    K = K.at[2, 2].set(k_w_12).at[2, 4].set(-k_w_6).at[2, 8].set(-k_w_12).at[2, 10].set(-k_w_6)
    K = K.at[4, 2].set(-k_w_6).at[4, 4].set(k_w_4).at[4, 8].set(k_w_6).at[4, 10].set(k_w_2)
    K = K.at[8, 2].set(-k_w_12).at[8, 4].set(k_w_6).at[8, 8].set(k_w_12).at[8, 10].set(k_w_6)
    K = K.at[10, 2].set(-k_w_6).at[10, 4].set(k_w_2).at[10, 8].set(k_w_6).at[10, 10].set(k_w_4)
    return K


def beam_quadrature_local_bending_force(
    material_params: jnp.ndarray,
    L: float | jnp.ndarray,
    d_loc: jnp.ndarray,
    constitutive_model: jax.tree_util.Partial | None = None,
) -> jnp.ndarray:
    """
    Computes local internal forces for bending (v, w) and torsion (phi)
    using 2-point Gauss numerical quadrature over [0, 1].

    Parameters
    ----------
    material_params : material parameters [E, G, A, Iy, Iz, J], shape (6,)
    L : beam element length
    d_loc : local incremental displacement vector (12,)
    constitutive_model : optional constitutive model

    Returns
    -------
    f_loc_b : 12-element local internal force vector (bending and torsion only)
    """
    E = material_params[BeamMaterialParams.E]
    G = material_params[BeamMaterialParams.G]
    Iy = material_params[BeamMaterialParams.I_Y]
    Iz = material_params[BeamMaterialParams.I_Z]
    J = material_params[BeamMaterialParams.J]

    L2 = L * L
    D_diag = jnp.array([E * Iz, E * Iy, G * J], dtype=material_params.dtype)

    inv_sqrt3 = 1.0 / jnp.sqrt(3.0)
    xi_q = jnp.array([0.5 - 0.5 * inv_sqrt3, 0.5 + 0.5 * inv_sqrt3], dtype=material_params.dtype)
    w_q = jnp.array([0.5, 0.5], dtype=material_params.dtype)

    def quad_point_f(xi, w):
        H1_pp = -6.0 + 12.0 * xi
        H2_pp = -4.0 + 6.0 * xi
        H3_pp = 6.0 - 12.0 * xi
        H4_pp = -2.0 + 6.0 * xi

        B0 = jnp.array([0.0, H1_pp / L2, 0.0, 0.0, 0.0, H2_pp / L, 0.0, H3_pp / L2, 0.0, 0.0, 0.0, H4_pp / L], dtype=material_params.dtype)
        B1 = jnp.array([0.0, 0.0, H1_pp / L2, 0.0, -H2_pp / L, 0.0, 0.0, 0.0, H3_pp / L2, 0.0, -H4_pp / L, 0.0], dtype=material_params.dtype)
        B2 = jnp.array([0.0, 0.0, 0.0, -1.0 / L, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / L, 0.0, 0.0], dtype=material_params.dtype)
        B = jnp.stack([B0, B1, B2], axis=0)

        e = B @ d_loc
        s = D_diag * e
        return w * L * (B.T @ s)

    f_loc_b = jnp.sum(jax.vmap(quad_point_f)(xi_q, w_q), axis=0)
    return f_loc_b


@jax.tree_util.Partial
@jax.jit
def elastic_beam(strain_4: jnp.ndarray, material_params: jnp.ndarray):
    """
    A constitutive relation for a 3D Euler-Bernoulli linear elastic beam with torsion.

    Parameters
    ----------
    strain_4 : generalized strain vector [eps_axial, kappa_z, kappa_y, twist], ndarray[float, (4,)]
               where kappa_z = d^2 v / dx^2, kappa_y = d^2 w / dx^2, twist = d phi / dx
    material_params : material parameters [E, G, A, Iy, Iz, J], ndarray[float, (6,)]

    Returns
    -------
    stress_4 : generalized stress vector [N, M_z, M_y, T], ndarray[float, (4,)]
               where N = EA*eps_axial, M_z = E*Iz*kappa_z, M_y = E*Iy*kappa_y, T = G*J*twist
    internal_state : empty ndarray (no internal state in constitutive model itself)
    """
    E = material_params[BeamMaterialParams.E]
    G = material_params[BeamMaterialParams.G]
    A = material_params[BeamMaterialParams.A]
    Iy = material_params[BeamMaterialParams.I_Y]
    Iz = material_params[BeamMaterialParams.I_Z]
    J = material_params[BeamMaterialParams.J]

    D_diag = jnp.array([E * A, E * Iz, E * Iy, G * J], dtype=material_params.dtype)
    stress_4 = D_diag * strain_4
    return stress_4, jnp.array([])


def _beam_residual_impl(
    u_nd: jnp.ndarray,
    x_nd: jnp.ndarray,
    material_params: jnp.ndarray,
    internal_state_qi: jnp.ndarray,
    strain_measure: StrainMeasure | str = StrainMeasure.GREEN_LAGRANGE,
    use_quadrature: bool = True,
    constitutive_model: jax.tree_util.Partial | None = None,
):
    E = material_params[BeamMaterialParams.E]
    A = material_params[BeamMaterialParams.A]

    # Current and reference geometry
    x_cur = x_nd + u_nd[:, :3]
    dx_cur = x_cur[-1, :] - x_cur[0, :]
    L_cur = jnp.linalg.norm(dx_cur)
    e1_cur = dx_cur / L_cur

    dx_ref = x_nd[-1, :] - x_nd[0, :]
    L_ref = jnp.linalg.norm(dx_ref)

    # Local incremental displacements in frozen frame
    R_loc = compute_frozen_frame_triad(x_nd)
    u1_loc = R_loc @ u_nd[0, :3]
    th1_loc = R_loc @ u_nd[0, 3:]
    u2_loc = R_loc @ u_nd[-1, :3]
    th2_loc = R_loc @ u_nd[-1, 3:]
    d_loc = jnp.concatenate([u1_loc, th1_loc, u2_loc, th2_loc])

    # Axial strain tracking along the chord (incremental shallow-arch formulation)
    # eps_inc = (u2_loc[0] - u1_loc[0]) / L_ref
    strain_measure = StrainMeasure.from_value(strain_measure)

    eps_accum = internal_state_qi[0, BeamInternalStateSlot.EPS_ACCUM] if internal_state_qi.size > BeamInternalStateSlot.EPS_ACCUM else 0.0
    if strain_measure == StrainMeasure.GREEN_LAGRANGE: 
        eps_inc = (L_cur**2 - L_ref**2) / (2.0 * L_ref**2) 
        eps_total = eps_accum + eps_inc + 2.0 * eps_accum * eps_inc
    elif strain_measure == StrainMeasure.ENGINEERING: 
        eps_inc = L_cur / L_ref - 1.0
        eps_total = (1.0 + eps_accum) * (1.0 + eps_inc) - 1.0
    elif strain_measure == StrainMeasure.LOGARITHMIC:
        eps_inc = jnp.log(L_cur / L_ref)
        eps_total = eps_accum + eps_inc
    elif strain_measure == StrainMeasure.LINEAR:
        eps_inc = (u2_loc[0] - u1_loc[0]) / L_ref 
        eps_total = eps_accum + eps_inc
    else:
        raise ValueError(f"Option {strain_measure} is not a valid choice for StrainMeasure.") 
    # eps_inc = (L_cur - L_ref) / L_ref
    # eps_total = eps_accum + eps_inc
    eps_pre = internal_state_qi[0, BeamInternalStateSlot.EPS_PRE] if internal_state_qi.size > BeamInternalStateSlot.EPS_PRE else 0.0

    # Axial force directed along current deformed chord (provides exact geometric tension stiffening)
    N_axial = E * A * (eps_total + eps_pre)
    f0_axial_glob = -N_axial * e1_cur
    f1_axial_glob = +N_axial * e1_cur

    # Bending and torsion reactions
    if use_quadrature:
        f_loc_b = beam_quadrature_local_bending_force(material_params, L_ref, d_loc, constitutive_model=constitutive_model)
    else:
        K_loc = beam_local_stiffness(material_params, L_ref)
        K_b = K_loc.at[0, :].set(0.0).at[6, :].set(0.0).at[:, 0].set(0.0).at[:, 6].set(0.0)
        f_loc_b = K_b @ d_loc

    f1_b_glob = R_loc.T @ f_loc_b[0:3]
    m1_b_glob = R_loc.T @ f_loc_b[3:6]
    f2_b_glob = R_loc.T @ f_loc_b[6:9]
    m2_b_glob = R_loc.T @ f_loc_b[9:12]

    delta_F_b_glob = jnp.concatenate([f1_b_glob, m1_b_glob, f2_b_glob, m2_b_glob])
    F_prev_b_glob = internal_state_qi[0, BeamInternalStateSlot.GLOBAL_REACTIONS_START:BeamInternalStateSlot.GLOBAL_REACTIONS_END]
    F_total_b_glob = F_prev_b_glob + delta_F_b_glob

    r0 = jnp.concatenate([f0_axial_glob + F_total_b_glob[0:3], F_total_b_glob[3:6]])
    r1 = jnp.concatenate([f1_axial_glob + F_total_b_glob[6:9], F_total_b_glob[9:12]])
    R_nd = jnp.stack([r0, r1], axis=0)

    new_internal_state = internal_state_qi
    if internal_state_qi.size >= BeamInternalStateSlot.GLOBAL_REACTIONS_END:
        new_internal_state = new_internal_state.at[..., BeamInternalStateSlot.EPS_ACCUM].set(eps_total)
        new_internal_state = new_internal_state.at[..., BeamInternalStateSlot.GLOBAL_REACTIONS_START:BeamInternalStateSlot.GLOBAL_REACTIONS_END].set(F_total_b_glob)

    return R_nd, new_internal_state


@jax.tree_util.Partial
@partial(jax.jit, static_argnames=("strain_measure", "use_quadrature"))
def linear_beam_residual(
    u_nd: jnp.ndarray,
    x_nd: jnp.ndarray,
    dphi_dxi_qnp: jnp.ndarray,
    W_q: jnp.ndarray,
    material_params: jnp.ndarray,
    internal_state_qi: jnp.ndarray,
    constitutive_model: jax.tree_util.Partial | None = None,
    strain_measure: StrainMeasure | str = StrainMeasure.GREEN_LAGRANGE,
    use_quadrature: bool = True,
    contact_stiffness_model: jax.tree_util.Partial | None = None,
):
    """
    Residual function for 3D Euler-Bernoulli beam elements with bending and torsion.
    Defaults to 2-point Gauss numerical quadrature.
    Dispatches to linear_truss_residual if called on a 1D contact batch.
    """
    if material_params.shape[-1] != 6:
        R_trans, new_internal_state = linear_truss_residual(
            u_nd=u_nd[:, :3],
            x_nd=x_nd,
            dphi_dxi_qnp=dphi_dxi_qnp,
            W_q=W_q,
            material_params=material_params,
            internal_state_qi=internal_state_qi,
            constitutive_model=constitutive_model,
            strain_measure=strain_measure,
            contact_stiffness_model=contact_stiffness_model,
        )
        R_nd = jnp.pad(R_trans, ((0, 0), (0, u_nd.shape[-1] - 3)))
        return R_nd, new_internal_state

    return _beam_residual_impl(
        u_nd=u_nd,
        x_nd=x_nd,
        material_params=material_params,
        internal_state_qi=internal_state_qi,
        strain_measure=strain_measure,
        use_quadrature=use_quadrature,
        constitutive_model=constitutive_model,
    )


@jax.tree_util.Partial
@partial(jax.jit, static_argnames=("strain_measure",))
def linear_beam_stiffness_residual(
    u_nd: jnp.ndarray,
    x_nd: jnp.ndarray,
    dphi_dxi_qnp: jnp.ndarray,
    W_q: jnp.ndarray,
    material_params: jnp.ndarray,
    internal_state_qi: jnp.ndarray,
    constitutive_model: jax.tree_util.Partial | None = None,
    strain_measure: StrainMeasure | str = StrainMeasure.GREEN_LAGRANGE,
    contact_stiffness_model: jax.tree_util.Partial | None = None,
):
    """
    Residual function for 3D Euler-Bernoulli beam elements using analytical 12x12 stiffness matrix.
    Useful for exact cross-checks and linear benchmark verification.
    Dispatches to linear_truss_residual if called on a 1D contact batch.
    """
    if material_params.shape[-1] != 6:
        R_trans, new_internal_state = linear_truss_residual(
            u_nd=u_nd[:, :3],
            x_nd=x_nd,
            dphi_dxi_qnp=dphi_dxi_qnp,
            W_q=W_q,
            material_params=material_params,
            internal_state_qi=internal_state_qi,
            constitutive_model=constitutive_model,
            strain_measure=strain_measure,
            contact_stiffness_model=contact_stiffness_model,
        )
        R_nd = jnp.pad(R_trans, ((0, 0), (0, u_nd.shape[-1] - 3)))
        return R_nd, new_internal_state

    return _beam_residual_impl(
        u_nd=u_nd,
        x_nd=x_nd,
        material_params=material_params,
        internal_state_qi=internal_state_qi,
        strain_measure=strain_measure,
        use_quadrature=False,
        constitutive_model=constitutive_model,
    )

