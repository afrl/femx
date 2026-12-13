import jax
import jax.numpy as jnp


def safe_sqrt(x):
    '''
    sqrt with a finite derivative at 0. jnp.sqrt has an infinite derivative at 0. On the first step the state is
    zero, and in reverse mode jnp.where sends a zero cotangent into the branch it does not use: 0 * inf = nan,
    which reaches the parameters. The value is the same as jnp.sqrt.
    '''
    positive = x > 0
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, x, 1.0)), 0.0)


def calc_I1(eps_d):
    '''
    calculate first invariant of a strain or stress (used for both)
    input: eps_d = [x11, x22, x12] in Voigt order
    output: I1
    '''
    e11 = eps_d[0]
    e22 = eps_d[1]
    I1 = e11 + e22
    return I1

def calc_J2(eps_d):
    '''
    calculate second invariant of the deviatoric part of a strain or stress (used for both)
    input: eps_d = [x11, x22, x12] in Voigt order
    output: J2
    '''
    e11 = eps_d[0]
    e22 = eps_d[1]
    e12 = eps_d[2]

    return ((e11-e22)**2 +e11**2 + e22**2) / 6 + e12**2

def calc_dmg_crit(eps_d,material_params_m):
    '''
    calculate damage criterion (damage starts where it is > 0)
    input:
        eps_d: strain (Voigt), from which J2 and I1 are computed
        eps_c: damage strain of the epoxy under compression (material_params_m[5])
        eps_t: damage strain of the epoxy under tension (material_params_m[6])
    output: dmg_crit
    '''
    eps_c = material_params_m[5]
    eps_t = material_params_m[6]

    I1 = calc_I1(eps_d)
    J2 = calc_J2(eps_d)
    dmg_crit = 6*J2 + 2*I1*(eps_c-eps_t) - 2*eps_c*eps_t
    return dmg_crit


def calc_yield_crit(stress_d,material_params_m):
    '''
    calculate yield criterion (yield starts where it is > 0)
    input:
        stress_d: stress (Voigt), from which J2 and I1 are computed
        sigmay_c: yield strength of the epoxy under compression (material_params_m[7])
        sigmay_t: yield strength of the epoxy under tension (material_params_m[8])
    output: yield_crit
    '''
    sig_c = material_params_m[7]
    sig_t = material_params_m[8]

    I1 = calc_I1(stress_d)
    J2 = calc_J2(stress_d)
    yield_crit = 6*J2 + 2*I1*(sig_c-sig_t) - 2*sig_c*sig_t
    return yield_crit


def calc_tau(eps_cd, C_ss):
    '''
    damage threshold variable tau = sqrt(2 * strain energy)
    input: eps_cd strain (Voigt), C_ss elastic stiffness
    output: tau (0 at zero strain)
    '''
    DE = jnp.dot(C_ss, eps_cd)
    strain_energy = 0.5 * jnp.dot(eps_cd, DE)
    return safe_sqrt(2 * strain_energy)


def calc_G(tau, tau0, material_params_m):
    '''
    damage function G
    input: tau, and tau0 = the value of tau recorded at damage onset
    output: G (set to 0 at zero strain, where tau = 0 and tau0 / tau is 0 / 0)
    '''
    A = material_params_m[2]
    B = material_params_m[3]
    tau_den = jnp.where(tau > 0, tau, 1.0)
    G = 1 - tau0/tau_den*(1-A) - A*jnp.exp(B*(tau0-tau))
    return jnp.where(tau > 0, G, 0.0)


def calc_d_Y(G, Y, d, dt, material_params_m):
    '''
    viscous damage update: d grows while G is above the damage threshold Y, and Y moves toward G.
    Both switches are kinks (the two branches agree at the switch), so AD is exact through them.
    output: updated Y, updated d
    '''
    mu = material_params_m[4]

    # Compute current damage, d
    update_d = jnp.where(G - Y >= 0, d + (mu * dt / (1 + mu * dt)) * (G - Y), d)

    # Compute current damage thresh Y
    curr_damage_thresh = (Y + mu*dt*G) / (1 + mu*dt)
    update_Y = jnp.where(curr_damage_thresh > Y, curr_damage_thresh, Y)

    return update_Y, update_d


def calc_d(Y,d,tau0,dt,material_params_m, eps_cd,C_ss):
    '''
    damage update of the standard model, used when the damage criterion is > 0
    output: updated Y, updated d, tau0
    '''
    tau = calc_tau(eps_cd, C_ss)

    # Record tau0 once, at the first step where the damage criterion is > 0; then it stays constant
    update_tau0 = jax.lax.cond(tau0 == 0,
                        lambda x: tau*0.999,
                        lambda x: tau0,
                        operand=None)

    G = calc_G(tau, update_tau0, material_params_m)
    update_Y, update_d = calc_d_Y(G, Y, d, dt, material_params_m)

    return update_Y, update_d, update_tau0

def calc_von_Mises(stress_cd):
    '''
    calculate von mises stress 
    input: s11,s22,s12 are the stress tensors
    output: von mises stress
    '''    
    s11 = stress_cd[0]
    s22 = stress_cd[1]
    s12 = stress_cd[2]
    return safe_sqrt(s11**2 + s22**2 - s11 * s22 + 3.0 * s12**2)


def calc_H(von_mises,initial_VM,material_params_m):
    '''
    calculate slope of the tangent line to the hardening portion of the material’s constitutive behavior
    input: 
        H_ro, n_ro: Epoxy hardening properties
        initial_VM
        von_mises
    output: H
    '''   
    H_ro = material_params_m[9]
    n_ro = material_params_m[10]

    return H_ro * (initial_VM/von_mises)**n_ro
    
def calc_dfdsigma(stress_cd, von_Mises):
    '''
    calculate gradient of the von Mises yield function
    input: s11,s22,s12 are the stress tensors
    output: dfdsigma
    '''        
    s11 = stress_cd[0]
    s22 = stress_cd[1]
    s12 = stress_cd[2]
    dfdsigma = jnp.array([1/(2*von_Mises)*(2*s11-s22),
                          1/(2*von_Mises)*(2*s22-s11),
                          1/(2*von_Mises)*(6*s12)
                         ])
    return dfdsigma

def calc_temp_tensor(dfdsigma):
    '''
    outer product (or tensor product) of the vector dfdsigma
    '''
    return jnp.outer(dfdsigma, dfdsigma)

# def calc_temp_vector(dfdsigma, Dmat):
#     return jnp.dot(Dmat, dfdsigma)

def calc_temp_scalar(dfdsigma, Dmat):
    # return jnp.dot(dfdsigma, temp_vector)
    return jnp.dot(dfdsigma, jnp.dot(Dmat, dfdsigma))

def calc_Dmat_bar_increment(temp_tensor, Dmat_bar, H, temp_scalar):
    Dmat_bar_increment = jnp.dot(jnp.dot(Dmat_bar, temp_tensor), Dmat_bar)
    correction = Dmat_bar_increment * (-1.0 / (H + temp_scalar))
    return correction

def calc_plastic_increment(stress_cd, vM0, material_params_m, C_ss):
    '''
    plastic tangent increment delta_C, added to C_ss while yielding
    input: stress_cd stress (Voigt), and vM0 = the von Mises stress recorded at yield onset
    output: delta_C
    At zero stress the yield direction dfdsigma is 0 / 0. A placeholder stress keeps the result and its derivative
    finite. The yield criterion is < 0 at zero stress, so the standard and event-resolved updates give this
    increment weight 0 there; the smoothed update gives it weight sigmoid(-1 / alpha), which is small but not 0.
    '''
    nonzero = jnp.any(stress_cd != 0)
    stress_cd = jnp.where(nonzero, stress_cd, jnp.array([1.0, 0.0, 0.0]))
    von_Mises = calc_von_Mises(stress_cd)

    # slope of the tangent line to the hardening portion of the material’s constitutive behavior
    H = calc_H(von_Mises,vM0,material_params_m)

    # gradient of the von Mises yield function
    df_dsigma = calc_dfdsigma(stress_cd,von_Mises)

    # Calculate increment
    temp_tensor = calc_temp_tensor(df_dsigma)
    temp_scalar = calc_temp_scalar(df_dsigma, C_ss)

    return calc_Dmat_bar_increment(temp_tensor,C_ss, H, temp_scalar)


def calc_update_Dmat(material_params_qm, vM0, stress_cd,C_ss):
    '''
    plastic update of the standard model, used when the yield criterion is > 0
    output: vM0, delta_C
    '''
    von_Mises = calc_von_Mises(stress_cd)

    # Record vM0 once, at the first step where the yield criterion is > 0; then it stays constant
    vM0 = jax.lax.cond(vM0 == 0,
                        lambda x: von_Mises,
                        lambda x: vM0,
                        operand=None)

    C_ss_increment = calc_plastic_increment(stress_cd, vM0, material_params_qm, C_ss)

    return vM0, C_ss_increment