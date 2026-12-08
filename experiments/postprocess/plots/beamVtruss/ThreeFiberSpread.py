from fe_jax.diagnostic_tools import get_pseudo_steps, get_num_nonlinear_solves, get_residuals_at_nonlinear_level, plot_Jac_cond
import numpy as np
import matplotlib.pyplot as plt
from fe_jax.paths import get_output
import h5py

beam_file = h5py.File('debug/beam/ThreeFiberSpread.h5')
truss_file = h5py.File('debug/truss/ThreeFiberSpread.h5')

def plot_nonlinear_steps(
    beam_file=beam_file,
    truss_file=truss_file
):
    plt.close()
    plt.figure(figsize=(8,4))
    time_steps = get_pseudo_steps(beam_file)
    beam_steps = get_num_nonlinear_solves(beam_file)
    beam_avg = np.average(beam_steps)
    truss_steps = get_num_nonlinear_solves(truss_file)
    truss_avg = np.average(truss_steps)
    plt.plot(beam_steps,marker='d',label='beam')
    plt.plot([time_steps[0],time_steps[-1]],[beam_avg]*2,color='tab:blue',label = f'average ({beam_avg:0.2f})',linestyle='dashed')
    plt.plot(truss_steps,marker='d',label='truss')
    plt.plot([time_steps[0],time_steps[-1]],[truss_avg]*2,color='tab:orange',label = f'average ({truss_avg:0.2f})',linestyle='dashed')
    plt.xlabel('incremental load')
    plt.ylabel('number of nonlinear solves')
    plt.title('Nonlinear solves per incremental load for 3 fiber spread')
    plt.legend()
    plt.tight_layout()
    plt.savefig(get_output('beamVtruss/ThreeFiberSpread/num_nonlinear_solvers.png'),dpi=600)
    plt.close()

def plot_residuals(
    beam_file=beam_file,
    truss_file=truss_file
):
    def plot_residual_per_nonlinear_solve(ax,nl_steps,R):
        c_start = 0
        C = np.cumsum(nl_steps)
        for c_end in C:
            ax.semilogy(R[c_start:c_end])
            c_start = c_end
        ax.set_xlabel('nonlinear solve')
        ax.set_ylabel('residual L2 norm')
    ps_beam,  nl_beam,  R_beam  = get_residuals_at_nonlinear_level(beam_file)
    ps_truss, nl_truss, R_truss = get_residuals_at_nonlinear_level(truss_file)

    plt.close()
    fig = plt.figure(figsize = (8,4))
    gs = fig.add_gridspec(2,2, hspace=0.55, wspace=0.25)

    ax1 = fig.add_subplot(gs[0,:])
    ax1.semilogy(R_beam,  label = 'beam')
    ax1.semilogy(R_truss, label = 'beam')
    ax1.set_xlabel('cumulative nonlinear solves')
    ax1.set_ylabel('residual L2 norm')
    ax1.set_title('residual across all solves for 3 fiber spread')
    ax1.legend()

    y_max = max(R_beam.max(),R_truss.max())
    y_min = min(R_beam.min(),R_truss.min())
    x_max = max(nl_beam.max(),nl_truss.max())


    ax2 = fig.add_subplot(gs[1,0])
    plot_residual_per_nonlinear_solve(ax2,nl_beam,R_beam)
    ax2.set_title('beam elements')
    ax2.set_xlim(0,x_max)
    ax2.set_ylim(y_min,y_max)

    ax3 = fig.add_subplot(gs[1,1])
    plot_residual_per_nonlinear_solve(ax3,nl_truss,R_truss)
    ax3.set_title('truss elements')
    ax3.set_xlim(0,x_max)
    ax3.set_ylim(y_min,y_max)

    plt.savefig(get_output('beamVtruss/ThreeFiberSpread/residuals.png'),dpi=600)
    plt.close()
    
def plot_Jacobian_condition(db_file,cond_metric=1,dense=False):
    plt.close()
    fig, ax = plt.subplots()
    plot_Jac_cond(beam_file, color = 'tab:blue',label = 'beam',ax=ax, cond_metric=cond_metric,dense=dense)
    plot_Jac_cond(truss_file, color = 'tab:orange',label = 'truss',ax=ax, cond_metric=cond_metric,dense=dense)
    ax.legend()
    plt.savefig(get_output('beamVtruss/ThreeFiberSpread/condition_number.png'),dpi=600)