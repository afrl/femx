"""
Large-Load Cantilever Beam Bending Benchmark (Euler-Bernoulli with Bending & Torsion)
====================================================================================

Based on the benchmark in:
    Bhamidipati, Whitcomb, & Ballard (2024),
    "Nonlinear Beam based Digital Chain Modeling for 3D-woven Textiles",
    AIAA SciTech 2024-1188 / 2024-2283, Case Study 1.

A cantilever beam of circular cross section is subjected to a large end bending moment
up to M_z = 70.0 N*mm. As the load increases, the beam undergoes large rotations
(subtending ~137 degrees) and rolls up into a deep circular arc.

This benchmark uses the high-level `solve_fiber_mechanics_bvp` pipeline with:
  - `create_fiber_bundle` to generate the fiber fabric
  - `VTMSFiberMaterial` configured with beam properties (E, G, A, Iy, Iz, J)
  - `element_type="beam"`
  - `step_callback` to track the progressive roll-up history across pseudo-time steps

Usage:
    python experiments/benchmarks/beam/LargeLoad_Bending.py
    # or interactively in IPython:
    # %run experiments/benchmarks/beam/LargeLoad_Bending.py
"""

import time
import numpy as np
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp

# Enable 64-bit precision for high-accuracy mechanics
jax.config.update("jax_enable_x64", True)

from fe_jax.boundary_conditions import DirichletBC, NeumannBC
from fe_jax.sparse_linear_solve import SolverOptions, LinearSolverType
from fe_jax.linear_elasticity import BeamDof
from fe_jax.fiber_mechanics import (
    create_fiber_bundle,
    VTMSFiberMaterial,
    solve_fiber_mechanics_bvp,
)


# =============================================================================
# 1. Simulation Parameters (tweak these interactively!)
# =============================================================================
BEAM_LENGTH = 60.0        # Beam length L in mm
DIAMETER = 0.6            # Circular cross section diameter in mm
YOUNGS_MODULUS = 276000.0 # Young's modulus E in MPa (N/mm^2)
POISSON_RATIO = 0.3       # Poisson's ratio nu

N_ELEMENTS = 120          # Number of 2-node beam elements along the length
N_STEPS = 35              # Number of incremental load steps
M_MAX = 70.0              # Maximum applied end bending moment M_z (N*mm)


# =============================================================================
# 2. Section Properties & Analytical Solution Helper
# =============================================================================
def compute_beam_properties(L=BEAM_LENGTH, d=DIAMETER, E=YOUNGS_MODULUS, nu=POISSON_RATIO):
    """Computes geometric and material cross section parameters."""
    G = E / (2.0 * (1.0 + nu))
    A = np.pi * d**2 / 4.0
    Iy = np.pi * d**4 / 64.0
    Iz = Iy
    J = Iy + Iz
    return {
        "L": L,
        "d": d,
        "E": E,
        "nu": nu,
        "G": G,
        "A": A,
        "Iy": Iy,
        "Iz": Iz,
        "J": J,
        "EI": E * Iz,
    }


def exact_circular_arc(s, M, EI):
    """
    Exact nonlinear elastica / circular arc solution for a cantilever with end moment M:
      Curvature kappa = M / EI
      Radius R = 1 / kappa = EI / M
      x(s) = R * sin(s / R)
      y(s) = R * (1 - cos(s / R))
      theta(s) = s / R
    """
    if abs(M) < 1e-12:
        return s, np.zeros_like(s), np.zeros_like(s)
    kappa = M / EI
    R = 1.0 / kappa
    phi = s * kappa
    x = R * np.sin(phi)
    y = R * (1.0 - np.cos(phi))
    return x, y, phi


# =============================================================================
# 3. Main Benchmark Runner (using solve_fiber_mechanics_bvp)
# =============================================================================
def run_large_bending_benchmark(
    L=BEAM_LENGTH,
    d=DIAMETER,
    E=YOUNGS_MODULUS,
    nu=POISSON_RATIO,
    n_elements=N_ELEMENTS,
    n_steps=N_STEPS,
    M_max=M_MAX,
    filename_base=None,
):
    props = compute_beam_properties(L=L, d=d, E=E, nu=nu)
    EI = props["EI"]

    # 1. Create fiber mesh using fiber_mechanics
    fabric = create_fiber_bundle(
        n_elements=[n_elements],
        X0=[(0.0, 0.0, 0.0)],
        XN=[(L, 0.0, 0.0)],
        diameters=d,
    )

    # 2. Material with beam properties
    mat = VTMSFiberMaterial(
        id=0,
        E=E,
        A=props["A"],
        nu=nu,
        G=props["G"],
        Iy=props["Iy"],
        Iz=props["Iz"],
        J=props["J"],
    )

    # 3. Schedule of boundary conditions across pseudo-time steps
    M_targets = np.linspace(M_max / n_steps, M_max, n_steps)
    schedule = []
    for M_val in M_targets:
        bcs = [DirichletBC(index=0, component=c, value=0.0) for c in range(6)]
        bcs.append(NeumannBC(index=n_elements, component=BeamDof.THETA_Z, value=float(M_val)))
        schedule.append(bcs)

    solver_options = SolverOptions(
        linear_solve_type=LinearSolverType.SPSOLVE_PYPARDISO,
        nonlinear_max_iter=10,
        nonlinear_relative_tol=1e-10,
        nonlinear_absolute_tol=1e-8,
    )

    print("=" * 76)
    print("Large-Load Cantilever Beam Bending Benchmark (Bhamidipati et al. 2024)")
    print("Using: solve_fiber_mechanics_bvp(..., element_type='beam')")
    print("=" * 76)
    print(f"Beam Length L    : {L:.1f} mm")
    print(f"Diameter d       : {d:.2f} mm (Area = {props['A']:.4f} mm^2, Iz = {props['Iz']:.4e} mm^4)")
    print(f"Young's Modulus E: {E:.1f} MPa (EI = {EI:.2f} N*mm^2)")
    print(f"Elements         : {n_elements} (DOF count = {(n_elements + 1) * 6})")
    print(f"Load Steps       : {n_steps} up to M_z = {M_max:.1f} N*mm")
    print("-" * 76)
    print(f"{'Step':>4} | {'M_z (N*mm)':>10} | {'FE Tip (X, Y)':>22} | {'Exact Tip (X, Y)':>22} | {'Tip Rot (deg)':>13}")
    print("-" * 76)

    # History storage for plotting
    history = {
        "M_values": [0.0],
        "deformed_shapes": [(fabric.points[:, 0].copy(), fabric.points[:, 1].copy())],
        "tip_x": [L],
        "tip_y": [0.0],
        "tip_theta_z": [0.0],
        "tip_x_exact": [L],
        "tip_y_exact": [0.0],
        "tip_theta_z_exact": [0.0],
        "props": props,
    }

    # Callback to intercept each step of solve_fiber_mechanics_bvp
    def on_step_complete(step_idx, current_vertices, u_total, batches):
        tip_pos = current_vertices[-1]
        tip_x_fe = float(tip_pos[0])
        tip_y_fe = float(tip_pos[1])
        tip_rot_fe = float(u_total[-1, BeamDof.THETA_Z])
        M_val = M_targets[step_idx]

        x_ex, y_ex, th_ex = exact_circular_arc(L, M_val, EI)

        history["M_values"].append(M_val)
        history["deformed_shapes"].append((current_vertices[:, 0].copy(), current_vertices[:, 1].copy()))
        history["tip_x"].append(tip_x_fe)
        history["tip_y"].append(tip_y_fe)
        history["tip_theta_z"].append(tip_rot_fe)
        history["tip_x_exact"].append(x_ex)
        history["tip_y_exact"].append(y_ex)
        history["tip_theta_z_exact"].append(th_ex)

        if (step_idx + 1) % 5 == 0 or step_idx == n_steps - 1 or step_idx == 0:
            print(
                f"{step_idx + 1:>4} | {M_val:>10.2f} | "
                f"({tip_x_fe:>9.2f}, {tip_y_fe:>9.2f}) | "
                f"({x_ex:>9.2f}, {y_ex:>9.2f}) | "
                f"{np.degrees(tip_rot_fe):>11.2f}°"
            )

    t_start = time.time()

    # High-level fiber mechanics BVP solve
    u_total, residual, batches = solve_fiber_mechanics_bvp(
        fabric=fabric,
        materials=[mat],
        boundary_conditions=schedule,
        pseudotime_iters=n_steps,
        solver_options=solver_options,
        element_type="beam",
        step_callback=on_step_complete,
        filename_base = filename_base
    )

    elapsed = time.time() - t_start
    print("-" * 76)
    print(f"Completed {n_steps} steps in {elapsed:.2f} seconds ({elapsed / n_steps * 1000:.1f} ms/step).")

    final_x_err = abs(history["tip_x"][-1] - history["tip_x_exact"][-1]) / history["tip_x_exact"][-1]
    final_y_err = abs(history["tip_y"][-1] - history["tip_y_exact"][-1]) / history["tip_y_exact"][-1]
    print(f"Final Tip Error vs Exact Elastica: X error = {final_x_err:.2%}, Y error = {final_y_err:.2%}")
    print("=" * 76)

    # Extract internal axial force at final step from internal_state (checking membrane locking)
    final_state = np.array(batches[0].internal_state)
    history["final_axial_force"] = float(props["E"] * props["A"]) * final_state[:, 0, 1]
    history["final_reactions"] = final_state[:, 0, 2:14]

    return history


# =============================================================================
# 4. Plotting Routine
# =============================================================================
def plot_xy_plane(ax,history,legend_loc = 'lower left',num_profiles = 8):
    cmap = plt.cm.viridis
    n_shapes = len(history["deformed_shapes"])
    selected_indices = np.linspace(0, n_shapes - 1, min(num_profiles, n_shapes), dtype=int)
    M_values = np.array(history["M_values"])
    props = history["props"]
    EI = props["EI"]
    L = props["L"]
    s_dense = np.linspace(0.0, L, 200)

    for i in selected_indices:
        x_fe, y_fe = history["deformed_shapes"][i]
        M_val = M_values[i]
        color = cmap(i / (n_shapes - 1))

        # FE beam profile
        ax.plot(x_fe, y_fe, "-", color=color, lw=2.2, label=f"M={M_val:.0f} N·mm" if i > 0 else "Undef.")

        # Exact circular arc overlay (dashed)
        if M_val > 0.0:
            x_ex, y_ex, _ = exact_circular_arc(s_dense, M_val, EI)
            ax.plot(x_ex, y_ex, "--", color=color, alpha=0.5, lw=1.2)

    ax.set_xlabel("X Position (mm)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Y Position (mm)", fontsize=11, fontweight="bold")
    ax.set_title("Deformed Beam Profiles (Solid: FE, Dashed: Exact Arc)", fontsize=12, fontweight="bold")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc=legend_loc, fontsize=8, ncol=2, framealpha=0.9)
    
def plot_results(history, save_path="experiments/benchmarks/beam/beam_large_bending.png"):
    """Creates a 4-panel figure comparing FE results against exact theory."""
    props = history["props"]
    EI = props["EI"]
    L = props["L"]
    M_values = np.array(history["M_values"])
    s_dense = np.linspace(0.0, L, 200)

    fig = plt.figure(figsize=(15, 11))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.25)

    # -------------------------------------------------------------------------
    # Panel 1: Deformed Beam Roll-Up Profiles (XY Plane)
    # -------------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 0])
    plot_xy_plane(ax1,history)

    # -------------------------------------------------------------------------
    # Panel 2: Load vs Tip Displacements (X retraction and Y deflection)
    # -------------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    M_dense = np.linspace(0.0, float(M_values[-1]), 100)
    x_ex_curve = []
    y_ex_curve = []
    for m in M_dense:
        x_m, y_m, _ = exact_circular_arc(L, m, EI)
        x_ex_curve.append(x_m)
        y_ex_curve.append(y_m)

    ax2.plot(M_dense, x_ex_curve, "b--", lw=2, label="Exact Tip X (Retraction)")
    ax2.plot(M_values, history["tip_x"], "bo", ms=5, label="FE Tip X")

    ax2.plot(M_dense, y_ex_curve, "r--", lw=2, label="Exact Tip Y (Deflection)")
    ax2.plot(M_values, history["tip_y"], "rs", ms=5, label="FE Tip Y")

    ax2.set_xlabel("Applied Bending Moment $M_z$ (N·mm)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Tip Coordinate (mm)", fontsize=11, fontweight="bold")
    ax2.set_title("Load vs. Tip Displacements (Geometric Nonlinearity)", fontsize=12, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="center right", fontsize=9, framealpha=0.9)

    # -------------------------------------------------------------------------
    # Panel 3: Load vs Tip Rotation
    # -------------------------------------------------------------------------
    ax3 = fig.add_subplot(gs[1, 0])
    rot_ex_deg = [np.degrees(exact_circular_arc(L, m, EI)[2]) for m in M_dense]
    rot_fe_deg = np.degrees(history["tip_theta_z"])

    ax3.plot(M_dense, rot_ex_deg, "g--", lw=2, label="Exact Elastica $\\theta_z = ML / EI$")
    ax3.plot(M_values, rot_fe_deg, "g^", ms=5, label="FE Tip Rotation")

    ax3.axhline(137.1, color="gray", linestyle=":", alpha=0.7, label="~137° at M=70 N·mm")
    ax3.set_xlabel("Applied Bending Moment $M_z$ (N·mm)", fontsize=11, fontweight="bold")
    ax3.set_ylabel("Tip Rotation $\\theta_z$ (degrees)", fontsize=11, fontweight="bold")
    ax3.set_title("Load vs. Tip Slope (Linear Rotation Response)", fontsize=12, fontweight="bold")
    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.legend(loc="upper left", fontsize=9, framealpha=0.9)

    # -------------------------------------------------------------------------
    # Panel 4: Membrane Locking Check (Axial Force Along Length)
    # -------------------------------------------------------------------------
    ax4 = fig.add_subplot(gs[1, 1])
    n_elem = len(history["final_axial_force"])
    x_mid = np.linspace(0.5 * L / n_elem, L - 0.5 * L / n_elem, n_elem)

    ax4.plot(x_mid, history["final_axial_force"], "m.-", lw=1.5, label="Internal Axial Force $N(x)$")
    ax4.axhline(0.0, color="black", linestyle="--", alpha=0.5, label="Pure Bending Theory ($N = 0$)")

    ax4.set_xlabel("Reference Beam Coordinate $X$ (mm)", fontsize=11, fontweight="bold")
    ax4.set_ylabel("Axial Force $N$ (N)", fontsize=11, fontweight="bold")
    ax4.set_title("Membrane Locking Verification ($N \\approx 0$ under Pure Bending)", fontsize=12, fontweight="bold")
    ax4.set_ylim(-0.1, 0.1)
    ax4.grid(True, linestyle=":", alpha=0.6)
    ax4.legend(loc="upper right", fontsize=9, framealpha=0.9)

    plt.suptitle(
        f"Euler-Bernoulli Large-Load Bending Benchmark ($L={L}$ mm, $d={props['d']}$ mm, $M_{{\\max}}={M_values[-1]}$ N·mm)\n"
        f"Executed via fe_jax.fiber_mechanics.solve_fiber_mechanics_bvp",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )

    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"\nPlot saved successfully to: {save_path}")

    try:
        plt.show()
    except Exception:
        pass


# =============================================================================
# 5. Interactive Execution Entry Point
# =============================================================================
if __name__ == "__main__":
    # Run benchmark with default settings using solve_fiber_mechanics_bvp
    sim_history = run_large_bending_benchmark()

    # Generate and display multi-panel plots
    plot_results(sim_history, save_path="experiments/benchmarks/beam/beam_large_bending.png")
