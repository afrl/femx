"""Isolated-Process Single-GPU Scaling Orchestrator (Example 11).

Spawns each small-to-moderate 3D scaling benchmark (< 1M DOFs on a 6 GiB laptop GPU;
note that truly "large" meshes are on the order of tens of millions of DOFs) in a
fresh, strictly sequential isolated Python subprocess with ``XLA_PYTHON_CLIENT_PREALLOCATE=false``,
honoring ``XLA_PYTHON_CLIENT_MEM_FRACTION`` from the environment when set (or ``--mem-fraction``,
defaulting to ``0.45`` under ``--quick`` and ``0.92`` for standalone full-scale runs).

Outputs (full mode or when ``--json-out`` / ``--fig-out`` are explicitly specified):
  - ``examples/11_single_gpu_scaling/scaling_results.json``
  - ``examples/11_single_gpu_scaling/figures/scaling_summary.png``
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures"
RESULTS_PATH = HERE / "scaling_results.json"


def run_isolated_case(
    script_name: str,
    cli_args: list[str],
    *,
    mem_fraction: str | None = None,
) -> dict[str, object]:
    script_path = HERE / script_name
    env = os.environ.copy()
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    resolved_mem = (
        mem_fraction
        if mem_fraction is not None
        else (os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION") or "0.92")
    )
    env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = str(resolved_mem)
    env["MPLBACKEND"] = "Agg"

    with tempfile.NamedTemporaryFile(
        prefix="femx_scale_", suffix=".json", delete=False
    ) as tmp:
        json_tmp = Path(tmp.name)

    try:
        cmd = [sys.executable, str(script_path), *cli_args, "--json-out", str(json_tmp)]
        proc = subprocess.run(cmd, env=env, check=True, text=True, capture_output=True)
        if proc.stdout.strip():
            print(proc.stdout.strip(), flush=True)
        data = json.loads(json_tmp.read_text(encoding="utf-8"))
        return data
    except subprocess.CalledProcessError as exc:
        print(f"Subprocess FAILED: {' '.join(exc.cmd)}", file=sys.stderr)
        if exc.stdout:
            print(exc.stdout, file=sys.stderr)
        if exc.stderr:
            print(exc.stderr, file=sys.stderr)
        raise
    finally:
        if json_tmp.exists():
            json_tmp.unlink()


def plot_scaling_summary(results: dict[str, list[dict[str, object]]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), constrained_layout=True)

    comp = results["composite_3d"]
    csr_rows = [r for r in comp if r["operator"] == "csr"]
    mf_rows = [r for r in comp if r["operator"] == "matrix_free"]

    # Panel (a): 3D Composite Peak GPU VRAM (CSR vs Matrix-Free)
    ax = axes[0, 0]
    ax.plot(
        [int(r["n_dofs"]) * 1e-3 for r in csr_rows],
        [float(r["jax_peak_vram_mib"]) for r in csr_rows],
        "o-",
        lw=2.3,
        ms=6,
        color="#d62728",
        label="Assembled CSR (ELLPACK PCG)",
    )
    ax.plot(
        [int(r["n_dofs"]) * 1e-3 for r in mf_rows],
        [float(r["jax_peak_vram_mib"]) for r in mf_rows],
        "s-",
        lw=2.3,
        ms=6,
        color="#1f77b4",
        label="Matrix-Free (Lean Block-Jacobi PCG)",
    )
    ax.set_title("(a) 3D Halpin-Tsai Composite: Peak JAX GPU VRAM")
    ax.set_xlabel("Degrees of Freedom [$\\times 10^3$]")
    ax.set_ylabel("Peak JAX GPU Memory [MiB]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    # Panel (b): 3D Composite Steady-State Solve Wall Time
    ax = axes[0, 1]
    ax.loglog(
        [int(r["n_dofs"]) for r in csr_rows],
        [float(r["solve_time_s"]) for r in csr_rows],
        "o-",
        lw=2.3,
        ms=6,
        color="#d62728",
        label="Assembled CSR PCG",
    )
    ax.loglog(
        [int(r["n_dofs"]) for r in mf_rows],
        [float(r["solve_time_s"]) for r in mf_rows],
        "s-",
        lw=2.3,
        ms=6,
        color="#1f77b4",
        label="Matrix-Free PCG (up to 823k DOFs)",
    )
    ax.set_title("(b) 3D Halpin-Tsai Composite: Steady-State GPU Solve Time")
    ax.set_xlabel("Degrees of Freedom (log scale)")
    ax.set_ylabel("Steady-State Solve Time [s]")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=9)

    # Panel (c): 3D Nonlinear ML Hyperelastic Newton Iterations
    nl_rows = results["nonlinear_ml_hyperelastic"]
    ax = axes[1, 0]
    x_pos = np.arange(len(nl_rows))
    w = 0.35
    ax.bar(
        x_pos - 0.5 * w,
        [int(r["iterations_zero_init"]) for r in nl_rows],
        width=w,
        color="#7f7f7f",
        label="Zero Initial Guess",
    )
    ax.bar(
        x_pos + 0.5 * w,
        [int(r["iterations"]) for r in nl_rows],
        width=w,
        color="#2ca02c",
        label="ML Linear-Surrogate Initializer",
    )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(
        [f"{r['mesh_shape']}\n({max(1, int(r['n_dofs'])//1000)}k DOFs)" for r in nl_rows],
        fontsize=8.5,
    )
    ax.set_ylabel("Newton-Raphson Iterations")
    ax.set_title("(c) 3D Finite-Strain ML Hyperelastic: Newton Iteration Savings")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=9)

    # Panel (d): 3D Nonlinear ML Hyperelastic Solve Wall Time (Zero Init vs ML Init)
    ax = axes[1, 1]
    dofs_nl = [int(r["n_dofs"]) * 1e-3 for r in nl_rows]
    ax.plot(
        dofs_nl,
        [float(r["solve_time_zero_init_s"]) for r in nl_rows],
        "o--",
        lw=2.2,
        ms=6,
        color="#7f7f7f",
        label="Zero-Init Newton-PCG [s]",
    )
    ax.plot(
        dofs_nl,
        [float(r["solve_time_s"]) for r in nl_rows],
        "s-",
        lw=2.3,
        ms=6,
        color="#2ca02c",
        label="ML-Surrogate-Init Total [s]",
    )
    ax.set_title("(d) 3D Finite-Strain ML Hyperelastic: End-to-End Solve Time")
    ax.set_xlabel("Degrees of Freedom [$\\times 10^3$]")
    ax.set_ylabel("Wall-Clock Solve Time [s]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def print_markdown_tables(results: dict[str, list[dict[str, object]]]) -> None:
    print("\n" + "=" * 88)
    print("SUMMARY TABLE 1: 3D Halpin-Tsai Composite Elasticity (CSR vs Matrix-Free)")
    print("=" * 88)
    print(
        f"{'Operator':12s} | {'Mesh':9s} | {'DOFs':>9s} | {'Iters':>5s} | "
        f"{'Solve [s]':>9s} | {'JAX VRAM [MiB]':>14s} | {'Host RSS [MiB]':>14s}"
    )
    print("-" * 88)
    for r in results["composite_3d"]:
        print(
            f"{str(r['operator']):12s} | {str(r['mesh_shape']):9s} | {int(r['n_dofs']):9,d} | "
            f"{int(r['iterations']):5d} | {float(r['solve_time_s']):9.4f} | "
            f"{float(r['jax_peak_vram_mib']):14.2f} | {float(r['host_rss_mib']):14.2f}"
        )

    print("\n" + "=" * 88)
    print("SUMMARY TABLE 2: 3D Finite-Strain ML Hyperelasticity + MLSolverInitializer")
    print("=" * 88)
    print(
        f"{'Mesh':9s} | {'DOFs':>9s} | {'Zero Iters':>10s} | {'ML Iters':>8s} | "
        f"{'Zero [s]':>8s} | {'ML [s]':>8s} | {'JAX VRAM [MiB]':>14s}"
    )
    print("-" * 88)
    for r in results["nonlinear_ml_hyperelastic"]:
        print(
            f"{str(r['mesh_shape']):9s} | {int(r['n_dofs']):9,d} | "
            f"{int(r['iterations_zero_init']):10d} | {int(r['iterations']):8d} | "
            f"{float(r['solve_time_zero_init_s']):8.4f} | {float(r['solve_time_s']):8.4f} | "
            f"{float(r['jax_peak_vram_mib']):14.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run compact smoke-check mesh levels without overwriting tracked full-scale artifacts.",
    )
    parser.add_argument(
        "--mem-fraction",
        type=str,
        default=None,
        help="Explicit XLA_PYTHON_CLIENT_MEM_FRACTION for child processes (honors env var if unset; defaults to 0.45 in --quick, else 0.92).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional output path for JSON scaling metrics.",
    )
    parser.add_argument(
        "--fig-out",
        type=Path,
        default=None,
        help="Optional output path for PNG scaling summary figure.",
    )
    args = parser.parse_args()

    if args.mem_fraction is not None:
        mem_fraction = str(args.mem_fraction)
    elif os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION"):
        mem_fraction = os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"]
    elif args.quick:
        mem_fraction = "0.45"
    else:
        mem_fraction = "0.92"

    if args.quick:
        comp_csr_sizes = (8, 12)
        comp_mf_sizes = (8, 14)
        nl_sizes = (6, 10)
    else:
        comp_csr_sizes = (16, 28, 40)
        comp_mf_sizes = (20, 36, 52, 64)
        nl_sizes = (12, 20, 28, 36)

    t0 = time.perf_counter()
    print("=" * 88)
    print(
        f"Example 11: Isolated-Process Single-GPU Scaling Suite (mode={'quick' if args.quick else 'full'})"
    )
    print(
        f"Each case executes sequentially in a fresh subprocess (XLA_PYTHON_CLIENT_MEM_FRACTION={mem_fraction})"
    )
    print("=" * 88, flush=True)

    comp_results: list[dict[str, object]] = []
    for n in comp_csr_sizes:
        comp_results.append(
            run_isolated_case(
                "scale_3d_heterogeneous_composite.py",
                ["--n", str(n), "--operator", "csr"],
                mem_fraction=mem_fraction,
            )
        )
    for n in comp_mf_sizes:
        comp_results.append(
            run_isolated_case(
                "scale_3d_heterogeneous_composite.py",
                ["--n", str(n), "--operator", "matrix_free"],
                mem_fraction=mem_fraction,
            )
        )

    nl_results: list[dict[str, object]] = []
    for n in nl_sizes:
        nl_results.append(
            run_isolated_case(
                "scale_nonlinear_ml_initialized_hyperelastic.py",
                ["--n", str(n)],
                mem_fraction=mem_fraction,
            )
        )

    elapsed = time.perf_counter() - t0
    payload = {
        "suite": "femx_11_single_gpu_scaling",
        "mode": "quick" if args.quick else "full",
        "total_wall_time_s": round(elapsed, 3),
        "isolated_subprocess_env": {
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
            "XLA_PYTHON_CLIENT_MEM_FRACTION": mem_fraction,
        },
        "composite_3d": comp_results,
        "nonlinear_ml_hyperelastic": nl_results,
    }

    summary_map = {
        "composite_3d": comp_results,
        "nonlinear_ml_hyperelastic": nl_results,
    }
    print_markdown_tables(summary_map)

    if args.quick and args.json_out is None and args.fig_out is None:
        with tempfile.TemporaryDirectory(prefix="femx_scaling_quick_") as tmp_dir:
            tmp_json = Path(tmp_dir) / "scaling_results_quick.json"
            tmp_fig = Path(tmp_dir) / "scaling_summary_quick.png"
            tmp_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            plot_scaling_summary(summary_map, tmp_fig)
        print(
            "\nQuick mode verified JSON + PNG generation in ephemeral temp directory "
            "(tracked scaling_results.json and figures/scaling_summary.png left untouched)."
        )
    else:
        json_out = (
            args.json_out
            if args.json_out is not None
            else (
                Path(tempfile.gettempdir()) / "femx_scaling_quick_results.json"
                if args.quick
                else RESULTS_PATH
            )
        )
        fig_out = (
            args.fig_out
            if args.fig_out is not None
            else (
                Path(tempfile.gettempdir()) / "femx_scaling_quick_summary.png"
                if args.quick
                else FIG_DIR / "scaling_summary.png"
            )
        )
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        plot_scaling_summary(summary_map, fig_out)
        print(f"\nSaved JSON metrics to {json_out}")
        print(f"Saved scaling summary figure to {fig_out}")

    print(f"Total suite wall time: {elapsed:.2f} s")


if __name__ == "__main__":
    main()
