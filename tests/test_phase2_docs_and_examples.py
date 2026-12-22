"""Black-box acceptance and regression tests for Phase 2 R3 & R4 (Milestone 4):
- R3: Comprehensive documentation inventory, relative link integrity, zero stale/hallucinated
  symbols, and explicit feature-combination compatibility matrix (`Supported`, `Restricted`,
  `Not Supported`).
- R4: Turnkey execution of Phase 2 runnable examples (`14`–`18`), Phase 1 example import/smoke
  integrity (`01`–`13`), and quantitative head-to-head verification of the Polymer Matrix
  Composite (PMC) microscale discrete cohesive-XFEM vs. continuum damage-plasticity comparison.
"""

from __future__ import annotations

import ast
import importlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import pytest

import femx as fx

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = REPO_ROOT / "docs"
EXAMPLES_DIR = REPO_ROOT / "examples"

DOC_FILES = (
    REPO_ROOT / "README.md",
    DOCS_DIR / "FEATURES_AND_LIMITATIONS.md",
    DOCS_DIR / "theory.md",
    DOCS_DIR / "ARCHITECTURE_AND_ASSESSMENT.md",
    DOCS_DIR / "DISTRIBUTED_DOMAIN_DECOMPOSITION.md",
    EXAMPLES_DIR / "README.md",
)

FORBIDDEN_HALLUCINATED_SYMBOLS = (
    "ParametricBasisSpace",
    "NNInitializer",
    "MindlinPlatePhysics",
    "ShellPhysics",
)

EXPECTED_EXAMPLE_DIRS = (
    "01_cantilever_2d",
    "02_plate_hole_orthotropic",
    "03_cantilever_3d",
    "04_hyperelastic_cook",
    "05_heat_anisotropic",
    "06_custom_physics_ad",
    "07_composite_elastoplastic_inclusion",
    "08_heterogeneous_ml_mechanics",
    "09_composite_damage_cohesive",
    "10_structural_beams_and_trusses",
    "11_single_gpu_scaling",
    "12_ml_learned_quadrature",
    "13_mixed_grids_and_top_level_jit",
    "14_hp_amr_and_state_projection",
    "15_xfem_interfaces_and_incremental_reuse",
    "16_evolving_cohesive_xfem_cracks",
    "17_pmc_microscale_discrete_damage_plasticity",
    "18_pmc_microscale_continuum_vs_discrete_comparison",
)

PHASE2_EXAMPLE_DIRS = EXPECTED_EXAMPLE_DIRS[13:]

_MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _strip_fenced_code_blocks(md_text: str) -> str:
    """Remove triple-backtick code blocks before scanning prose markdown links."""
    out_lines: list[str] = []
    in_fence = False
    for line in md_text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if not in_fence:
            out_lines.append(line)
    return "\n".join(out_lines)


def _assert_all_json_numbers_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float) or isinstance(obj, int) and not isinstance(obj, bool):
        assert math.isfinite(float(obj)), f"Non-finite numeric value {obj!r} at {path}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_json_numbers_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _assert_all_json_numbers_finite(v, f"{path}[{idx}]")


def _run_example_subprocess(script_path: Path, timeout_s: int = 480) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.25")
    return subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )


# ---------------------------------------------------------------------------
# 1. R3 Documentation Completeness, Relative Links, & Compatibility Matrix
# ---------------------------------------------------------------------------


def test_r3_documentation_files_exist_valid_links_and_zero_hallucinated_symbols() -> None:
    """Verify all 6 required documentation files exist, are substantive, contain valid
    internal relative file links, and never mention stale/hallucinated class names.
    """
    for doc_path in DOC_FILES:
        assert doc_path.is_file(), f"Missing required documentation file: {doc_path}"
        text = doc_path.read_text(encoding="utf-8")
        assert len(text.strip()) > 600, f"Documentation file is unexpectedly short: {doc_path}"

        for bad_sym in FORBIDDEN_HALLUCINATED_SYMBOLS:
            assert bad_sym not in text, (
                f"Hallucinated/stale symbol {bad_sym!r} found in {doc_path}"
            )

        prose = _strip_fenced_code_blocks(text)
        for raw_target in _MD_LINK_RE.findall(prose):
            target = raw_target.strip().split()[0]
            if (
                not target
                or target.startswith("#")
                or target.startswith(("http://", "https://", "mailto:"))
            ):
                continue
            rel_part = target.split("#", 1)[0]
            if not rel_part:
                continue
            resolved = (doc_path.parent / rel_part).resolve()
            assert resolved.exists(), (
                f"Broken relative markdown link {raw_target!r} in {doc_path} -> {resolved}"
            )


def test_r3_features_and_limitations_comprehensive_inventory_and_compatibility_matrix() -> None:
    """Verify `docs/FEATURES_AND_LIMITATIONS.md` and `README.md` cover all major Phase 1
    and Phase 2 features and explicitly state feature-combination compatibility & limitations.
    """
    feat_doc = (DOCS_DIR / "FEATURES_AND_LIMITATIONS.md").read_text(encoding="utf-8")
    readme_doc = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    theory_doc = (DOCS_DIR / "theory.md").read_text(encoding="utf-8")
    arch_doc = (DOCS_DIR / "ARCHITECTURE_AND_ASSESSMENT.md").read_text(encoding="utf-8")
    dist_doc = (DOCS_DIR / "DISTRIBUTED_DOMAIN_DECOMPOSITION.md").read_text(encoding="utf-8")

    # Cross-links to FEATURES_AND_LIMITATIONS.md from README & companion docs:
    assert "FEATURES_AND_LIMITATIONS.md" in readme_doc
    assert "FEATURES_AND_LIMITATIONS.md" in theory_doc
    assert "FEATURES_AND_LIMITATIONS.md" in arch_doc
    assert "FEATURES_AND_LIMITATIONS.md" in dist_doc

    required_symbols_in_guide = (
        # Phase 1 + Phase 2 AMR & State Projections (R1)
        "AdaptiveMesh",
        "build_hp_constraints",
        "kelly_error_estimator",
        "zz_error_estimator",
        "estimate_hp_smoothness",
        "transfer_solution",
        "transfer_state",
        "transfer_xfem_state",
        "transfer_distributed_state",
        "sanitize_projected_state",
        # Phase 1 + Phase 2 XFEM & Evolving Cohesive Cracks (R2)
        "XFEMSpace",
        "XFEMProblem",
        "HeavisideEnrichment",
        "CohesiveHeavisideEnrichment",
        "RidgeEnrichment",
        "CrackTipBranchEnrichment",
        "BimaterialPhysics",
        "InterfaceJumpContribution",
        "NitscheInterfaceContribution",
        "XFEMCohesiveContribution",
        "EvolvingCrack2D",
        "EvolvingCrack3D",
        "CrackPropagationConfig",
        "EvolvingCohesiveCrackProblem",
        "DistributedEvolvingCohesiveCrackProblem",
        # Changing-DoF & Distributed
        "IncrementalProblem",
        "DistributedIncrementalProblem",
        "DistributedAdaptiveProblem",
        "DistributedXFEMSpace",
        # Constitutive, Composite, Cohesive, Structural, & ML
        "RegionPhysics",
        "OrthotropicPlasticity",
        "SunChenCompositePlasticity",
        "TsaiWuPlasticity",
        "ChennieMatrixDamage",
        "CompositeContinuumDamage",
        "IsotropicContinuumDamage",
        "CohesiveInterface",
        "BilinearCohesiveLaw",
        "MLConstitutiveModel",
        "TrialBasis",
        "HierarchicalTestBasis",
        "LearnedQuadrature",
        "MLSolverInitializer",
        "Beam3DPhysics",
        "TrussPhysics",
    )
    for sym in required_symbols_in_guide:
        assert sym in feat_doc, f"Missing capability symbol {sym!r} in docs/FEATURES_AND_LIMITATIONS.md"

    # Compatibility matrix categories & all 8 limitation topics from SPEC.md Section 5.1.3:
    for category in ("Supported", "Restricted", "Not Supported"):
        assert category in feat_doc, f"Missing compatibility matrix category {category!r}"

    for topic_keyword in (
        "plane_strain",
        "plane_stress",
        "PeriodicBC",
        "gmres",
        "branching",
        "petsc",
        "differentiable_solve",
        "condense_interior",
    ):
        assert topic_keyword in feat_doc, (
            f"Missing required combination-limitation discussion keyword {topic_keyword!r}"
        )


def test_r3_readme_phase2_quickstart_blocks_and_collinear_crack_limitation() -> None:
    """Regression check (Reviewer Shard 4):
    1. Every ```python block in `README.md` parses cleanly, and the Phase 2
       `EvolvingCohesiveCrackProblem` Quick-Start block constructs with `n_enr_dofs > 0`
       and keeps `crack_extended is False` on its initial sub-threshold step (`0.01`).
    2. `docs/FEATURES_AND_LIMITATIONS.md` explicitly documents the collinear mesh-edge /
       grid-line restriction for unfitted XFEM cracks and points to `insert_cohesive_interface`.
    """
    readme_doc = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    feat_doc = (DOCS_DIR / "FEATURES_AND_LIMITATIONS.md").read_text(encoding="utf-8")

    # 1. Verify collinear mesh-edge/grid-line unfitted crack limitation & fitted alternative:
    feat_lower = feat_doc.lower()
    assert "insert_cohesive_interface" in feat_doc
    assert any(
        term in feat_lower
        for term in ("collinear", "grid-line", "grid line", "mesh-edge", "mesh edge")
    ), (
        "docs/FEATURES_AND_LIMITATIONS.md must document the collinear mesh-edge/grid-line "
        "restriction for unfitted XFEM cracks alongside `insert_cohesive_interface`."
    )

    # 2. Extract and syntax-check all ```python blocks in README.md, and smoke-run Phase 2 blocks:
    py_blocks = re.findall(r"```python\s*\n(.*?)```", readme_doc, flags=re.DOTALL)
    assert len(py_blocks) >= 5, f"Expected >= 5 python blocks in README.md, found {len(py_blocks)}"

    found_ecp_block = False
    found_amr_block = False
    for idx, code in enumerate(py_blocks):
        tree = ast.parse(code, filename=f"README.md:block_{idx}")
        if "EvolvingCohesiveCrackProblem" in code:
            found_ecp_block = True
            # Execute setup statements prior to full multi-step `solve_load_steps`, then run step(0.01):
            setup_stmts = [
                stmt
                for stmt in tree.body
                if "solve_load_steps" not in ast.unparse(stmt)
            ]
            setup_mod = ast.Module(body=setup_stmts, type_ignores=[])
            ns: dict[str, Any] = {}
            exec(compile(setup_mod, f"README.md:ecp_block_{idx}", "exec"), ns)
            ecp = ns["ecp"]
            assert int(ecp.space.n_enr_dofs) > 0, (
                f"README EvolvingCohesiveCrackProblem quick-start has 0 enriched DOFs!"
            )
            res0 = ecp.step(
                0.01,
                solver=fx.SolverConfig(
                    method="gmres", preconditioner="block_jacobi", line_search=True
                ),
            )
            assert bool(res0.solution.solver_info.converged)
            assert res0.crack_extended is False
        elif "AdaptiveMesh" in code and "OrthotropicPlasticity" in code:
            found_amr_block = True
            setup_stmts = [
                stmt
                for stmt in tree.body
                if ".solve(" not in ast.unparse(stmt)
                and "kelly_error_estimator" not in ast.unparse(stmt)
                and "estimate_hp_smoothness" not in ast.unparse(stmt)
                and "mark_hp_elements" not in ast.unparse(stmt)
                and ".adapt(" not in ast.unparse(stmt)
            ]
            setup_mod = ast.Module(body=setup_stmts, type_ignores=[])
            ns_amr: dict[str, Any] = {}
            exec(compile(setup_mod, f"README.md:amr_block_{idx}", "exec"), ns_amr)
            assert ns_amr["ip"].state is not None

    assert found_ecp_block and found_amr_block


# ---------------------------------------------------------------------------
# 2. R4 Example Directory Structure, AST/Import Hygiene, & Phase 1 Smoke Check
# ---------------------------------------------------------------------------


def test_r4_all_18_example_directories_syntax_imports_and_phase1_smoke() -> None:
    """Verify examples `01_*` through `18_*` exist with `README.md` + `run.py`, parse
    cleanly with valid `femx` imports, are indexed in `README.md` & `examples/README.md`,
    and pass a live Phase 1 execution smoke check (`01_cantilever_2d`).
    """
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    ex_readme_text = (EXAMPLES_DIR / "README.md").read_text(encoding="utf-8")

    for ex_name in EXPECTED_EXAMPLE_DIRS:
        ex_dir = EXAMPLES_DIR / ex_name
        assert ex_dir.is_dir(), f"Missing example directory: {ex_dir}"
        ex_doc = ex_dir / "README.md"
        assert ex_doc.is_file() and len(ex_doc.read_text(encoding="utf-8").strip()) > 150, (
            f"Missing or empty README.md in {ex_dir}"
        )

        script = (
            ex_dir / "run_scaling.py"
            if (ex_name == "11_single_gpu_scaling" and not (ex_dir / "run.py").exists())
            else ex_dir / "run.py"
        )
        assert script.is_file(), f"Missing entrypoint script in {ex_dir}"
        src = script.read_text(encoding="utf-8")
        for bad_sym in FORBIDDEN_HALLUCINATED_SYMBOLS:
            assert bad_sym not in src, f"Hallucinated symbol {bad_sym!r} in {script}"

        tree = ast.parse(src, filename=str(script))
        # Verify every `import femx...` / `from femx... import ...` resolves cleanly!
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "femx" or alias.name.startswith("femx."):
                        importlib.import_module(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module and (
                node.module == "femx" or node.module.startswith("femx.")
            ):
                mod = importlib.import_module(node.module)
                for alias in node.names:
                    if alias.name != "*":
                        assert hasattr(mod, alias.name), (
                            f"{script}: `{node.module}.{alias.name}` no longer importable!"
                        )

        assert ex_name in readme_text, f"{ex_name} not listed in top-level README.md"
        assert ex_name in ex_readme_text, f"{ex_name} not listed in examples/README.md"

    # Fast live execution smoke check on a Phase 1 example (`01_cantilever_2d`),
    # snapshotting & restoring `figures/*` so tracked Phase 1 PNGs stay 100% clean in git!
    fig01_dir = EXAMPLES_DIR / "01_cantilever_2d" / "figures"
    pre_existing_figs: dict[Path, bytes] = (
        {p: p.read_bytes() for p in fig01_dir.iterdir() if p.is_file()}
        if fig01_dir.is_dir()
        else {}
    )
    try:
        proc_01 = _run_example_subprocess(EXAMPLES_DIR / "01_cantilever_2d" / "run.py", timeout_s=120)
        assert proc_01.returncode == 0, (
            f"Phase 1 smoke example 01_cantilever_2d failed (rc={proc_01.returncode}):\n"
            f"STDOUT:\n{proc_01.stdout}\nSTDERR:\n{proc_01.stderr}"
        )
    finally:
        if fig01_dir.is_dir():
            for p in list(fig01_dir.iterdir()):
                if p.is_file() and p not in pre_existing_figs:
                    p.unlink()
            for p, raw_bytes in pre_existing_figs.items():
                p.write_bytes(raw_bytes)


# ---------------------------------------------------------------------------
# 3. End-to-End Execution of All Phase 2 Examples (`14`–`18`) & PMC Comparison
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("example_name", PHASE2_EXAMPLE_DIRS)
def test_r4_phase2_examples_execute_end_to_end_and_generate_figures(example_name: str) -> None:
    """Execute each Phase 2 example `14_*`..`18_*` end-to-end via subprocess, verifying
    exit code 0, non-empty quantitative stdout without NaNs, and valid PNG figures.
    """
    ex_dir = EXAMPLES_DIR / example_name
    run_py = ex_dir / "run.py"
    assert run_py.is_file(), f"Missing {run_py}"

    proc = _run_example_subprocess(run_py, timeout_s=540)
    assert proc.returncode == 0, (
        f"Example {example_name} exited with code {proc.returncode}:\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert len(proc.stdout.strip()) > 80, f"Example {example_name} produced empty/minimal stdout"
    assert "Traceback (most recent call last)" not in proc.stdout
    assert "Traceback (most recent call last)" not in proc.stderr
    assert not re.search(r"\bnan\b", proc.stdout, flags=re.IGNORECASE), (
        f"NaN detected in stdout of {example_name}:\n{proc.stdout}"
    )

    fig_dir = ex_dir / "figures"
    assert fig_dir.is_dir(), f"Example {example_name} did not create figures/ directory"
    png_files = sorted(fig_dir.glob("*.png"))
    assert len(png_files) >= 1, f"Example {example_name} generated zero PNG figures in {fig_dir}"
    for png in png_files:
        data = png.read_bytes()
        assert len(data) > 5_000, f"Figure {png} is suspiciously small ({len(data)} bytes)"
        assert data[:8] == _PNG_MAGIC, f"Figure {png} does not have a valid PNG header"


def test_r4_pmc_microscale_discrete_vs_continuum_quantitative_comparison() -> None:
    """Verify quantitative physical invariants and head-to-head consistency between
    Example 17 (microscale discrete cohesive XFEM + Raghava matrix plasticity) and
    Example 18 (microscale continuum ChennieMatrixDamage + Ramberg-Osgood plasticity).
    """
    disc_json = (
        EXAMPLES_DIR
        / "17_pmc_microscale_discrete_damage_plasticity"
        / "figures"
        / "pmc_discrete_metrics.json"
    )
    comp_json = (
        EXAMPLES_DIR
        / "18_pmc_microscale_continuum_vs_discrete_comparison"
        / "figures"
        / "pmc_comparison_metrics.json"
    )

    if not disc_json.is_file():
        p17 = _run_example_subprocess(
            EXAMPLES_DIR / "17_pmc_microscale_discrete_damage_plasticity" / "run.py", timeout_s=540
        )
        assert p17.returncode == 0, f"Ex 17 failed:\n{p17.stderr}"
    if not comp_json.is_file():
        p18 = _run_example_subprocess(
            EXAMPLES_DIR / "18_pmc_microscale_continuum_vs_discrete_comparison" / "run.py", timeout_s=540
        )
        assert p18.returncode == 0, f"Ex 18 failed:\n{p18.stderr}"

    disc = json.loads(disc_json.read_text(encoding="utf-8"))
    comp = json.loads(comp_json.read_text(encoding="utf-8"))
    cont = comp["continuum"]

    # 1. Every numeric metric across both JSON summaries MUST be finite (zero NaN/Inf):
    _assert_all_json_numbers_finite(disc, "pmc_discrete_metrics")
    _assert_all_json_numbers_finite(comp, "pmc_comparison_metrics")

    # 2. Matched RVE geometry, fiber volume fraction, moduli, and intrinsic fracture energy:
    assert math.isclose(disc["L_um"], 10.0, rel_tol=1e-12)
    assert math.isclose(cont["L_um"], 10.0, rel_tol=1e-12)
    assert math.isclose(disc["R_f_um"], 3.78, rel_tol=1e-12)
    assert math.isclose(cont["R_f_um"], 3.78, rel_tol=1e-12)
    assert 0.40 <= float(disc["V_f_mesh"]) <= 0.48
    assert math.isclose(disc["E_f_mpa"], 230_000.0, rel_tol=1e-12)
    assert math.isclose(disc["E_m_mpa"], 3_500.0, rel_tol=1e-12)
    assert math.isclose(disc["G_Ic_mpa_um"], cont["G_c_mpa_um"], rel_tol=1e-12)

    # 3. Initial homogenized transverse modulus E_T agrees within < 2% (SPEC.md Section 6.1.5):
    e_disc = float(comp["initial_E_T_discrete_mpa"])
    e_cont = float(comp["initial_E_T_continuum_mpa"])
    rel_diff_E = abs(e_disc - e_cont) / max(e_disc, e_cont)
    assert e_disc > 6_000.0 and e_cont > 6_000.0  # Stiff carbon fiber reinforcement over E_m=3500 MPa
    assert rel_diff_E < 0.02, (
        f"Initial transverse modulus E_T mismatch {100.0 * rel_diff_E:.3f}% >= 2% "
        f"(discrete={e_disc:.1f} MPa vs continuum={e_cont:.1f} MPa)"
    )

    # 4. Discrete Cohesive XFEM + Matrix Plasticity physical invariants:
    hist_d = disc["history"]
    assert len(hist_d) >= 5
    # Initial small-strain step stays strictly below cohesive threshold (`crack_extended == False`):
    assert hist_d[0]["crack_extended"] is False and hist_d[0]["n_extensions"] == 0
    assert float(hist_d[0]["opening_ratio"]) < 1.0
    # Subsequent loading extends discrete crack across multiple matrix elements & adds enriched DOFs:
    assert int(disc["total_extensions"]) >= 1
    assert float(disc["final_crack_length_um"]) > float(disc["initial_crack_length_um"]) + 2.0
    assert int(disc["final_dofs"]) > int(disc["initial_dofs"])
    # Bound-preserving matrix plastic strain projection (`epbar >= 0`) & homogenization-reaction parity:
    assert float(disc["min_epbar"]) >= 0.0
    assert float(disc["max_epbar"]) > 1.0e-3
    assert float(disc["max_reaction_homog_rel_err"]) < 1.0e-5
    # Post-peak softening & positive energy dissipation components:
    assert float(disc["peak_sigma_xx_mpa"]) > 30.0
    assert float(disc["final_sigma_xx_mpa"]) < 0.85 * float(disc["peak_sigma_xx_mpa"])
    assert float(disc["final_psi_elastic"]) > 0.0
    assert float(disc["final_dissipation_plastic"]) > 0.0
    assert float(disc["final_dissipation_cohesive"]) > 0.0

    # 5. Continuum Crack-Band `ChennieMatrixDamage` physical invariants:
    assert float(cont["B_cal"]) > 0.0 and float(cont["eps_t_cal"]) > 0.0
    assert float(cont["peak_sigma_xx_mpa"]) > 30.0
    assert float(cont["final_sigma_xx_mpa"]) < 0.85 * float(cont["peak_sigma_xx_mpa"])
    assert float(cont["final_psi_elastic"]) > 0.0
    assert float(cont["final_dissipation_plastic"]) > 0.0
    assert float(cont["final_dissipation_damage"]) > 0.0
