#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ANOR Demand-Response Experiments — CLEAN Reproducibility Pipeline

This script is the reviewer-facing orchestration layer for reproducing the
complete empirical pipeline used in the ANOR demand-response paper.

It runs, in one command, the consolidated sequence:

    V2  Full boosted experimental pipeline
    V3  Paired statistical tests and theory validation
    V4  Lambda_t^op propagation diagnostics
    V5  Conditional robust-aggregation diagnostics
    V6  Cost-aligned adversarial robustness validation

Design principles
-----------------
1. It does not hide intermediate outputs. Every important table, figure input,
   test statistic, theory-validation object, and experiment output remains saved
   as CSV.
2. It creates a master index of all generated files.
3. It copies the most important publication-facing CSVs into:
       <out-dir>/MASTER/priority_outputs/
4. It writes the exact commands used to:
       <out-dir>/MASTER/reproduction_commands.txt
5. It supports a dry run and a small smoke-test configuration.

Expected helper scripts
-----------------------
Place these files in the same directory as this script, or pass --scripts-dir:

    run_anor_dr_experiments_v2_boosted.py
    run_anor_dr_experiments_v3_theory_validation_patched.py
    run_anor_dr_experiments_v4_lambda_diagnostics.py
    run_anor_dr_experiments_v5_robust_aggregation_validation.py
    run_anor_dr_experiments_v6_cost_aligned_attack_validation.py

The script is tolerant to filenames with suffixes such as "(1)" or "(2)" and
will select the first matching candidate.

Full run example
----------------
python run_anor_dr_experiments_clean_reproducibility.py ^
  --data-path "C:/Users/fredy/Downloads/LCL_2013_kWh_csv/LCL_2013.csv" ^
  --out-dir "Results_ANOR_CLEAN_REPRO" ^
  --device cuda ^
  --seeds 30 ^
  --max-households 160 ^
  --max-T 240 ^
  --resample-rule D ^
  --min-observation-rate 0.70 ^
  --attack-aggregators all ^
  --v2-grid-seeds 10 ^
  --v2-trace-seeds 8 ^
  --v2-attack-amplitude 32 ^
  --n-jobs 6 ^
  --bootstrap 5000

Quick smoke-test example
------------------------
python run_anor_dr_experiments_clean_reproducibility.py ^
  --data-path "C:/Users/fredy/Downloads/LCL_2013_kWh_csv/LCL_2013.csv" ^
  --out-dir "Results_ANOR_CLEAN_SMOKE" ^
  --device cuda ^
  --smoke-test ^
  --seeds 2 ^
  --n-jobs 2
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd


# =============================================================================
# Helper script discovery
# =============================================================================

SCRIPT_PATTERNS = {
    "v2": [
        "run_anor_dr_experiments_v2_boosted.py",
        "run_anor_dr_experiments_v2_boosted*.py",
        "run_anor_dr_experiments_v2_theory_calibrated.py",
        "run_anor_dr_experiments_v2_theory_calibrated*.py",
    ],
    "v3": [
        "run_anor_dr_experiments_v3_theory_validation_patched.py",
        "run_anor_dr_experiments_v3_theory_validation_patched*.py",
    ],
    "v4": [
        "run_anor_dr_experiments_v4_lambda_diagnostics.py",
        "run_anor_dr_experiments_v4_lambda_diagnostics*.py",
    ],
    "v5": [
        "run_anor_dr_experiments_v5_robust_aggregation_validation.py",
        "run_anor_dr_experiments_v5_robust_aggregation_validation*.py",
    ],
    "v6": [
        "run_anor_dr_experiments_v6_cost_aligned_attack_validation.py",
        "run_anor_dr_experiments_v6_cost_aligned_attack_validation*.py",
    ],
}


def find_script(stage: str, scripts_dir: Path) -> Path:
    for pattern in SCRIPT_PATTERNS[stage]:
        direct = scripts_dir / pattern
        if direct.exists() and direct.is_file():
            return direct.resolve()
        matches = sorted(scripts_dir.glob(pattern))
        if matches:
            return matches[0].resolve()
    raise FileNotFoundError(
        f"Cannot find helper script for {stage}. Looked in {scripts_dir} using patterns: {SCRIPT_PATTERNS[stage]}"
    )


# =============================================================================
# I/O helpers
# =============================================================================

def mkdir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj: dict, path: Path) -> None:
    mkdir(path.parent)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def save_text(text: str, path: Path) -> None:
    mkdir(path.parent)
    path.write_text(text, encoding="utf-8")


def read_csv_if_exists(path: Path) -> pd.DataFrame:
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


def copy_if_exists(src: Path, dst: Path) -> bool:
    if src.exists() and src.is_file():
        mkdir(dst.parent)
        shutil.copy2(src, dst)
        return True
    return False


def run_command(cmd: List[str], log_path: Path, dry_run: bool = False) -> int:
    line = " ".join(f'"{x}"' if " " in str(x) else str(x) for x in cmd)
    with log_path.open("a", encoding="utf-8") as f:
        f.write("\n" + "=" * 100 + "\n")
        f.write(datetime.now().isoformat() + "\n")
        f.write(line + "\n")
        f.write("=" * 100 + "\n")

    print(f"[RUN] {line}")
    if dry_run:
        print("[DRY-RUN] Command not executed.")
        return 0

    with subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    ) as proc:
        assert proc.stdout is not None
        for line_out in proc.stdout:
            print(line_out, end="")
            with log_path.open("a", encoding="utf-8") as f:
                f.write(line_out)
        return proc.wait()


def stage_status(stage: str, return_code: int, start: float, out_dir: Path) -> dict:
    return {
        "stage": stage,
        "return_code": int(return_code),
        "status": "completed" if return_code == 0 else "failed",
        "elapsed_minutes": round((time.time() - start) / 60.0, 3),
        "stage_out_dir": str(out_dir),
    }


# =============================================================================
# Master outputs
# =============================================================================

PRIORITY_FILES = [
    # V2 full experimental pipeline
    ("01_v2_full/main/aggregated_results.csv", "Main multi-seed aggregated performance results."),
    ("01_v2_full/main/seed_level_results.csv", "Seed-level main experiment results for reproducibility and paired tests."),
    ("01_v2_full/main/statistical_tests.csv", "Original statistical test outputs from the full experimental run."),
    ("01_v2_full/main/effect_sizes.csv", "Effect sizes for the main comparison."),
    ("01_v2_full/latent/pca_explained_variance.csv", "Latent shared-structure PCA validation."),
    ("01_v2_full/latent/heterogeneity_radius.csv", "Empirical heterogeneity-radius validation."),
    ("01_v2_full/latent/clustering_scores.csv", "Latent clustering validation scores."),
    ("01_v2_full/clusters/cluster_level_results.csv", "Disaggregated results by flexibility cluster."),
    ("01_v2_full/attacks/attack_summary.csv", "Attack-type and attack-amplitude summary."),
    ("01_v2_full/attacks/attack_amplitude_sensitivity.csv", "Raw attack-amplitude sensitivity results."),
    ("01_v2_full/sensitivity/sensitivity_summary.csv", "Sensitivity summary for alpha, rho, gamma and fcom."),
    ("01_v2_full/sensitivity/all_sensitivity_results.csv", "Raw sensitivity-grid outputs."),
    ("01_v2_full/theory/error_propagation_chain.csv", "Error-propagation chain generated by the full experimental run."),
    ("01_v2_full/theory/lambda_vs_cost.csv", "Raw Lambda_t versus cost distortion."),
    ("01_v2_full/theory/regret_bound_validation.csv", "Original regret-bound validation object."),
    ("01_v2_full/scalability/scalability_results.csv", "Bootstrap scalability results."),
    ("01_v2_full/economic/economic_realism_results.csv", "Economic realism sensitivity results."),
    ("01_v2_full/v2_theory_calibrated/gamma_star_surface.csv", "Empirical gamma_star(alpha,rho) surface."),
    ("01_v2_full/v2_theory_calibrated/fcom_star_surface.csv", "Empirical fcom_star(alpha,rho) surface."),
    ("01_v2_full/v2_theory_calibrated/joint_gamma_fcom_surface.csv", "Joint gamma-fcom design surface."),
    ("01_v2_full/v2_theory_calibrated/benefit_condition_validation.csv", "Communication benefit-condition validation."),
    ("01_v2_full/v2_theory_calibrated/regret_decomposition_calibrated.csv", "Calibrated regret-decomposition results."),
    ("01_v2_full/v2_theory_calibrated/estimated_K_lambda.csv", "Empirical K and Lambda calibration diagnostics."),
    ("01_v2_full/v2_theory_calibrated/operational_attack_summary.csv", "Operational attack summary from theory-calibrated V2 block."),
    ("01_v2_full/v2_theory_calibrated/operational_attack_comparison.csv", "Raw operational attack comparison results."),
    # V3 theory validation
    ("02_v3_theory_validation/v3/paired_tests_by_alpha.csv", "Paired tests by alpha, by seed."),
    ("02_v3_theory_validation/v3/bootstrap_ci_by_alpha.csv", "Bootstrap confidence intervals by alpha."),
    ("02_v3_theory_validation/v3/effect_sizes_paired.csv", "Paired effect sizes."),
    ("02_v3_theory_validation/v3/lambda_operational_vs_cost.csv", "Operationally weighted Lambda_t^op versus cost distortion."),
    ("02_v3_theory_validation/v3/regret_bound_calibrated.csv", "Calibrated regret-bound validation."),
    ("02_v3_theory_validation/v3/regret_bound_coverage.csv", "Regret-bound coverage diagnostics."),
    ("02_v3_theory_validation/v3/theorem_validation_summary.csv", "Global theorem-validation summary."),
    # V4 Lambda diagnostics
    ("03_v4_lambda_diagnostics/v4/lambda_correlation_diagnostics.csv", "Correlation diagnostics for raw/scaled/operational Lambda."),
    ("03_v4_lambda_diagnostics/v4/lambda_regression_diagnostics.csv", "Regression diagnostics for Lambda propagation."),
    ("03_v4_lambda_diagnostics/v4/lambda_conditional_regime_diagnostics.csv", "Conditional-regime diagnostics for Lambda propagation."),
    ("03_v4_lambda_diagnostics/v4/lambda_bin_monotonicity.csv", "Binned monotonicity response of cost to Lambda_t^op."),
    ("03_v4_lambda_diagnostics/v4/lambda_theorem_support_summary.csv", "Lambda-propagation theorem support summary."),
    # V5 robust aggregation diagnostic
    ("04_v5_robust_aggregation/v5/robust_vs_mean_paired_tests.csv", "Conditional robust-vs-mean paired tests."),
    ("04_v5_robust_aggregation/v5/robust_win_rates.csv", "Conditional robust-vs-mean win rates."),
    ("04_v5_robust_aggregation/v5/robust_dominance_by_attack.csv", "Dominance ranking in high-risk regimes."),
    ("04_v5_robust_aggregation/v5/robust_aggregation_theorem_summary.csv", "V5 robust-aggregation theorem support summary."),
    # V6 cost-aligned attack validation
    ("05_v6_cost_aligned_attack/v6/cost_aligned_attack_dataset.csv", "Dataset used for cost-aligned adversarial validation."),
    ("05_v6_cost_aligned_attack/v6/aggregator_attack_sensitivity.csv", "Aggregator sensitivity to cost-aligned attack severity Psi."),
    ("05_v6_cost_aligned_attack/v6/counterfactual_cost_aligned_results.csv", "Counterfactual results under cost-aligned attacks."),
    ("05_v6_cost_aligned_attack/v6/counterfactual_robust_vs_mean_tests.csv", "Robust-vs-mean tests under cost-aligned attacks."),
    ("05_v6_cost_aligned_attack/v6/cost_aligned_robustness_summary.csv", "Final cost-aligned robust-aggregation support summary."),
]


def create_file_index(root: Path, master_dir: Path) -> pd.DataFrame:
    rows = []
    for p in root.rglob("*"):
        if p.is_file():
            rows.append({
                "relative_path": str(p.relative_to(root)).replace("\\", "/"),
                "size_kb": round(p.stat().st_size / 1024.0, 3),
                "suffix": p.suffix,
                "modified_time": datetime.fromtimestamp(p.stat().st_mtime).isoformat(),
            })
    df = pd.DataFrame(rows).sort_values("relative_path")
    df.to_csv(master_dir / "all_results_file_index.csv", index=False)
    return df


def create_priority_outputs(root: Path, master_dir: Path) -> pd.DataFrame:
    priority_dir = mkdir(master_dir / "priority_outputs")
    rows = []
    for rel, desc in PRIORITY_FILES:
        src = root / rel
        dst = priority_dir / rel.replace("/", "__")
        exists = copy_if_exists(src, dst)
        rows.append({
            "relative_path": rel,
            "copied_to": str(dst.relative_to(root)).replace("\\", "/") if exists else "",
            "exists": bool(exists),
            "description": desc,
        })
    df = pd.DataFrame(rows)
    df.to_csv(master_dir / "priority_files_for_paper.csv", index=False)
    return df


def merge_validation_summaries(root: Path, master_dir: Path) -> pd.DataFrame:
    sources = [
        ("V3", root / "02_v3_theory_validation/v3/theorem_validation_summary.csv"),
        ("V4", root / "03_v4_lambda_diagnostics/v4/lambda_theorem_support_summary.csv"),
        ("V5", root / "04_v5_robust_aggregation/v5/robust_aggregation_theorem_summary.csv"),
        ("V6", root / "05_v6_cost_aligned_attack/v6/cost_aligned_robustness_summary.csv"),
    ]
    frames = []
    for stage, path in sources:
        df = read_csv_if_exists(path)
        if not df.empty:
            df.insert(0, "validation_stage", stage)
            df.insert(1, "source_file", str(path.relative_to(root)).replace("\\", "/"))
            frames.append(df)
    if frames:
        out = pd.concat(frames, ignore_index=True, sort=False)
    else:
        out = pd.DataFrame(columns=["validation_stage", "source_file"])
    out.to_csv(master_dir / "validation_summaries_merged.csv", index=False)
    return out


def write_environment(master_dir: Path) -> None:
    import numpy as np
    try:
        import scipy
        scipy_version = scipy.__version__
    except Exception:
        scipy_version = "not_available"
    try:
        import torch
        torch_info = {
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
        }
    except Exception:
        torch_info = {"torch_version": "not_available", "cuda_available": False, "cuda_device_name": ""}

    env = {
        "timestamp": datetime.now().isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scipy_version": scipy_version,
        **torch_info,
    }
    save_json(env, master_dir / "environment_info.json")


# =============================================================================
# Main orchestration
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean reviewer-facing ANOR reproducibility pipeline V2-V6.")
    parser.add_argument("--data-path", type=str, required=True, help="Path to LCL_2013.csv or equivalent input data.")
    parser.add_argument("--out-dir", type=str, required=True, help="Root output directory.")
    parser.add_argument("--scripts-dir", type=str, default="", help="Directory containing helper scripts. Default: directory of this clean script.")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--max-households", type=int, default=160)
    parser.add_argument("--max-T", type=int, default=240)
    parser.add_argument("--resample-rule", type=str, default="D")
    parser.add_argument("--min-observation-rate", type=float, default=0.70)
    parser.add_argument("--attack-aggregators", type=str, default="all", choices=["all", "core3"])
    parser.add_argument("--v2-grid-seeds", type=int, default=10)
    parser.add_argument("--v2-trace-seeds", type=int, default=8)
    parser.add_argument("--v2-attack-amplitude", type=float, default=32.0)
    parser.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--v4-n-bins", type=int, default=10)
    parser.add_argument("--v5-alpha-min", type=float, default=0.30)
    parser.add_argument("--v5-attack-amplitude-min", type=float, default=16.0)
    parser.add_argument("--v6-severity-quantile", type=float, default=0.75)
    parser.add_argument("--baseline", type=str, default="mean")
    parser.add_argument("--methods", nargs="+", default=["geom_median", "bulyan", "krum", "trimmed_mean", "coord_median", "independent"])
    parser.add_argument("--robust-methods", nargs="+", default=["geom_median", "bulyan", "krum", "trimmed_mean", "coord_median"])
    parser.add_argument("--smoke-test", action="store_true", help="Small end-to-end test. Uses given --seeds, but reduces N, T and V2 grid/trace sizes.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands and create manifest without executing helpers.")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--skip-v2", action="store_true")
    parser.add_argument("--skip-v3", action="store_true")
    parser.add_argument("--skip-v4", action="store_true")
    parser.add_argument("--skip-v5", action="store_true")
    parser.add_argument("--skip-v6", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true", help="Stop immediately if a stage fails.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = mkdir(Path(args.out_dir).resolve())
    master_dir = mkdir(root / "MASTER")
    log_path = master_dir / "reproduction_commands.txt"

    if log_path.exists():
        log_path.unlink()

    scripts_dir = Path(args.scripts_dir).resolve() if args.scripts_dir else Path(__file__).resolve().parent
    helper_scripts = {}
    for stage in ["v2", "v3", "v4", "v5", "v6"]:
        try:
            helper_scripts[stage] = find_script(stage, scripts_dir)
        except FileNotFoundError as exc:
            if getattr(args, f"skip_{stage}", False):
                print(f"[SKIP] {stage}: helper not required because stage is skipped.")
            else:
                raise exc

    # Copy helper scripts into output for auditability.
    script_archive = mkdir(master_dir / "reproducibility_scripts")
    for stage, path in helper_scripts.items():
        shutil.copy2(path, script_archive / path.name)
    shutil.copy2(Path(__file__).resolve(), script_archive / Path(__file__).name)

    # Smoke-test reductions.
    seeds = args.seeds
    max_households = args.max_households
    max_T = args.max_T
    v2_grid_seeds = args.v2_grid_seeds
    v2_trace_seeds = args.v2_trace_seeds
    bootstrap = args.bootstrap
    n_jobs = args.n_jobs

    if args.smoke_test:
        max_households = min(max_households, 40)
        max_T = min(max_T, 60)
        v2_grid_seeds = min(v2_grid_seeds, seeds, 2)
        v2_trace_seeds = min(v2_trace_seeds, seeds, 2)
        bootstrap = min(bootstrap, 500)
        n_jobs = min(n_jobs, 2)
        print("[SMOKE] Reduced configuration: "
              f"seeds={seeds}, max_households={max_households}, max_T={max_T}, "
              f"v2_grid_seeds={v2_grid_seeds}, v2_trace_seeds={v2_trace_seeds}, "
              f"bootstrap={bootstrap}, n_jobs={n_jobs}")

    stage_dirs = {
        "v2": root / "01_v2_full",
        "v3": root / "02_v3_theory_validation",
        "v4": root / "03_v4_lambda_diagnostics",
        "v5": root / "04_v5_robust_aggregation",
        "v6": root / "05_v6_cost_aligned_attack",
    }

    manifest = {
        "created_at": datetime.now().isoformat(),
        "root_out_dir": str(root),
        "scripts_dir": str(scripts_dir),
        "helper_scripts": {k: str(v) for k, v in helper_scripts.items()},
        "arguments": vars(args),
        "smoke_adjusted_parameters": {
            "seeds": seeds,
            "max_households": max_households,
            "max_T": max_T,
            "v2_grid_seeds": v2_grid_seeds,
            "v2_trace_seeds": v2_trace_seeds,
            "bootstrap": bootstrap,
            "n_jobs": n_jobs,
        },
        "stage_status": [],
    }
    save_json(manifest, master_dir / "reproduction_run_manifest_initial.json")
    write_environment(master_dir)

    # V2: full boosted pipeline.
    if not args.skip_v2:
        start = time.time()
        cmd = [
            sys.executable, str(helper_scripts["v2"]),
            "--data-path", args.data_path,
            "--out-dir", str(stage_dirs["v2"]),
            "--device", args.device,
            "--seeds", str(seeds),
            "--max-households", str(max_households),
            "--max-T", str(max_T),
            "--resample-rule", args.resample_rule,
            "--min-observation-rate", str(args.min_observation_rate),
            "--attack-aggregators", args.attack_aggregators,
            "--v2-grid-seeds", str(v2_grid_seeds),
            "--v2-trace-seeds", str(v2_trace_seeds),
            "--v2-attack-amplitude", str(args.v2_attack_amplitude),
            "--n-jobs", str(n_jobs),
        ]
        if args.no_figures:
            cmd.append("--no-figures")
        rc = run_command(cmd, log_path, dry_run=args.dry_run)
        manifest["stage_status"].append(stage_status("V2_full_boosted", rc, start, stage_dirs["v2"]))
        if rc != 0 and args.stop_on_error:
            save_json(manifest, master_dir / "reproduction_run_manifest_final.json")
            sys.exit(rc)

    # V3: paired tests and theory validation.
    if not args.skip_v3:
        start = time.time()
        cmd = [
            sys.executable, str(helper_scripts["v3"]),
            "--results-dir", str(stage_dirs["v2"]),
            "--out-dir", str(stage_dirs["v3"]),
            "--baseline", args.baseline,
            "--methods", *args.methods,
            "--alpha-min", "0.20",
            "--bootstrap", str(bootstrap),
        ]
        rc = run_command(cmd, log_path, dry_run=args.dry_run)
        manifest["stage_status"].append(stage_status("V3_theory_validation", rc, start, stage_dirs["v3"]))
        if rc != 0 and args.stop_on_error:
            save_json(manifest, master_dir / "reproduction_run_manifest_final.json")
            sys.exit(rc)

    # V4: Lambda diagnostics.
    if not args.skip_v4:
        start = time.time()
        cmd = [
            sys.executable, str(helper_scripts["v4"]),
            "--v3-dir", str(stage_dirs["v3"]),
            "--v2-dir", str(stage_dirs["v2"]),
            "--out-dir", str(stage_dirs["v4"]),
            "--n-bins", str(args.v4_n_bins),
        ]
        rc = run_command(cmd, log_path, dry_run=args.dry_run)
        manifest["stage_status"].append(stage_status("V4_lambda_diagnostics", rc, start, stage_dirs["v4"]))
        if rc != 0 and args.stop_on_error:
            save_json(manifest, master_dir / "reproduction_run_manifest_final.json")
            sys.exit(rc)

    # V5: conditional robust aggregation.
    if not args.skip_v5:
        start = time.time()
        cmd = [
            sys.executable, str(helper_scripts["v5"]),
            "--results-dir", str(stage_dirs["v2"]),
            "--v3-dir", str(stage_dirs["v3"]),
            "--out-dir", str(stage_dirs["v5"]),
            "--baseline", args.baseline,
            "--robust-methods", *args.robust_methods,
            "--alpha-min", str(args.v5_alpha_min),
            "--attack-amplitude-min", str(args.v5_attack_amplitude_min),
            "--bootstrap", str(bootstrap),
        ]
        rc = run_command(cmd, log_path, dry_run=args.dry_run)
        manifest["stage_status"].append(stage_status("V5_robust_aggregation", rc, start, stage_dirs["v5"]))
        if rc != 0 and args.stop_on_error:
            save_json(manifest, master_dir / "reproduction_run_manifest_final.json")
            sys.exit(rc)

    # V6: cost-aligned adversarial validation.
    if not args.skip_v6:
        start = time.time()
        cmd = [
            sys.executable, str(helper_scripts["v6"]),
            "--results-dir", str(stage_dirs["v2"]),
            "--v3-dir", str(stage_dirs["v3"]),
            "--v4-dir", str(stage_dirs["v4"]),
            "--out-dir", str(stage_dirs["v6"]),
            "--baseline", args.baseline,
            "--robust-methods", *args.robust_methods,
            "--severity-quantile", str(args.v6_severity_quantile),
            "--bootstrap", str(bootstrap),
        ]
        rc = run_command(cmd, log_path, dry_run=args.dry_run)
        manifest["stage_status"].append(stage_status("V6_cost_aligned_attack", rc, start, stage_dirs["v6"]))
        if rc != 0 and args.stop_on_error:
            save_json(manifest, master_dir / "reproduction_run_manifest_final.json")
            sys.exit(rc)

    # Master index and priority output curation.
    print("[MASTER] Creating file index, priority outputs, and merged validation summaries.")
    file_index = create_file_index(root, master_dir)
    priority = create_priority_outputs(root, master_dir)
    summaries = merge_validation_summaries(root, master_dir)

    manifest["completed_at"] = datetime.now().isoformat()
    manifest["n_files_indexed"] = int(len(file_index))
    manifest["n_priority_files_expected"] = int(len(priority))
    manifest["n_priority_files_found"] = int(priority["exists"].sum()) if not priority.empty else 0
    manifest["n_validation_summary_rows"] = int(len(summaries))
    save_json(manifest, master_dir / "reproduction_run_manifest_final.json")

    missing = priority[~priority["exists"]] if not priority.empty else pd.DataFrame()
    if not missing.empty:
        missing.to_csv(master_dir / "missing_priority_files.csv", index=False)
        print(f"[MASTER] Warning: {len(missing)} priority files were not found. See MASTER/missing_priority_files.csv")

    print("[DONE] Clean reproducibility pipeline completed.")
    print(f"[DONE] Root output: {root}")
    print(f"[DONE] Master index: {master_dir / 'all_results_file_index.csv'}")
    print(f"[DONE] Priority file list: {master_dir / 'priority_files_for_paper.csv'}")
    print(f"[DONE] Merged validation summaries: {master_dir / 'validation_summaries_merged.csv'}")


if __name__ == "__main__":
    main()
