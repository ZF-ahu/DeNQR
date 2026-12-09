"""One-click reproduction orchestrator for DeNQR.

Modes:
  1. ``--mode demo``       : 10-second synthetic end-to-end verification (no downloads required).
  2. ``--check-data``      : Preflight check listing which dataset/checkpoint paths exist vs missing.
  3. ``--mode full``       : Full paper reproduction (Steps 1-4 + optionally publication figures).

Examples:
    # Quick 10-second reviewer verification (zero downloads):
    python scripts/reproduce_all.py --mode demo

    # Check local dataset paths configured in configs/default_paths.yaml:
    python scripts/reproduce_all.py --check-data --config configs/default_paths.yaml

    # Full paper reproduction (normative training -> benchmarks -> external -> subtyping -> figures):
    python scripts/reproduce_all.py --mode full --config configs/default_paths.yaml --with-figures
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from denqr.config import load_config, resolve_path

REQUIRED_KEYS = [
    ("healthy_metadata_tsv", "Step 1 (Normative training)"),
    ("healthy_features128_npz", "Step 1 (Normative training)"),
    ("healthy_features24_npz", "Step 1 (Normative training)"),
    ("iowa_denqr_inputs_npz", "Steps 2-4 (Iowa benchmarks & subtyping)"),
    ("iowa_fold_partitions_json", "Step 2 (Locked 10x5 CV partitions)"),
    ("telaviv_denqr_inputs_npz", "Steps 3-4 (Tel Aviv external validation)"),
    ("iowa_participants_tsv", "Step 4 (Iowa clinical MoCA/UPDRS)"),
    ("telaviv_participants_tsv", "Step 4 (Tel Aviv clinical CTT/UPDRS-III)"),
]

PIPELINE_STEPS = {
    "1": ("Train 128D & 24D DeNQR normative models", "scripts/01_train_normative.py"),
    "2": ("Run 10x5 CV benchmarks, ablations & permutation tests", "scripts/02_run_benchmarks_and_ablations.py"),
    "3": ("Evaluate independent Tel Aviv cohort (10x5 CV)", "scripts/03_eval_external_telaviv.py"),
    "4": ("Run OOF PD subtyping & locked-centroid validation", "scripts/04_pd_subtyping.py"),
}

FIGURE_SCRIPTS = [
    "scripts/plot_figures/plot_fig2_deconfounding_calibration.py",
    "scripts/plot_figures/plot_fig3_normative_centiles.py",
    "scripts/plot_figures/plot_fig4_neurophys_deviation_atlas.py",
    "scripts/plot_figures/plot_fig5_deep_interpretability.py",
    "scripts/plot_figures/plot_fig6_benchmark_acc_roc.py",
    "scripts/plot_figures/plot_fig7_clinical_stratification.py",
    "scripts/plot_figures/plot_fig8_heterogeneity_complementarity.py",
    "scripts/plot_figures/plot_fig_s1_window_state_space.py",
]


def _run_py(rel_script: str, extra_args: list[str] | None = None, config_path: str | None = None) -> None:
    cmd = [sys.executable, str(REPO_ROOT / rel_script)]
    if extra_args:
        cmd.extend(extra_args)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if config_path:
        env["DENQR_CONFIG"] = str(Path(config_path).resolve())
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, env=env, check=True)


def check_data(config_path: str | None) -> int:
    cfg = load_config(config_path)
    paths = cfg.get("paths", {})
    missing = 0
    print("=== DeNQR Data Preflight Check ===")
    for key, usage in REQUIRED_KEYS:
        p = resolve_path(paths[key]) if key in paths else Path("<unset>")
        ok = p.exists()
        status = "OK     " if ok else "MISSING"
        if not ok:
            missing += 1
        print(f"  [{status}] {key:28s} -> {p}  ({usage})")
    if missing == 0:
        print("\nAll required inputs found! You can run: python scripts/reproduce_all.py --mode full")
    else:
        print(
            f"\n{missing} input file(s) missing. Download public datasets per README.md, "
            "run scripts/00_extract_features.py, and update configs/default_paths.yaml.\n"
            "To verify code immediately without downloading datasets, run:\n"
            "  python scripts/reproduce_all.py --mode demo"
        )
    return missing


def main() -> None:
    parser = argparse.ArgumentParser(description="One-click reproduction runner for DeNQR.")
    parser.add_argument("--mode", choices=("demo", "full"), default="demo", help="Run synthetic demo or full paper pipeline.")
    parser.add_argument("--check-data", action="store_true", help="Only verify configured dataset paths and exit.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config (default: configs/default_paths.yaml).")
    parser.add_argument("--steps", type=str, default="1,2,3,4", help="Comma-separated steps to run in full mode (default: 1,2,3,4).")
    parser.add_argument("--with-figures", action="store_true", help="Also regenerate all publication figures in full mode.")
    parser.add_argument("--device", type=str, default="cpu", help="Torch device for Steps 2-3 (cpu or cuda).")
    args = parser.parse_args()

    if args.check_data:
        check_data(args.config)
        return

    if args.mode == "demo":
        _run_py("examples/run_synthetic_demo.py", config_path=args.config)
        return

    missing = check_data(args.config)
    if missing > 0:
        sys.exit(1)

    selected = [s.strip() for s in args.steps.split(",") if s.strip()]
    for step in selected:
        if step not in PIPELINE_STEPS:
            raise ValueError(f"Unknown step '{step}'. Valid steps: {list(PIPELINE_STEPS)}")
        desc, script = PIPELINE_STEPS[step]
        print(f"\n================ Step {step}: {desc} ================", flush=True)
        extra = ["--config", args.config] if args.config else []
        if step in ("2", "3"):
            extra.extend(["--device", args.device])
        _run_py(script, extra_args=extra, config_path=args.config)

    if args.with_figures:
        print("\n================ Generating Publication Figures ================", flush=True)
        for fig_script in FIGURE_SCRIPTS:
            _run_py(fig_script, config_path=args.config)

    print("\nAll requested DeNQR reproduction steps completed successfully.")


if __name__ == "__main__":
    main()
