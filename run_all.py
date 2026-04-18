"""
run_all.py — Single entry point for all revision experiments.
Runs scripts 00-08 in order. Each script is self-contained.

Usage:
    python run_all.py              # Run everything
    python run_all.py --from 02    # Resume from script 02
    python run_all.py --only 01    # Run only script 01
"""
import subprocess
import sys
import time
import argparse
import logging

SCRIPTS = [
    ("00", "00_train_all_models.py",       "Train the 6 baseline models from scratch"),
    ("10", "10_lstm.py",                   "Train hybrid LSTM (7th model)"),
    ("01", "01_sensitivity.py",            "Sensitivity analysis on penalty P"),
    ("02", "02_ablation.py",               "Feature ablation study (10 configs x 2 models)"),
    ("03", "03_expanding_window.py",       "Expanding-window cross-validation"),
    ("04", "04_prediction_intervals.py",   "Conformal prediction intervals"),
    ("05", "05_confusion_matrix.py",       "Binned confusion matrices"),
    ("06", "06_statistical_tests.py",      "Statistical tests (DM, bootstrap, etc.)"),
    ("07", "07_leakage_verification.py",   "Feature leakage verification"),
    ("08", "08_generate_paper_tables.py",  "Generate consolidated paper tables"),
]


def main():
    parser = argparse.ArgumentParser(description="Run all revision experiments")
    parser.add_argument("--from", dest="from_script", type=str, default=None,
                        help="Start from this script number (e.g., '02')")
    parser.add_argument("--only", type=str, default=None,
                        help="Run only this script number (e.g., '01')")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')

    scripts_to_run = SCRIPTS

    if args.only:
        scripts_to_run = [(n, s, d) for n, s, d in SCRIPTS if n == args.only]
        if not scripts_to_run:
            print(f"Script '{args.only}' not found. Available: {[n for n, _, _ in SCRIPTS]}")
            sys.exit(1)
    elif args.from_script:
        scripts_to_run = [(n, s, d) for n, s, d in SCRIPTS if n >= args.from_script]

    total = len(scripts_to_run)
    print(f"\n{'=' * 60}")
    print(f"REVISION 1 — RUNNING {total} EXPERIMENT(S)")
    print(f"{'=' * 60}\n")

    results = []

    for idx, (num, script, description) in enumerate(scripts_to_run):
        print(f"\n[{idx + 1}/{total}] {num}: {description}")
        print(f"  Script: {script}")
        print("-" * 50)

        start = time.time()
        result = subprocess.run(
            [sys.executable, script],
            capture_output=False,
        )
        elapsed = time.time() - start

        status = "OK" if result.returncode == 0 else f"FAILED (exit {result.returncode})"
        results.append((num, description, status, elapsed))

        print(f"\n  Status: {status} ({elapsed:.1f}s)")

        if result.returncode != 0:
            print(f"\n  WARNING: {script} failed. Continuing with next script...\n")

    # Summary
    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")
    for num, desc, status, elapsed in results:
        icon = "+" if "OK" in status else "X"
        print(f"  [{icon}] {num}: {desc} — {status} ({elapsed:.1f}s)")

    total_time = sum(t for _, _, _, t in results)
    n_ok = sum(1 for _, _, s, _ in results if "OK" in s)
    print(f"\nTotal: {n_ok}/{total} passed in {total_time:.0f}s")
    print(f"{'=' * 60}\n")

    if n_ok < total:
        sys.exit(1)


if __name__ == '__main__':
    main()
