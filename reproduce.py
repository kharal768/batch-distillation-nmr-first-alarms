"""Run every analysis in the paper and write the results under outputs/.

Inputs:  the four archives listed in dataset_checksums.sha256, in the directory given by
         the environment variable BATCH_DISTILLATION_DATA (default: Batch_Distillation_v1.1.3
         in the repository root).
Outputs: CSV files and printed summaries under outputs/; see README.md for the mapping from
         scripts to tables and figures.

Usage:   python reproduce.py                 # full workflow (several hours on two cores)
         python reproduce.py --primary-only  # Table 2 (73-run rows) and Figure 1 inputs
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = os.environ.get("BATCH_DISTILLATION_DATA", "Batch_Distillation_v1.1.3")


def python(script, *options):
    subprocess.run([sys.executable, str(Path("analysis") / script), *options], cwd=ROOT, check=True)


def primary():
    for model in ("logistic", "boosting"):
        for delay in ("60", "120"):
            options = ("--model", model, "--delay", delay)
            python("primary_replay.py", DATA, "outputs/primary", *options)
            python("threshold_sweep.py", DATA, "outputs/thresholds", *options)
    python("summarize_primary.py", "outputs/primary")


def sensitivities():
    cases = {
        "sensor": ("--sensor-baseline",), "values": ("--values-baseline",),
        "fine": ("--step", "5"), "coarse": ("--step", "20"),
        "cap30": ("--age-cap", "30"), "cap60": ("--age-cap", "60"), "cap120": ("--age-cap", "120"),
        "freshness": ("--freshness",), "closure": ("--closure", "0.0001"), "ilr": ("--ilr",),
        "distance": ("--sensor-baseline",),
    }
    for name, options in cases.items():
        model = "distance" if name == "distance" else "logistic"
        python("sensitivity_replay.py", DATA, f"outputs/sensitivities/{name}", "--model", model, "--delay", "60", *options)
    for delay in ("0", "300"):
        python("sensitivity_replay.py", DATA, "outputs/diagnostics/delay", "--model", "logistic", "--delay", delay)
    for model in ("logistic", "boosting"):
        for delay in ("60", "120"):
            python("sensitivity_replay.py", DATA, "outputs/expanded/all_tabular",
                   "--model", model, "--delay", delay, "--all-tabular")
    python("summarize_primary.py", "outputs/expanded/all_tabular", "--rank", "1", "--expect", "35", "490", "250")
    for script in ("temporal_and_split_replay.py", "fitting_sensitivities.py", "locked_cohort_replay.py"):
        python(script)


def refits():
    python("full_refit_bootstrap.py")
    python("summarize_full_refits.py")
    python("summarize_refit_limits.py")
    python("summarize_precision.py", "outputs/primary")
    python("summarize_precision.py", "outputs/expanded/all_tabular", "--rank", "1")


def controls():
    python("control_analyses.py", DATA, "outputs/controls")
    python("control_analyses.py", DATA, "outputs/controls_82", "--all-tabular", "--skip-logo")
    python("control_analyses.py", DATA, "outputs/positive", "--models", "logistic", "aligned", "--skip-logo",
           "--arms", "timing", "composition", "timing_only", "composition_only", "inject_0.5", "inject_1", "inject_2")
    python("control_analyses.py", DATA, "outputs/positive_strong", "--models", "logistic", "--delays", "60",
           "--skip-logo", "--arms", "timing", "composition", "residual", "inject_5", "inject_10",
           "rinject_0.5", "rinject_1", "rinject_2")
    python("control_analyses.py", DATA, "outputs/positive_82", "--models", "logistic", "aligned", "--skip-logo",
           "--all-tabular", "--arms", "timing", "composition", "timing_only", "composition_only")
    python("summarize_composition_shifts.py", DATA)


def audits():
    for script in ("audit_cohort_and_onset.py", "audit_alarm_categories.py", "audit_measurements.py",
                   "audit_discordance.py", "audit_fitting_weights.py", "audit_acquisition_clock.py",
                   "audit_mixture_coverage.py", "summarize_fault_groups.py", "export_figure_data.py"):
        python(script)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--primary-only", action="store_true")
    args = parser.parse_args()
    primary()
    if not args.primary_only:
        sensitivities()
        refits()
        controls()
        audits()
