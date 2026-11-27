"""Smoke tests on synthetic archives with the Zenodo layout.

Run from the repository root with either of:
    python -m pytest tests
    python tests/test_pipeline.py

The synthetic values carry no information about the real plant. The tests check that
the scripts run, that cohort counts and feature construction behave as documented, and
that the placebo arms keep the timing inputs unchanged.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "analysis"
sys.path.insert(0, str(ANALYSIS))


def run(*args, cwd):
    subprocess.run([sys.executable, *map(str, args)], cwd=cwd, check=True,
                   stdout=subprocess.DEVNULL)


def make_archive(directory):
    data = Path(directory) / "Batch_Distillation_v1.1.3"
    run(ROOT / "tests" / "make_synthetic_archive.py", data, "--seconds", "1300", cwd=ROOT)
    return data


def test_cohort_and_features():
    from control_analyses import ARMS, EXTRA, Cohort
    with tempfile.TemporaryDirectory() as tmp:
        data = make_archive(tmp)
        for all_tabular, runs, faults, normals in ((False, 73, 47, 20), (True, 82, 49, 25)):
            cohort = Cohort(data, 60, all_tabular)   # asserts the recomputed spectra match
            assert len(cohort.runs) == runs
            assert cohort.eligible.sum() == faults and cohort.normal.sum() == normals
        soft = cohort.fit_soft_sensor([i for i in range(len(cohort.runs)) if cohort.normal[i]])
        for i in range(len(cohort.runs)):
            timing = cohort.features(i, "timing")
            available = timing[:, 18] == 0
            for arm in ARMS + EXTRA:
                x = cohort.features(i, arm, soft)
                if arm in ("timing_only", "composition_only"):
                    assert np.array_equal(x, cohort.runs[i][5][:, 18:20 if arm == "timing_only" else 22]), arm
                    continue
                assert np.array_equal(x[:, :20], timing), arm
                assert not x[available, 20:].any(), arm   # no values before a usable result
            if cohort.runs[i][3] is None:                 # injection leaves normal batches unchanged
                assert np.array_equal(cohort.features(i, "inject_2"), cohort.features(i, "composition"))


def test_scripts_run_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        data = make_archive(tmp)
        work = Path(tmp)
        out = work / "outputs"
        run(ANALYSIS / "primary_replay.py", data, out / "primary", "--model", "logistic", "--delay", "60",
            "--repeats", "1", cwd=work)
        run(ANALYSIS / "sensitivity_replay.py", data, out / "expanded", "--model", "logistic", "--delay", "60",
            "--repeats", "1", "--all-tabular", cwd=work)
        run(ANALYSIS / "summarize_precision.py", out / "primary", "--refits", out / "missing", cwd=work)
        run(ANALYSIS / "control_analyses.py", data, out / "controls", "--delays", "60", "--repeats", "1",
            "--bootstrap", "20", "--skip-logo", cwd=work)
        run(ANALYSIS / "control_analyses.py", data, out / "positive", "--delays", "60", "--repeats", "1",
            "--bootstrap", "20", "--skip-logo", "--models", "aligned",
            "--arms", "timing", "composition", "timing_only", "composition_only", "inject_2", cwd=work)
        for name in ("ranks", "burden", "delay", "curve"):
            assert (out / "controls" / f"{name}.csv").stat().st_size > 0


if __name__ == "__main__":
    test_cohort_and_features()
    test_scripts_run_end_to_end()
    print("all tests passed")
