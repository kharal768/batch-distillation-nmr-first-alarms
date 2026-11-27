"""Size of composition changes after labelled onset, compared with normal drift.

For each eligible fault batch with at least three usable spectra before onset and two in
the first ten minutes after it, the shift is the mean log-ratio in the first ten minutes
after onset minus the mean of the last three spectra before onset. For normal batches the
same contrast is taken around every usable spectrum time that leaves the same amounts of
data on both sides. Shifts are expressed in units of the pooled within-batch standard
deviation of normal batches (the unit used by the positive control in control_analyses.py)
and, additionally, in short-lag noise units: the standard deviation of differences between
consecutive usable spectra in normal batches divided by sqrt(2).

Paper:   Section 3.4 (size of composition changes after onset and in normal batches).

Usage: python analysis/summarize_composition_shifts.py [DATA_DIR] [--delay 60]
"""
import os

import argparse
from pathlib import Path

import numpy as np

from control_analyses import Cohort

WINDOW = 600


def contrast(stamps, ratios, t0):
    pre = ratios[stamps < t0]
    post = ratios[(stamps >= t0) & (stamps < t0 + WINDOW)]
    if len(pre) >= 3 and len(post) >= 2:
        return post.mean(axis=0) - pre[-3:].mean(axis=0)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path, nargs="?", default=Path(os.environ.get("BATCH_DISTILLATION_DATA", "Batch_Distillation_v1.1.3")))
    parser.add_argument("--delay", type=int, default=60)
    parser.add_argument("--all-tabular", action="store_true")
    args = parser.parse_args()
    cohort = Cohort(args.data, args.delay, args.all_tabular)
    unit = cohort.within_sd
    fault, normal = [], []
    for i, key in enumerate(cohort.keys):
        d = cohort.detail[key]
        if cohort.eligible[i]:
            c = contrast(d["stamps"], d["ratios"], cohort.runs[i][3])
            if c is not None:
                fault.append(np.abs(c) / unit)
        elif cohort.normal[i]:
            for t0 in d["stamps"][3:]:
                c = contrast(d["stamps"], d["ratios"], t0)
                if c is not None:
                    normal.append(np.abs(c) / unit)
    fault, normal = np.array(fault), np.array(normal)
    print(f"within-batch SD of the log-ratios (normal batches): {unit.round(3)}")
    for name, x in (("fault batches at onset", fault), ("normal batches, all times", normal)):
        print(f"{name}: n={len(x)}  median {np.median(x, axis=0).round(2)}  "
              f"90th percentile {np.percentile(x, 90, axis=0).round(2)}  max {x.max(axis=0).round(2)}")
    # Short-lag measurement noise: SD of differences between consecutive usable
    # spectra in normal batches, divided by sqrt(2). Shifts are restated in this unit.
    steps = [np.diff(cohort.detail[key]["ratios"], axis=0)
             for i, key in enumerate(cohort.keys) if cohort.normal[i] and len(cohort.detail[key]["ratios"]) > 1]
    short = np.concatenate(steps).std(axis=0, ddof=1) / np.sqrt(2)
    print(f"short-lag noise SD of the log-ratios (normal batches): {short.round(3)}")
    for name, x in (("fault batches at onset", fault), ("normal batches, all times", normal)):
        y = x * unit / short
        print(f"{name} (short-lag units): n={len(y)}  median {np.median(y, axis=0).round(2)}  "
              f"90th percentile {np.percentile(y, 90, axis=0).round(2)}  max {y.max(axis=0).round(2)}")


if __name__ == "__main__":
    main()
