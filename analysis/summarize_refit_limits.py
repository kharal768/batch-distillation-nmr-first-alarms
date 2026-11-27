"""Spread of full-refit differences and sample-size guidance.

For each delay and calibration rank, reads outputs/refits/summary_<delay>.csv and reports
the composition-minus-timing difference in timely detection and normal-batch flags
(percentage points) across replicates: mean, standard deviation, 95th and 5th
percentiles (a description of the spread of refitted contrasts, not a formal confidence
bound), and the number of operating points that would be
needed for a minimal detectable difference of 2, 5 and 10 points (two-sided 5%, 80% power),
assuming the standard deviation scales with one over the square root of the number of
operating points, starting from the 34 points of the 73-run cohort.

Paper:   Section 3.2 (95th percentiles of the refit differences) and Section 4.3 (operating points needed).

Usage: python analysis/summarize_refit_limits.py [--refits outputs/refits] [--points 34]
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

Z = 1.959964 + 0.841621


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refits", type=Path, default=Path("outputs/refits"))
    parser.add_argument("--points", type=int, default=34)
    args = parser.parse_args()
    print("| Delay | Rank | Endpoint | Mean | SD | 95th percentile | 5th percentile | Points for MDD 2 / 5 / 10 |")
    print("|---:|---:|---|---:|---:|---:|---:|---|")
    for delay in (60, 120):
        path = args.refits / f"summary_{delay}.csv"
        if not path.exists():
            continue
        rates = defaultdict(dict)
        with path.open(newline="") as stream:
            for r in csv.DictReader(stream):
                rates[r["rank"], r["replicate"]][r["monitor"]] = (float(r["detection_rate"]), float(r["flag_rate"]))
        for rank in sorted({k[0] for k in rates}):
            d = np.array([[100 * (v["composition"][k] - v["timing"][k]) for k in (0, 1)]
                          for (rk, _), v in rates.items() if rk == rank])
            for k, endpoint in enumerate(("timely detection", "normal-batch flags")):
                sd = d[:, k].std(ddof=1)
                need = [int(np.ceil(args.points * (Z * sd / m) ** 2)) for m in (2, 5, 10)]
                print(f"| {delay} | {rank} | {endpoint} | {d[:, k].mean():+.2f} | {sd:.2f} | "
                      f"{np.percentile(d[:, k], 95):+.2f} | {np.percentile(d[:, k], 5):+.2f} | "
                      f"{' / '.join(map(str, need))} |")


if __name__ == "__main__":
    main()
