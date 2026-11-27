"""Read saved paired alarms; report precision, minimal detectable differences and permutation tests.

For each classifier-delay setting the script reports, for timely detection and
normal-batch flags:

* the composition-minus-timing difference in percentage points;
* the operating-point bootstrap standard error (conditional on saved predictions);
* the minimal detectable difference for a two-sided 5% test with 80% power,
  (1.96 + 0.84) times the standard error;
* a two-sided sign-flip permutation p-value that flips the paired difference of whole
  operating points (10,000 draws);
* when full-refit summaries exist, the standard deviation of the refit differences and
  the corresponding minimal detectable difference.

Paper:   Table 2 (MDD) and Section 3.1 (sign-flip p values); Supplementary Table S1.

Usage:
    python analysis/summarize_precision.py outputs/primary [--rank 1] [--refits outputs/refits]
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

Z = 1.959964 + 0.841621


def point_differences(path, rank):
    pairs = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if "rank" in row and row["rank"] != str(rank):
                continue
            pairs[row["batch"], row["repeat"]][row["monitor"]] = row
    groups = defaultdict(lambda: np.zeros(4))
    for (batch, _), pair in pairs.items():
        t, c = pair["timing"], pair["composition"]
        g = groups[batch.split("/")[-2]]
        if t["eligible"] == "1":
            g[:2] += [int(c["clean"]) - int(t["clean"]), 1]
        elif not t["onset_second"]:
            g[2:] += [bool(c["first_alarm_second"]) - bool(t["first_alarm_second"]), 1]
    return np.array(list(groups.values()))


def summarize(x, n_boot=10_000, seed=2026):
    rng = np.random.default_rng(seed)
    total = x.sum(axis=0)
    estimate = 100 * total[[0, 2]] / total[[1, 3]]
    boot = x[rng.integers(len(x), size=(n_boot, len(x)))].sum(axis=1)
    se = (100 * boot[:, [0, 2]] / boot[:, [1, 3]]).std(axis=0, ddof=1)
    signs = rng.choice([-1, 1], size=(n_boot, len(x)))
    flipped = np.stack([(signs * x[:, 0]).sum(axis=1), (signs * x[:, 2]).sum(axis=1)], axis=1)
    observed = np.abs(total[[0, 2]])
    p = (1 + (np.abs(flipped) >= observed - 1e-12).sum(axis=0)) / (n_boot + 1)
    return estimate, se, Z * se, p


def refit_spread(directory, delay, rank):
    path = directory / f"summary_{delay}.csv"
    if not path.exists():
        return None
    rates = defaultdict(dict)
    with path.open(newline="") as stream:
        for r in csv.DictReader(stream):
            if r["rank"] == str(rank):
                rates[r["replicate"]][r["monitor"]] = (float(r["detection_rate"]), float(r["flag_rate"]))
    d = np.array([[100 * (v["composition"][k] - v["timing"][k]) for k in (0, 1)] for v in rates.values()])
    sd = d.std(axis=0, ddof=1)
    return sd, Z * sd


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("replay_outputs", type=Path)
    parser.add_argument("--rank", type=int, default=1)
    parser.add_argument("--refits", type=Path, default=Path("outputs/refits"))
    args = parser.parse_args()
    print("| Model | Delay | Endpoint | Difference (pp) | Bootstrap SE | MDD80 | Sign-flip p | Refit SD | Refit MDD80 |")
    print("|---|---:|---|---:|---:|---:|---:|---:|---:|")
    for model in ("logistic", "boosting"):
        for delay in (60, 120):
            path = args.replay_outputs / f"{model}_{delay}_batch_outcomes.csv"
            if not path.exists():
                continue
            estimate, se, mdd, p = summarize(point_differences(path, args.rank))
            refit = refit_spread(args.refits, delay, args.rank) if model == "logistic" else None
            for k, endpoint in enumerate(("timely detection", "normal-batch flags")):
                extra = (f"{refit[0][k]:.2f} | {refit[1][k]:.2f}" if refit is not None else "n/a | n/a")
                print(f"| {model} | {delay} | {endpoint} | {estimate[k]:+.2f} | {se[k]:.2f} | {mdd[k]:.2f} | "
                      f"{p[k]:.3f} | {extra} |")


if __name__ == "__main__":
    main()
