"""Paired effect intervals and response-window summaries.

Reads paired batch outcomes and prints the composition-minus-timing differences in timely
detection and normal-batch flags with 95% operating-point bootstrap intervals, plus
detection at 1-5 minute windows and the range under single-point omission.

Inputs:  <dir>/<model>_<delay>_batch_outcomes.csv (from primary_replay.py or sensitivity_replay.py).
Outputs: Markdown tables on standard output.
Paper:   Table 2 intervals; Supplementary Table S7.

Usage:   python analysis/summarize_primary.py outputs/primary
         python analysis/summarize_primary.py outputs/expanded/all_tabular --rank 1 --expect 35 490 250
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def summarize(path, rank=None, expected=(34, 470, 200)):
    pairs = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if rank is not None and row.get("rank", str(rank)) != str(rank):
                continue
            key = row["batch"], row["repeat"]
            monitor = row["monitor"]
            if monitor in pairs[key]:
                raise ValueError(f"Duplicate outcome: {key}, {monitor}")
            pairs[key][monitor] = row

    groups = defaultdict(lambda: np.zeros(4))
    windows = (60, 120, 180, 300)
    counts = np.zeros((2, len(windows)), dtype=int)
    for (batch, _), pair in pairs.items():
        timing, composition = pair["timing"], pair["composition"]
        group = groups[batch.split("/")[-2]]
        if timing["eligible"] == "1":
            group[:2] += [int(composition["clean"]) - int(timing["clean"]), 1]
            for i, row in enumerate((timing, composition)):
                if row["first_alarm_second"]:
                    delay = int(row["first_alarm_second"]) - int(row["onset_second"])
                    counts[i] += (delay >= 0) & (delay <= np.array(windows))
        elif not timing["onset_second"]:
            group[2:] += [bool(composition["first_alarm_second"]) -
                          bool(timing["first_alarm_second"]), 1]

    x = np.array(list(groups.values()))
    total = x.sum(axis=0)
    if expected is not None and (len(x), *total[[1, 3]]) != tuple(expected):
        raise ValueError(f"Unexpected group or endpoint counts in {path}")
    rng = np.random.default_rng(2026)
    resampled = x[rng.integers(len(x), size=(10_000, len(x)))].sum(axis=1)
    deleted = total - x
    estimate = 100 * total[[0, 2]] / total[[1, 3]]
    interval = np.percentile(100 * resampled[:, [0, 2]] / resampled[:, [1, 3]],
                             [2.5, 97.5], axis=0)
    influence = 100 * deleted[:, 0] / deleted[:, 1]
    return estimate, interval, counts, (influence.min(), influence.max())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay_outputs", type=Path)
    parser.add_argument("--rank", type=int, help="rank to use when outcome files hold several ranks")
    parser.add_argument("--expect", type=int, nargs=3, default=(34, 470, 200), metavar=("POINTS", "FAULTS", "NORMALS"),
                        help="expected operating points and fault and normal replays; 0 0 0 skips the check")
    args = parser.parse_args()
    tables = []
    window_rows = []
    for model in ("logistic", "boosting"):
        for delay in (60, 120):
            name = f"{model}_{delay}"
            estimate, interval, counts, influence = summarize(
                args.replay_outputs / f"{name}_batch_outcomes.csv", args.rank,
                None if tuple(args.expect) == (0, 0, 0) else tuple(args.expect))
            effects = [f"{value:+.2f} ({lo:+.2f} to {hi:+.2f})"
                       for value, lo, hi in zip(estimate, *interval)]
            tables.append("| " + " | ".join([model, str(delay), *effects]) + " |")
            windows = [f"{a} -> {b}" for a, b in zip(*counts)]
            upper = "0.00" if influence[1] == 0 else f"{influence[1]:+.2f}"
            window_rows.append("| " + " | ".join(
                [model, str(delay), *windows, f"{influence[0]:+.2f} to {upper}"]) + " |")
    print("Composition minus timing-only, percentage points")
    print("| Model | Delay (s) | Timely detection | Normal batches flagged |")
    print("|---|---:|---:|---:|")
    print(*tables, sep="\n")
    print("\nTimely detection by response window and operating-point omission range")
    print("| Model | Delay (s) | 1 min | 2 min | 3 min | 5 min | Deletion range (pp) |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    print(*window_rows, sep="\n")


if __name__ == "__main__":
    main()
