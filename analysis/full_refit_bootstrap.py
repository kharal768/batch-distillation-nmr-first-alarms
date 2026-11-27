"""Full refits of the logistic monitors on resampled operating points.

In each of 200 replicates, draws 34 operating points with replacement, holds out the points
not drawn, reserves five drawn points with a normal batch for calibration and refits both
monitors on the rest, for delays of 60 and 120 s.

Inputs:  the four archives.
Outputs: outputs/refits/bootstrap_<delay>.csv (held-out first alarms per replicate).
Paper:   input to Table 3 and to summarize_refit_limits.py.

Usage:   python analysis/full_refit_bootstrap.py [--repeats 200]
"""
import os

import argparse
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from sensitivity_replay import load, write_csv


def evaluate(runs, repeats, delay):
    points = np.array([key.split("/")[-2] for key, *_ in runs])
    groups = np.unique(points)
    normal = np.array([onset is None for _, _, _, onset, _, _ in runs])
    eligible = np.array([onset is not None and onset > start and t[-1]-onset >= 300
                         for _, t, _, onset, start, _ in runs])
    assert sum(normal) == 20 and sum(eligible) == 47
    rng = np.random.default_rng(18341)
    rows = []
    for replicate in range(repeats):
        while True:
            draw = rng.choice(groups, len(groups), replace=True)
            inside, multiplicity = np.unique(draw, return_counts=True)
            test = np.flatnonzero(~np.isin(points, inside))
            candidates = np.flatnonzero(normal & np.isin(points, inside))
            if normal[test].any() and eligible[test].any() and len(candidates) >= 5:
                break
        cal = rng.choice(candidates, 5, replace=False)
        calibration_points = points[cal]
        fit = np.flatnonzero(np.isin(points, inside) & ~np.isin(points, calibration_points))
        assert not (set(points[fit]) & set(points[test]) or set(points[cal]) & set(points[test]))
        counts = dict(zip(inside, multiplicity))
        labels = np.concatenate([runs[i][2] for i in fit])
        weights = np.concatenate([np.full(len(runs[i][1]), counts[points[i]] / len(runs[i][1]))
                                  for i in fit])
        weights *= len(weights) / weights.sum()
        frequency = np.concatenate([np.full(len(runs[i][1]), counts[points[i]]) for i in fit])
        for monitor, width in (("timing", 20), ("composition", 22)):
            x = np.concatenate([runs[i][5][:,:width] for i in fit])
            scaler = StandardScaler().fit(x, sample_weight=frequency)
            model = LogisticRegression(max_iter=500, class_weight="balanced")
            model.fit(scaler.transform(x), labels, sample_weight=weights)

            def score(index):
                return model.decision_function(scaler.transform(runs[index][5][:,:width]))

            thresholds = sorted((score(i).max() for i in cal), reverse=True)[:2]
            for rank, threshold in enumerate(thresholds, 1):
                calibration_flags = sum(score(i).max() > threshold for i in cal)
                for i in test:
                    key, times, _, onset, _, _ = runs[i]
                    crossed = score(i) > threshold
                    starts = crossed & ~np.r_[False, crossed[:-1]]
                    episodes = times[starts]
                    first = int(episodes[0]) if len(episodes) else None
                    timely = eligible[i] and first is not None and onset <= first <= onset + 300
                    rows.append((delay, replicate, monitor, rank, key, points[i], int(normal[i]),
                                 int(eligible[i]), first, int(timely), len(episodes),
                                 times[-1]-times[0], calibration_flags, int(model.n_iter_[0])))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=200)
    args = parser.parse_args()
    out = Path("outputs/refits")
    out.mkdir(parents=True, exist_ok=True)
    header = ("delay,replicate,monitor,rank,batch,point,normal,eligible,first,timely,episodes,"
              "elapsed_seconds,calibration_flags,iterations")
    for delay in (60,120):
        runs = load(Path(os.environ.get("BATCH_DISTILLATION_DATA", "Batch_Distillation_v1.1.3")), delay)
        write_csv(out/f"bootstrap_{delay}.csv", header, evaluate(runs, args.repeats, delay))
        print(f"Finished {delay} s with {args.repeats} full refits per arm.", flush=True)


if __name__ == "__main__":
    main()
