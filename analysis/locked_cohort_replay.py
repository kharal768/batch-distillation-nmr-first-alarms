"""82-run cohort with the 73-run fold assignments and calibration points retained.

Assigns each added run to the fold of its operating point in the 73-run split, refits the
60-second logistic monitors and reports rank-2 counts for all runs and for the 73-run
subset.

Inputs:  the four archives; outputs/thresholds/logistic_60_splits.csv.
Outputs: outputs/expanded/locked_cohort.csv; printed counts.
Paper:   Section 3.5 (rank-2 contrast under retained assignments); Supplementary Section S6.

Usage:   python analysis/locked_cohort_replay.py
"""
import os

import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from sensitivity_replay import load, write_csv

data = Path(os.environ.get("BATCH_DISTILLATION_DATA", "Batch_Distillation_v1.1.3"))
runs = {r[0]: r for r in load(data, 60, use_aligned=False)}
with Path("outputs/thresholds/logistic_60_splits.csv").open(newline="") as f:
    splits = list(csv.DictReader(f))
primary_fold = {r["batch"]: int(r["fold"]) for r in splits if r["role"] == "test"}
assert len(primary_fold) == 73
point = lambda key: key.split("/")[-2]
fold_by_point = {point(k): v for k,v in primary_fold.items()}
assert all(fold_by_point[point(k)] == v for k,v in primary_fold.items())
size = Counter(primary_fold.values())
for group in sorted({point(k) for k in runs} - fold_by_point.keys()):
    selected = min(range(5), key=lambda i: (size[i], i))
    fold_by_point[group] = selected
    size[selected] += sum(point(k)==group for k in runs)
calibrations = defaultdict(list)
for row in splits:
    if row["role"] == "calibration":
        calibrations[int(row["repeat"]), int(row["fold"])].append(row["batch"])

out = []
for (repeat, fold), cal in sorted(calibrations.items()):
    assert len(cal) == 5 and all(fold_by_point[point(k)] != fold for k in cal)
    test = [k for k in runs if fold_by_point[point(k)] == fold]
    fit = [k for k in runs if k not in test and point(k) not in {point(c) for c in cal}]
    assert {point(k) for k in fit}.isdisjoint({point(k) for k in test + cal})
    labels = np.concatenate([runs[k][2] for k in fit])
    weights = np.concatenate([np.full(len(runs[k][1]),1/len(runs[k][1])) for k in fit])
    weights *= len(weights)/len(fit)
    for monitor, width in (("timing",20),("composition",22)):
        x = np.concatenate([runs[k][5][:,:width] for k in fit])
        scaler = StandardScaler().fit(x)
        clf = LogisticRegression(max_iter=500,class_weight="balanced")
        clf.fit(scaler.transform(x),labels,sample_weight=weights)

        def score(k):
            return clf.decision_function(scaler.transform(runs[k][5][:,:width]))

        threshold = sorted((score(k).max() for k in cal), reverse=True)[1]
        for k in test:
            _, t, _, onset, start, _ = runs[k]
            alarm = t[score(k)>threshold]
            eligible = onset is not None and onset>start and t[-1]-onset>=300
            timely = eligible and bool(len(alarm)) and onset<=alarm[0]<=onset+300
            out.append((repeat,fold,k,monitor,int(k in primary_fold),int(eligible),int(timely),
                        int(onset is None),int(onset is None and len(alarm)>0)))
path = Path("outputs/expanded")
path.mkdir(parents=True, exist_ok=True)
write_csv(path/"locked_cohort.csv",
          "repeat,fold,batch,monitor,primary,eligible,timely,normal,flag",out)
for monitor in ("timing","composition"):
    for cohort in ("all","primary"):
        rows = [r for r in out if r[3]==monitor and (cohort=="all" or r[4])]
        print(monitor,cohort,tuple(sum(r[i] for r in rows) for i in (5,6,7,8)))
print("fold totals",Counter(fold_by_point[point(k)] for k in runs))
