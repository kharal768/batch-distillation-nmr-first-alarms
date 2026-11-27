"""Sensor-history, reshuffled-fold and sensors-only replays.

Runs the paired replay with one minute of sensor history added to both arms, with
operating points reshuffled into new folds in each repeat, and with routine sensors only,
for both delays.

Inputs:  the four archives.
Outputs: outputs/diagnostics/{temporal,resplit,logistic_sensors,boosting_sensors}_<delay>.{outcomes,splits}.csv.
Paper:   Table 6 (sensor history, reshuffled folds); Section 3.6 input ablation (sensors alone).

Usage:   python analysis/temporal_and_split_replay.py
"""
import os

from pathlib import Path
import argparse
import numpy as np
from sensitivity_replay import load, replay, write_csv

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", type=Path, default=Path(os.environ.get("BATCH_DISTILLATION_DATA", "Batch_Distillation_v1.1.3")))
parser.add_argument("--output", type=Path, default=Path("outputs/diagnostics"))
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)

for delay in (60, 120):
    runs = load(args.data, delay)
    temporal = []
    for key, t, y, onset, start, x in runs:
        # The time-index lookup uses only observations available at the current decision.
        prev = np.maximum(0, np.searchsorted(t, t - 60, side="right") - 1)
        change = x[:, :18] - x[prev, :18]
        temporal.append((key, t, y, onset, start,
                         np.column_stack((change, x))))
    # 36 sensor features, two usability features, and two composition values.
    for name, data, algo, widths in (
        ("temporal", temporal, "logistic", (38, 40)),
        ("resplit", runs, "logistic", (20, 22)),
        ("logistic_sensors", runs, "logistic", (18, 22)),
        ("boosting_sensors", runs, "boosting", (18, 22)),
    ):
        assignments, outcomes, _ = replay(data, algo, 10, widths, resplit=name=="resplit")
        stem = args.output / f"{name}_{delay}"
        write_csv(stem.with_suffix(".splits.csv"), "repeat,fold,role,batch,operating_point", assignments)
        write_csv(stem.with_suffix(".outcomes.csv"),
                  "repeat,fold,rank,monitor,batch,onset_second,first_alarm_second,threshold,eligible,clean", outcomes)
