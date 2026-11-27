"""Batch-level gains and losses and result release around them.

For each rank-1 setting, counts the batches and operating points with discordant timely
detections and records whether a usable result had been released in the preceding minute.

Inputs:  the four archives; outputs/thresholds/*_batch_outcomes.csv.
Outputs: outputs/diagnostics/discordance_audit.csv.
Paper:   Supplementary Section S2.

Usage:   python analysis/audit_discordance.py
"""
import os

import csv
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from sensitivity_replay import load

root = Path("outputs/thresholds")
out = Path("outputs/diagnostics")
out.mkdir(parents=True, exist_ok=True)
with (out / "discordance_audit.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(("model","delay","nonzero_fault_points","nonzero_normal_points","direction",
                     "distinct_batches","distinct_points","outcomes","no_usable_result",
                     "released_within_60_seconds","released_more_than_60_seconds_ago"))
    for delay in (60,120):
        batch_data = {run[0]: (run[1],run[5]) for run in load(Path(os.environ.get("BATCH_DISTILLATION_DATA", "Batch_Distillation_v1.1.3")),delay)}
        for model in ("logistic","boosting"):
            pairs = defaultdict(dict)
            with (root/f"{model}_{delay}_batch_outcomes.csv").open(newline="") as source:
                for row in csv.DictReader(source):
                    if row["rank"] == "1":
                        pairs[row["batch"],row["repeat"]][row["monitor"]] = row
            point_delta = {"fault": Counter(), "normal": Counter()}
            ages, batches = defaultdict(Counter), defaultdict(set)
            for (batch,_), pair in pairs.items():
                base, comp = pair["timing"], pair["composition"]
                point = batch.split("/")[-2]
                if not base["onset_second"]:
                    point_delta["normal"][point] += bool(comp["first_alarm_second"])-bool(base["first_alarm_second"])
                if base["eligible"] != "1":
                    continue
                delta = int(comp["clean"])-int(base["clean"])
                point_delta["fault"][point] += delta
                if delta:
                    direction = "gain" if delta > 0 else "loss"
                    row = comp if delta > 0 else base
                    times, features = batch_data[batch]
                    i = np.searchsorted(times,int(row["first_alarm_second"]))
                    assert times[i] == int(row["first_alarm_second"])
                    state = ("none" if features[i,18] == 0 else
                             "recent" if features[i,19] <= np.log1p(60) else "older")
                    ages[direction][state] += 1
                    batches[direction].add(batch)
            for direction in ("gain","loss"):
                writer.writerow((model,delay,
                    *(sum(v != 0 for v in point_delta[k].values()) for k in ("fault","normal")),
                    direction,len(batches[direction]),
                    len({k.split("/")[-2] for k in batches[direction]}),sum(ages[direction].values()),
                    *(ages[direction][state] for state in ("none","recent","older"))))
