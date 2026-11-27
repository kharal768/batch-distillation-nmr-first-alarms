"""Summaries of the full-refit replicates.

Reports composition-minus-timing percentile ranges, mean rank-2 rates and detection at a
common held-out burden interpolated between ranks 1 and 2.

Inputs:  outputs/refits/bootstrap_<delay>.csv.
Outputs: outputs/refits/summary_<delay>.csv; printed summaries.
Paper:   Table 3; Section 3.2 (rank-2 means); Section 3.5 (equal-burden interpolation).

Usage:   python analysis/summarize_full_refits.py
"""

from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

out = Path("outputs/refits")
for delay in (60,120):
    arms = defaultdict(list)
    with (out/f"bootstrap_{delay}.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            arms[int(r["replicate"]),r["monitor"],int(r["rank"])].append(r)
    stats = []
    for key, rows in sorted(arms.items()):
        normal = [r for r in rows if r["normal"] == "1"]
        fault = [r for r in rows if r["eligible"] == "1"]
        stats.append((*key,len(normal),len(fault),sum(bool(r["first"]) for r in normal)/len(normal),
                      sum(int(r["timely"]) for r in fault)/len(fault),
                      sum(int(r["episodes"]) for r in normal)*3600 /
                      sum(int(r["elapsed_seconds"]) for r in normal),
                      int(rows[0]["calibration_flags"]),int(rows[0]["iterations"])))
    with (out/f"summary_{delay}.csv").open("w",newline="") as stream:
        w = csv.writer(stream)
        w.writerow(("replicate","monitor","rank","normal_n","fault_n","flag_rate","detection_rate",
                    "episodes_per_normal_hour","calibration_flags","fit_iterations"))
        w.writerows(stats)
    for rank in (1,2):
        rates = {}
        for monitor in ("timing","composition"):
            x = np.array([r[3:] for r in stats if r[1:3] == (monitor,rank)])
            rates[monitor] = x
            print(delay,rank,monitor,"avg",x[:,2:5].mean(axis=0),
                  "cal flags",np.unique(x[:,5],return_counts=True),"max iterations",x[:,6].max())
        delta = rates["composition"][:,2:5] - rates["timing"][:,2:5]
        print("composition minus timing",np.quantile(delta,[.025,.5,.975],axis=0).round(4))
    # At common held-out flag burden, interpolate the expected timely rate
    # under a mixture of adjacent rank policies. This uses test labels.
    burden = {}
    for monitor in ("timing","composition"):
        curve = []
        for rank in (1,2):
            rows = [r for r in stats if r[1:3] == (monitor,rank)]
            curve.append(tuple(np.mean([r[5:7] for r in rows],axis=0)))
        burden[monitor] = np.array(curve)
    low = max(c[0,0] for c in burden.values())
    high = min(c[1,0] for c in burden.values())
    if low < high:
        achieved = (low+high)/2
        print("descriptive common achieved burden",achieved,
              {m:np.interp(achieved,c[:,0],c[:,1]) for m,c in burden.items()})
