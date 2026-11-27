"""Effective fitting weight by label phase.

Reports the share of the fitting weight carried by label-zero, blind, observable and
recovery rows in every primary fit of both classifier families.

Inputs:  the four archives; outputs/thresholds/*_splits.csv.
Outputs: outputs/diagnostics/weight_audit.csv.
Paper:   Supplementary Section S4.

Usage:   python analysis/audit_fitting_weights.py
"""
import os

import csv
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from sensitivity_replay import index, read

data = Path(os.environ.get("BATCH_DISTILLATION_DATA", "Batch_Distillation_v1.1.3"))
phase_by_batch = {}
with (ZipFile(next(data.glob("00_*.zip"))) as labels,
      ZipFile(next(data.glob("03_*.zip"))) as flags):
    label_index, flag_index = [index(z, "Operation") for z in (labels,flags)]
    for key in label_index.keys() & flag_index.keys():
        lab, flag = read(labels,label_index[key]),read(flags,flag_index[key])
        col = flag[0].index("Data_interpolated")
        first = next(i for i, row in enumerate(flag[1:]) if row[col] == "0")
        code = [int(row[1]) for row in lab[1:]]
        assert set(code) <= {0,1,2,3}
        phase_by_batch[key] = np.bincount(code[((first+9)//10)*10::10], minlength=4)

out = Path("outputs/diagnostics")
out.mkdir(parents=True, exist_ok=True)
with (out/"weight_audit.csv").open("w",newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(("classifier","repeat","fold","fit_batches","fit_rows","normal_share",
                     "blind_share","observable_share","recovery_share","minimum_batch_weight_share",
                     "maximum_batch_weight_share"))
    for model in ("logistic","boosting"):
        fits = defaultdict(list)
        with Path(f"outputs/thresholds/{model}_60_splits.csv").open(newline="") as splits:
            for row in csv.DictReader(splits):
                if row["role"] == "fit":
                    fits[row["repeat"],row["fold"]].append(phase_by_batch[row["batch"]])
        for (repeat,fold), counts in fits.items():
            n = np.asarray(counts)
            supplied = n / n.sum(axis=1, keepdims=True)
            balance = (supplied if model=="logistic" else n).sum(axis=0)
            multipliers = np.array([1/balance[0]] + [1/balance[1:].sum()]*3)
            adjusted = supplied*multipliers
            weights = adjusted/adjusted.sum()
            writer.writerow((model,repeat,fold,len(n),n.sum(),*weights.sum(axis=0),
                             weights.sum(axis=1).min(),weights.sum(axis=1).max()))
