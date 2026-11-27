"""Timely detections by documented perturbation group.

Groups eligible fault batches by the perturbation descriptions in the run metadata and
counts rank-1 timely detections per group and setting.

Inputs:  the label archive; outputs/thresholds/*_batch_outcomes.csv.
Outputs: outputs/refits/fault_groups.csv; printed counts.
Paper:   Section 3.7 (material-intervention group); Supplementary Section S7.

Usage:   python analysis/summarize_fault_groups.py
"""
import os

from collections import Counter, defaultdict
import csv
from pathlib import Path
import re
from zipfile import ZipFile

from sensitivity_replay import write_csv


def mechanism(entry):
    x = entry.lower()
    if "output signal" in x or "sensor placement" in x:
        return "sensor"
    if any(word in x for word in ("injection","detergent","syringe","ingress","sealed sample","recirculate")):
        return "material"
    if any(word in x for word in ("heater","reflux ratio","actuators","pump","setpoint","thermostat","heat input")):
        return "operation"
    return "other"


with ZipFile(next(Path(os.environ.get("BATCH_DISTILLATION_DATA", "Batch_Distillation_v1.1.3")).glob("00*.zip"))) as archive:
    groups = {}
    for name in archive.namelist():
        if not name.endswith(".yaml") or "/batch_dist_ternary_butan-1-ol+propan-2-ol+water/" not in name:
            continue
        text = archive.read(name).decode(errors="replace")
        descriptions = re.findall(r"(?m)^ {4}Perturbation: *([^\r\n]+)",text)
        classes = {mechanism(x) for x in descriptions if x.strip() not in ("null","")}
        groups[name.split("/",2)[2][:-5]+".csv"] = (
            "unknown" if not classes else "mixed" if len(classes)>1 else next(iter(classes)))
rows = []
for path in sorted(Path("outputs/thresholds").glob("*batch_outcomes.csv")):
    counts, batches = Counter(), defaultdict(set)
    with path.open(newline="") as stream:
        for r in csv.DictReader(stream):
            if r["rank"] == "1" and r["eligible"] == "1":
                group = groups[r["batch"]]
                batches[group].add(r["batch"])
                counts[group,r["monitor"]] += int(r["clean"])
    assert sum(map(len,batches.values())) == 47
    for key, values in sorted(batches.items()):
        rows.append((path.stem,key,len(values),counts[key,"timing"],counts[key,"composition"]))
out = Path("outputs/refits")
out.mkdir(parents=True, exist_ok=True)
write_csv(out/"fault_groups.csv",
          "setting,batch_mechanism_group,batches,timing_timely,composition_timely",rows)
print(*rows,sep="\n")
