"""Cohort counts and onset-reference sensitivity.

Counts the runs of the butan-1-ol, propan-2-ol and water mixture with matched labels,
sensors and interpolation flags, with tabular NMR, and with aligned NMR, and characterizes
the runs that have tabular but no aligned NMR. For every rank-1 threshold-sweep output it
then counts pre-onset, timely, late and absent first alarms of eligible fault batches, and
timely first alarms with the onset reference advanced or delayed by 30 seconds.

Inputs:  the four archives (environment variable BATCH_DISTILLATION_DATA, default
         Batch_Distillation_v1.1.3); outputs/thresholds/*_batch_outcomes.csv.
Outputs: printed counts.
Paper:   Table 1 and Section 2.1 (cohort counts); Table 6 and Supplementary Section S3
         (onset reference advanced or delayed by 30 s).

Usage:   python analysis/audit_cohort_and_onset.py
"""

import csv
import os
import re
from pathlib import Path
from zipfile import ZipFile

DATA_DIR = Path(os.environ.get("BATCH_DISTILLATION_DATA", "Batch_Distillation_v1.1.3"))
MIXTURE = "batch_dist_ternary_butan-1-ol+propan-2-ol+water/"


def archive_index(prefix, phase):
    """Mixture-relative CSV paths in one phase folder of one archive."""
    with ZipFile(next(DATA_DIR.glob(f"{prefix}_*.zip"))) as archive:
        names = set()
        for entry in archive.namelist():
            parts = entry.split("/", 2)
            if len(parts) == 3 and parts[1] == phase and parts[2].startswith(MIXTURE) and parts[2].endswith(".csv"):
                names.add(parts[2])
        return names


def cohort_counts():
    labels, sensors, flags = (archive_index(p, "Operation") for p in ("00", "01", "03"))
    tabular, aligned = archive_index("08", "tabular"), archive_index("08", "timeseries")
    matched = labels & sensors & flags
    tab = matched & tabular
    included = tab & aligned
    excluded = tab - aligned
    print({"matched": len(matched), "tabular": len(tab), "aligned": len(included),
           "excluded_normal": sum(bool(re.search(r"(?<!a)normal_experiment", k)) for k in excluded),
           "excluded_anomalous": sum("anormal_experiment" in k for k in excluded),
           "excluded_points": len({k.split("/")[-2] for k in excluded})})


def onset_shifts():
    for path in sorted(Path("outputs/thresholds").glob("*_batch_outcomes.csv")):
        with path.open(newline="") as stream:
            rows = [r for r in csv.DictReader(stream) if r["rank"] == "1" and r["eligible"] == "1"]
        for monitor in ("timing", "composition"):
            group = [r for r in rows if r["monitor"] == monitor]
            if len(group) != 470:
                raise ValueError(f"unexpected fault cohort in {path.name}")
            relative = [int(r["first_alarm_second"]) - int(r["onset_second"]) for r in group if r["first_alarm_second"]]
            print({"setting": path.name.replace("_batch_outcomes.csv", ""), "monitor": monitor,
                   "early": sum(x < 0 for x in relative),
                   "timely": sum(0 <= x <= 300 for x in relative),
                   "late": sum(x > 300 for x in relative),
                   "absent": len(group) - len(relative),
                   "minus30": sum(-30 <= x <= 270 for x in relative),
                   "plus30": sum(30 <= x <= 330 for x in relative)})


if __name__ == "__main__":
    cohort_counts()
    onset_shifts()
