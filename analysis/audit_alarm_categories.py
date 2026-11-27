"""Cohort table and first-alarm categories.

Writes the per-batch cohort table (onsets, NMR availability, sensor channels) and, for every
replay output, the counts of pre-onset, timely, late and absent first alarms, results on
the common observable-onset set and first flags per hour at risk.

Inputs:  the four archives; outputs/thresholds/*_batch_outcomes.csv; outputs/diagnostics/*.outcomes.csv.
Outputs: outputs/diagnostics/cohort.csv, outputs/diagnostics/alarm_audit.csv.
Paper:   Supplementary Table S6; Supplementary Sections S3 and S6.

Usage:   python analysis/audit_alarm_categories.py
"""
import os

from collections import Counter
import csv
from pathlib import Path
from zipfile import ZipFile
from sensitivity_replay import index, read, seconds

data = Path(os.environ.get("BATCH_DISTILLATION_DATA", "Batch_Distillation_v1.1.3"))
out = Path("outputs/diagnostics")
out.mkdir(parents=True, exist_ok=True)
with (ZipFile(next(data.glob("00_*.zip"))) as labels,
      ZipFile(next(data.glob("01_*.zip"))) as sensors,
      ZipFile(next(data.glob("03_*.zip"))) as flags,
      ZipFile(next(data.glob("08_*.zip"))) as nmr):
    lab, sen, flag = [index(z, "Operation") for z in (labels, sensors, flags)]
    tab, ali = [index(nmr, phase) for phase in ("tabular", "timeseries")]
    cohort = {}
    with (out / "cohort.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("batch", "point", "duration_seconds", "first_positive", "first_observable",
                         "tabular", "aligned", "in_primary_cohort", "sensor_channels"))
        for batch in sorted(lab.keys() & sen.keys() & flag.keys()):
            rows = read(labels, lab[batch])[1:]
            t = [seconds(r[0]) for r in rows]
            positive = next((stamp for stamp, r in zip(t, rows) if int(r[1]) > 0), None)
            observable = next((stamp for stamp, r in zip(t, rows) if r[1] == "2"), None)
            included = batch in tab and batch in ali
            flag_rows = read(flags, flag[batch])
            interpolated = flag_rows[0].index("Data_interpolated")
            first_observation = next(i for i,r in enumerate(flag_rows[1:]) if r[interpolated] == "0")
            grid_start = t[((first_observation+9)//10)*10]
            cohort[batch] = (t[-1] - t[0], observable, t[-1], grid_start)
            writer.writerow((batch, batch.split("/")[-2], t[-1]-t[0], positive, observable,
                             batch in tab, batch in ali, included, "|".join(read(sensors, sen[batch])[0][1:])))
    print("Cohort", len(cohort), len(cohort.keys() & tab), len(cohort.keys() & tab.keys() & ali.keys()))

def category(first, onset):
    if first is None:
        return "absent"
    return "early" if first < onset else "timely" if first <= onset + 300 else "late"

def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))

with (out / "alarm_audit.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(("setting","rank","monitor","distinct_fault_points","distinct_normal_points",
                     "early","timely","late","absent","flags","fault_replays","normal_replays",
                     "common_replays","common_first_positive","common_observable",
                     "shift30_timely_to_early","shift30_late_to_timely","normal_hours_at_risk","first_flags_per_hour_at_risk"))
    for path in sorted(list(Path("outputs/thresholds").glob("*_batch_outcomes.csv")) +
                       list(out.glob("*.outcomes.csv"))):
        replay_rows = rows(path)
        for rank in ("1","2","3"):
            for monitor in sorted({r["monitor"] for r in replay_rows}):
                use = [r for r in replay_rows if r["rank"] == rank and r["monitor"] == monitor]
                fault = [r for r in use if r["eligible"] == "1"]
                normal = [r for r in use if not r["onset_second"]]
                counts, common = Counter(), Counter()
                for r in fault:
                    first = int(r["first_alarm_second"]) if r["first_alarm_second"] else None
                    t = int(r["onset_second"])
                    observed = cohort[r["batch"]][1]
                    last_grid = cohort[r["batch"]][2] - (cohort[r["batch"]][0] % 10)
                    nominal = category(first,t)
                    counts[nominal] += 1
                    shifted = category(first,t+30)
                    counts[(nominal,shifted)] += 1
                    if observed is not None and observed > cohort[r["batch"]][2]-cohort[r["batch"]][0] and last_grid-observed >= 300:
                        common["n"] += 1
                        common["positive"] += nominal == "timely"
                        common["observable"] += category(first, observed) == "timely"
                assert sum(counts[k] for k in ("early","timely","late","absent")) == len(fault)
                points = lambda batch_rows: len({r["batch"].split("/")[-2] for r in batch_rows})
                exposure = sum((int(r["first_alarm_second"]) if r["first_alarm_second"] else
                                cohort[r["batch"]][2]-cohort[r["batch"]][0]%10)
                               - cohort[r["batch"]][3] for r in normal) / 3600
                normal_flags = sum(bool(r["first_alarm_second"]) for r in normal)
                writer.writerow((path.stem,rank,monitor,points(fault),points(normal),
                    *(counts[k] for k in ("early","timely","late","absent")),
                    sum(bool(r["first_alarm_second"]) for r in normal),len(fault),len(normal),
                    common["n"],common["positive"],common["observable"],
                    counts[("timely","early")],counts[("late","timely")],exposure,normal_flags/exposure))
