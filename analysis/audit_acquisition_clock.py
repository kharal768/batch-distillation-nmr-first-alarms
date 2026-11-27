"""Filename clock against raw acquisition headers.

Joins each tabular spectrum to the raw acquisition header of the same batch and spectrum
identifier and reports the offset between the filename timestamp and the header start time,
and the recorded acquisition duration. Requires the raw spectra in the NMR archive.

Inputs:  the NMR archive with raw_spectra; outputs/diagnostics/cohort.csv.
Outputs: outputs/refits/clock_audit.csv; printed summaries.
Paper:   Section 2.1 (header offsets); Supplementary Section S5.

Usage:   python analysis/audit_acquisition_clock.py
"""
import os

from collections import Counter
import csv
from datetime import datetime
from pathlib import Path
import re
from zipfile import ZipFile

from sensitivity_replay import index, read, write_csv

data = Path(os.environ.get("BATCH_DISTILLATION_DATA", "Batch_Distillation_v1.1.3"))
with Path("outputs/diagnostics/cohort.csv").open(newline="") as source:
    batches = {r["batch"] for r in csv.DictReader(source) if r["in_primary_cohort"] == "True"}
assert len(batches) == 73
out = Path("outputs/refits")
out.mkdir(parents=True, exist_ok=True)
all_rows = []
with ZipFile(next(data.glob("08*.zip"))) as archive:
    sources = index(archive, "tabular")
    metadata = {}
    for file in archive.namelist():
        pieces = file.split("/")
        if len(pieces) != 7 or pieces[1] != "raw_spectra" or pieces[-1] != "acqu.par":
            continue
        batch = "/".join(pieces[2:5]) + ".csv"
        if batch in batches:
            metadata[batch,pieces[-2]] = file
    for batch in sorted(batches):
        for row in read(archive, sources[batch])[1:]:
            name = row[0]
            stem = re.match(r".*?\d{8}-\d{6}", name)
            if stem is None:
                all_rows.append((batch,name,"no_filename_clock","","","","",""))
                continue
            key = stem.group()
            file = metadata.get((batch,key))
            filename_time = datetime.strptime(key[-15:], "%Y%m%d-%H%M%S")
            if not file:
                all_rows.append((batch,name,"no_raw_match",filename_time,"","","",""))
                continue
            raw = dict(line.split("=",1) for line in archive.read(file).decode(errors="replace").splitlines() if "=" in line)
            fields = {k.strip():v.strip().strip('"') for k,v in raw.items()}
            raw_clock = fields.get("startTime")
            if not raw_clock:
                all_rows.append((batch,name,"no_header_start",filename_time,"","","",""))
                continue
            stamp = datetime.fromisoformat(raw_clock)
            all_rows.append((batch,name,"matched",filename_time,stamp,(stamp-filename_time).total_seconds(),
                             fields.get("totalAcquisitionTime",""),fields.get("Sample","")))

write_csv(out/"clock_audit.csv",
          "batch,tabular_name,status,filename_clock,header_start,header_minus_filename_s,header_acquisition_duration,header_sample",
          all_rows)
print(Counter(r[2] for r in all_rows))
matched = [r for r in all_rows if r[2]=="matched"]
if matched:
    d = [r[5] for r in matched]
    print("clock differences",min(d),max(d),"within 5 s",sum(abs(v)<=5 for v in d))
    print("sample",Counter(r[-1] for r in matched).most_common(10))
    durations = sorted(float(r[6]) for r in matched if str(r[6]).strip())
    if durations:
        middle = durations[len(durations)//2]
        print("acquisition duration seconds: min",durations[0],"median",middle,"max",durations[-1])
