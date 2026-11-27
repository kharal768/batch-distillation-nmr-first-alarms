"""Labelled batches and spectra for every mixture in the archive.

Inputs:  the label and NMR archives.
Outputs: printed counts.
Paper:   Section 4.4 and Supplementary Section S5 (other mixtures).

Usage:   python analysis/audit_mixture_coverage.py
"""
import os

from collections import Counter
import csv
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile
p=Path(os.environ.get("BATCH_DISTILLATION_DATA", "Batch_Distillation_v1.1.3"))
with ZipFile(next(p.glob("00*.zip"))) as lab, ZipFile(next(p.glob("08*.zip"))) as nmr:
    tab={k.split("/",2)[2] for k in nmr.namelist() if "/tabular/" in k and k.endswith(".csv")}
    aln={k.split("/",2)[2] for k in nmr.namelist() if "/timeseries/" in k and k.endswith(".csv")}
    counts=Counter()
    for k in lab.namelist():
        if not k.endswith(".csv"):
            continue
        key=k.split("/",2)[2]
        y=[int(r[1]) for r in list(csv.reader(TextIOWrapper(lab.open(k),encoding="utf-8-sig")))[1:] if len(r)>1 and r[1].strip()]
        status="fault" if any(y) else "normal" if y else "unlabeled"
        counts[(key.split("/")[0],status,key in tab,key in aln)]+=1
    for k,n in sorted(counts.items()):
        print(k,n)
