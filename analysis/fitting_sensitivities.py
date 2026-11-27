"""Fitting-target and sensor-channel sensitivities.

Refits the 60-second logistic replay with the fit target restricted to label zero and the
first 300 s after onset, and with pressure channel PY23 held constant.

Inputs:  the four archives.
Outputs: outputs/diagnostics/{early_target,exclude_pressure}_60.outcomes.csv.
Paper:   Table 6 (early target, PY23 removed); Supplementary Section S4.

Usage:   python analysis/fitting_sensitivities.py
"""
import os

from pathlib import Path
from sensitivity_replay import load, replay, write_csv

out = Path("outputs/diagnostics")
out.mkdir(parents=True, exist_ok=True)
runs = load(Path(os.environ.get("BATCH_DISTILLATION_DATA", "Batch_Distillation_v1.1.3")), 60)
# PY23 occupies index 16 in the routine sensor input. A constant
# column has no influence after standardization.
without_pressure = []
for key, time, label, onset, start, data in runs:
    features = data.copy()
    features[:, 16] = 0
    without_pressure.append((key,time,label,onset,start,features))
for name, batch_runs, early in (("early_target_60",runs,True),
                                ("exclude_pressure_60",without_pressure,False)):
    _, results, _ = replay(batch_runs,"logistic",10,early_target=early)
    write_csv(out/f"{name}.outcomes.csv",
              "repeat,fold,rank,monitor,batch,onset_second,first_alarm_second,threshold,eligible,clean",results)
