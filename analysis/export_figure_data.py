"""Export the plotted values of Figures 1 and 2 as CSV.

Figure 1: held-out normal-batch flag rate and timely-detection rate of both monitors at
calibration ranks 1-3, for each classifier and delay (73-run cohort).
Figure 2: (a) timely detection against held-out normal-batch burden over the
calibration-relative threshold sweep and (b) cumulative timely detection by time after
onset at rank 1, for the 60-second logistic monitors.

Inputs:  outputs/thresholds/*_counts.csv (threshold_sweep.py);
         outputs/controls/curve.csv and delay.csv (control_analyses.py).
Outputs: outputs/figures/figure1_rank_sweep.csv, figure2a_burden_curve.csv,
         figure2b_time_to_detection.csv.
Paper:   Figures 1 and 2.

Usage:   python analysis/export_figure_data.py
"""

import csv
from pathlib import Path

OUT = Path("outputs/figures")
ARMS = ("timing", "composition", "placebo_shift", "residual")


def write(path, header, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def figure1():
    rows = []
    for model in ("logistic", "boosting"):
        for delay in ("60", "120"):
            with Path(f"outputs/thresholds/{model}_{delay}_counts.csv").open(newline="") as stream:
                counts = list(csv.DictReader(stream))
            for rank in ("1", "2", "3"):
                part = [r for r in counts if r["rank"] == rank]
                for monitor in ("timing", "composition"):
                    clean = sum(int(r[f"{monitor}_clean"]) for r in part)
                    normal = sum(int(r[f"{monitor}_normal"]) for r in part)
                    rows.append((model, delay, rank, monitor, f"{100 * normal / 200:.1f}", f"{100 * clean / 470:.2f}"))
    write(OUT / "figure1_rank_sweep.csv",
          ("model", "delay", "rank", "monitor", "normal_flag_pct", "timely_detection_pct"), rows)


def figure2():
    with Path("outputs/controls/curve.csv").open(newline="") as stream:
        curve = [r for r in csv.DictReader(stream) if r["model"] == "logistic" and r["delay"] == "60"]
    rows = []
    for arm in ARMS:
        best = {}
        for r in curve:
            if r["arm"] != arm:
                continue
            x = round(100 * int(r["normal_flags"]) / int(r["normal_replays"]), 1)
            y = 100 * int(r["timely"]) / int(r["fault_replays"])
            best[x] = max(best.get(x, 0.0), y)
        rows += [(arm, x, f"{y:.2f}") for x, y in sorted(best.items()) if x <= 60]
    write(OUT / "figure2a_burden_curve.csv", ("arm", "normal_flag_pct", "timely_detection_pct"), rows)
    with Path("outputs/controls/delay.csv").open(newline="") as stream:
        delay = [r for r in csv.DictReader(stream) if r["model"] == "logistic" and r["delay"] == "60"]
    rows = [(r["arm"], f"{int(r['horizon_seconds']) / 60:g}",
             f"{100 * int(r['timely_within_horizon']) / int(r['fault_replays']):.2f}")
            for r in delay if r["arm"] in ARMS]
    write(OUT / "figure2b_time_to_detection.csv", ("arm", "minutes_after_onset", "detected_pct"), rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    figure1()
    figure2()
