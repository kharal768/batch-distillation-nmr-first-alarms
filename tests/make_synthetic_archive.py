"""Write small synthetic archives with the same layout as Zenodo release 1.1.3.

The archives exist only to execute the analysis code end to end. Their values are
random and carry no information about the real plant. The cohort is built to match
the paper's structure: 91 runs with labels, sensors and flags; 82 of them with tabular
NMR; 73 with aligned NMR; 34 operating points in the 73-run cohort with 20 normal
batches, 47 eligible fault batches, four batches anomalous at operation start and two
with less than five minutes of follow-up.

Usage: python tests/make_synthetic_archive.py OUTPUT_DIR [--seconds 1500]
"""

import argparse
import csv
import io
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

MIXTURE = "batch_dist_ternary_butan-1-ol+propan-2-ol+water"
SENSORS = ["LS701", "LS702", "T701", "T702", "T703", "T704", "T705", "T706", "T708",
           "T709", "T711", "T712", "FT703", "FT704", "PDI701", "PDI702", "PY23", "FYI702"]
MECHANISMS = ["heater power reduced", "detergent injection", "reflux ratio changed",
              "output signal offset", "pump setpoint changed", None]
NAMES = ("00_Batch_Distillation_Plant_M-202210_Timeseries_Label_Anomaly_Metadata.zip",
         "01_Batch_Distillation_Plant_M-202210_Timeseries_Sensors.zip",
         "03_Batch_Distillation_Plant_M-202210_Timeseries_Sensor_Uncertainties.zip",
         "08_Batch_Distillation_Plant_M-202210_NMR_Composition.zip")


def clock(second):
    second = int(second)
    return f"{second // 3600:02d}:{second // 60 % 60:02d}:{second % 60:02d}"


def table(header, rows):
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return stream.getvalue()


def cohort():
    """Return (point, kind, tabular, aligned) tuples for 91 runs."""
    runs = []
    for p in range(20):                       # one primary normal batch at points 0-19
        runs.append((p, "normal", True, True))
    eligible_points = list(range(5, 28))      # 23 fault points, 15 shared with normals
    for i in range(47):
        runs.append((eligible_points[i % 23], "fault", True, True))
    for p in (28, 29, 30, 31):                # anomalous at operation start
        runs.append((p, "start", True, True))
    for p in (32, 33):                        # follow-up shorter than 300 s
        runs.append((p, "short", True, True))
    # 9 tabular-only runs: five normal, four anomalous, eight points incl. one new point
    for p, kind in ((1, "normal"), (2, "normal"), (3, "normal"), (5, "normal"),
                    (34, "normal"), (6, "fault"), (7, "fault"), (8, "start"), (34, "short")):
        runs.append((p, kind, True, False))
    # 9 runs without tabular NMR: three normal, six anomalous
    for p, kind in ((9, "normal"), (10, "normal"), (11, "normal"), (12, "fault"),
                    (13, "fault"), (14, "fault"), (15, "fault"), (16, "start"), (17, "fault")):
        runs.append((p, kind, False, False))
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    archives = [ZipFile(args.output / name, "w", ZIP_DEFLATED) for name in NAMES]
    labels, sensors, flags, nmr = archives
    runs = cohort()
    primary = [r for r in runs if r[2] and r[3]]
    assert len(runs) == 91 and len([r for r in runs if r[2]]) == 82 and len(primary) == 73
    assert len({r[0] for r in primary}) == 34
    assert sum(r[1] == "normal" for r in primary) == 20
    assert sum(r[1] == "fault" for r in primary) == 47
    start = 10 * 3600
    for index, (point, kind, tabular, aligned) in enumerate(runs):
        name = f"{'normal' if kind == 'normal' else 'anormal'}_experiment_{index:03d}"
        key = f"{MIXTURE}/OP{point:02d}/{name}"
        n = args.seconds if kind != "short" else 700
        t = start + np.arange(n)
        onset = {"normal": None, "start": 0, "short": n - 200}.get(kind, int(rng.integers(500, 900)))
        label = np.zeros(n, dtype=int)
        if onset is not None:
            blind = onset + int(rng.integers(20, 90))
            label[onset:] = 1
            label[blind:] = 2
            if kind == "fault":
                label[min(n - 1, blind + 400):] = 3
        mechanism = MECHANISMS[index % len(MECHANISMS)] if kind != "normal" else None
        level = rng.normal(0, 1, 18) + 0.4 * point
        drift = np.linspace(0, 1, n)[:, None] * rng.normal(0, 1, 18)
        x = level + drift + rng.normal(0, 0.3, (n, 18))
        if onset is not None:
            effect = np.zeros(18)
            effect[rng.choice(18, 3, replace=False)] = rng.normal(2.0, 0.5, 3)
            ramp = np.clip((np.arange(n) - onset) / 120, 0, 1)[:, None]
            x += ramp * effect
        interpolated = (rng.random(n) < 0.02).astype(int)
        if index == 5:
            interpolated[0] = 1
        prefix = f"{MIXTURE}/OP{point:02d}/{name}"
        for archive, top, body in (
            (labels, "00_labels", table(["Time", "Label"], zip(map(clock, t), label))),
            (sensors, "01_sensors", table(["Time", *SENSORS],
                                          [[clock(s), *np.round(v, 4)] for s, v in zip(t, x)])),
            (flags, "03_flags", table(["Time", "Data_interpolated"], zip(map(clock, t), interpolated))),
        ):
            archive.writestr(f"{top}/Operation/{prefix}.csv", body)
        perturbation = "null" if mechanism is None else mechanism
        labels.writestr(f"00_labels/metadata/{prefix}.yaml",
                        f"Experiment:\n  Run: {name}\n  Events:\n    Perturbation: {perturbation}\n")
        if not tabular:
            continue
        stamps = np.arange(t[0] + int(rng.integers(0, 60)), t[-1], 75)
        rows = []
        base = np.array([0.15, 0.25, 0.60]) * (1 + 0.05 * point / 34)
        for j, s in enumerate(stamps):
            frac = np.abs(base + rng.normal(0, 0.01, 3) + np.array([0.0005, -0.0003, 0]) * j)
            if onset is not None and s - t[0] > onset and mechanism == "detergent injection":
                frac[0] *= 1.4
            frac = frac / frac.sum()
            stem = f"20221005-{clock(s).replace(':', '')}"
            if j == 3:
                frac[1] = -0.01                     # one nonpositive fraction per run
            rows.append([f"{stem}_spectrum", *frac])
            nmr.writestr(f"08_nmr/raw_spectra/{prefix}/{stem}/acqu.par",
                         f'startTime = "2022-10-05T{clock(s + 1)}"\ntotalAcquisitionTime = 18.5\n'
                         f'Sample = "Unknown"\n')
        rows.append(["unparsed_spectrum", 0.2, 0.2, 0.6])
        nmr.writestr(f"08_nmr/tabular/{prefix}.csv",
                     table(["Filename", "x_butan-1-ol", "x_propan-2-ol", "x_water"], rows))
        if aligned:
            nmr.writestr(f"08_nmr/timeseries/{prefix}.csv", table(["Time", "x_water"], [[clock(t[0]), 0.6]]))
    for archive in archives:
        archive.close()
    print("wrote", len(runs), "synthetic runs to", args.output)


if __name__ == "__main__":
    main()
