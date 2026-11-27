"""Run the control and alternative-input analyses from the raw archives and write CSV summaries.

The script reuses the primary feature construction (sensitivity_replay.load), the
primary outer folds, calibration draws and rank rule, and adds:

* placebo arms: the two composition inputs are replaced by values that keep the
  availability and age pattern but carry no timing information about the fault
  (within-batch circular shift of the spectrum sequence) or no information at all
  (independent noise with the pooled mean and standard deviation);
* residual composition inputs: measured log-ratios minus a soft-sensor prediction from
  routine sensors and elapsed operation time, fitted on normal fitting batches only,
  optionally with the rate of change between consecutive usable spectra;
* a normal-only MEWMA monitor (no fault labels used in fitting) for every input arm;
* detection at matched held-out normal-batch burden from a calibration-relative
  threshold sweep, with operating-point bootstrap intervals;
* time-to-detection curves, alarms per in-control hour (normal batches and the
  pre-onset part of fault batches) and pre-onset first-alarm counts;
* leave-one-perturbation-group-out evaluation of the supervised logistic monitor;
* a positive control that adds a fault-aligned shift of known size (in units of the
  pooled within-batch standard deviation of normal batches) to the log-ratios, or to the
  residual inputs (rinject_*), of every spectrum acquired after labelled onset, to show
  what gain the replay can recover;
* timing-only and composition-only arms without routine sensors;
* an elapsed-time-referenced MEWMA monitor that standardizes every input against the
  normal fitting batches' mean and spread in 300-second bins of elapsed operation time.

Paper:   Tables 4, 5 and 7; Figure 2; Supplementary Tables S3 and S4; Sections 3.3-3.5
         (placebos, residual inputs, MEWMA monitors, positive control, matched burden,
         response windows, alarm episodes per in-control hour).

Usage:
    python analysis/control_analyses.py DATA_DIR outputs/controls
    python analysis/control_analyses.py DATA_DIR outputs/controls_82 --all-tabular --skip-logo
    python analysis/control_analyses.py DATA_DIR outputs/positive --models logistic aligned         --arms timing composition timing_only composition_only inject_0.5 inject_1 inject_2 --skip-logo
"""

import argparse
import csv
import re
import zlib
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from sensitivity_replay import index, load, read, seconds, write_csv

ARMS = ("timing", "composition", "placebo_shift", "placebo_noise", "residual", "residual_rate")
EXTRA = ("timing_only", "composition_only", "inject_0.5", "inject_1", "inject_2", "inject_5", "inject_10",
         "rinject_0.5", "rinject_1", "rinject_2")   # rinject = shift added to the residual input
REFERENCE = {"composition_only": "timing_only"}   # every other arm is compared with "timing"
BIN = 300                                           # seconds per elapsed-time reference bin
DELTAS = np.round(np.arange(-2.0, 1.01, 0.05), 2)   # threshold = c1 + delta * (c1 - c5)
BURDENS = (0.10, 0.20, 0.30)
HORIZONS = np.arange(0, 1801, 30)
WINDOW = 300


def mechanism(entry):
    """Same grouping rule as summarize_fault_groups.py."""
    x = entry.lower()
    if "output signal" in x or "sensor placement" in x:
        return "sensor"
    if any(w in x for w in ("injection", "detergent", "syringe", "ingress", "sealed sample", "recirculate")):
        return "material"
    if any(w in x for w in ("heater", "reflux ratio", "actuators", "pump", "setpoint", "thermostat", "heat input")):
        return "operation"
    return "other"


def archive_details(directory, keys, delay, runs):
    """Return spectrum sequences, observable onsets and perturbation groups per batch."""
    out = {}
    with ZipFile(next(directory.glob("00_*.zip"))) as lab, ZipFile(next(directory.glob("08_*.zip"))) as nmr:
        labels, tabular = index(lab, "Operation"), index(nmr, "tabular")
        groups = {}
        for name in lab.namelist():
            if name.endswith(".yaml") and "/batch_dist_ternary_butan-1-ol+propan-2-ol+water/" in name:
                text = lab.read(name).decode(errors="replace")
                found = {mechanism(x) for x in re.findall(r"(?m)^ {4}Perturbation: *([^\r\n]+)", text)
                         if x.strip() not in ("null", "")}
                groups[name.split("/", 2)[2][:-5] + ".csv"] = (
                    "unknown" if not found else "mixed" if len(found) > 1 else next(iter(found)))
        for key, t, y, onset, start, x in runs:
            rows = read(lab, labels[key])[1:]
            clocks = np.array([seconds(r[0]) for r in rows])
            observable = next((s for s, r in zip(clocks, rows) if r[1].strip() == "2"), None)
            spectra = read(nmr, tabular[key])
            legacy = ("x_Butanol", "x_Propanol", "x_Water")
            names = legacy if all(n in spectra[0] for n in legacy) else ("x_butan-1-ol", "x_propan-2-ol", "x_water")
            cols = [spectra[0].index(n) for n in names]
            comp = {}
            for row in spectra[1:]:
                stamp = re.search(r"\d{8}-(\d\d)(\d\d)(\d\d)", row[0])
                values = np.array([float(row[j] or "nan") for j in cols])
                if stamp and np.all(values > 0) and abs(values.sum() - 1) < 1e-6:
                    s = seconds(":".join(stamp.groups()))
                    if clocks[0] <= s <= clocks[-1]:
                        comp[s] = np.log(values[:2] / values[2])
            stamps = np.array(sorted(comp), dtype=int)
            ratios = np.array([comp[s] for s in stamps]).reshape(-1, 2)
            selected = np.searchsorted(stamps + delay, t, side="right") - 1
            has = selected >= 0
            # The recomputed selection must reproduce the primary composition features exactly.
            assert np.array_equal(has, x[:, 18] == 1), key
            assert np.allclose(ratios[selected[has]], x[has, 20:22]), key
            out[key] = dict(stamps=stamps, ratios=ratios, selected=selected,
                            observable=observable, group=groups.get(key, "unknown"))
    return out


class Cohort:
    def __init__(self, directory, delay, all_tabular):
        self.runs = load(directory, delay, use_aligned=not all_tabular)
        self.keys = [r[0] for r in self.runs]
        self.detail = archive_details(directory, self.keys, delay, self.runs)
        self.points = np.array([k.split("/")[-2] for k in self.keys])
        self.normal = np.array([r[3] is None for r in self.runs])
        self.eligible = np.array([r[3] is not None and r[3] > r[4] and r[1][-1] - r[3] >= WINDOW
                                  for r in self.runs])
        usable = np.concatenate([d["ratios"] for d in self.detail.values() if len(d["ratios"])])
        self.noise_mean, self.noise_sd = usable.mean(axis=0), usable.std(axis=0)
        within = [d["ratios"] - d["ratios"].mean(axis=0) for k, d in self.detail.items()
                  if len(d["ratios"]) > 1 and self.normal[self.keys.index(k)]]
        self.within_sd = np.concatenate(within).std(axis=0)
        self.rate = {}
        for key, d in self.detail.items():
            r, s = d["ratios"], d["stamps"]
            rate = np.zeros_like(r)
            if len(r) > 1:
                rate[1:] = (r[1:] - r[:-1]) / (np.diff(s)[:, None] / 60)
            self.rate[key] = rate

    def spectrum_rows(self, i):
        """Sensor vector at the latest decision at or before each spectrum time, plus elapsed time."""
        key, t, _, _, start, x = self.runs[i]
        s = self.detail[key]["stamps"]
        row = np.clip(np.searchsorted(t, s, side="right") - 1, 0, len(t) - 1)
        return np.column_stack((x[row, :18], np.log1p(s - start)))

    def fit_soft_sensor(self, fit_normals):
        z = [self.spectrum_rows(i) for i in fit_normals if len(self.detail[self.keys[i]]["stamps"])]
        target = [self.detail[self.keys[i]]["ratios"] for i in fit_normals
                  if len(self.detail[self.keys[i]]["stamps"])]
        scaler = StandardScaler().fit(np.concatenate(z))
        model = Ridge(alpha=1.0).fit(scaler.transform(np.concatenate(z)), np.concatenate(target))
        return scaler, model

    def features(self, i, arm, soft=None):
        key, _, _, _, _, x = self.runs[i]
        d = self.detail[key]
        sel, has = d["selected"], d["selected"] >= 0
        base = x[:, :20]
        if arm == "timing":
            return base
        if arm == "composition":
            return x[:, :22]
        if arm == "timing_only":
            return x[:, 18:20]
        if arm == "composition_only":
            return x[:, 18:22]
        if arm.startswith("inject_"):
            size = float(arm.split("_")[1])
            onset = self.runs[i][3]
            values = x[:, 20:22].copy()
            if onset is not None and len(d["ratios"]):
                after = np.zeros(len(x), bool)
                after[has] = d["stamps"][sel[has]] >= onset
                values[after] += size * self.within_sd
            return np.column_stack((base, values))
        values = np.zeros((len(x), 2))
        if arm == "placebo_shift" and len(d["ratios"]):
            m = len(d["ratios"])
            values[has] = d["ratios"][(sel[has] + m // 2) % m]
        elif arm == "placebo_noise" and len(d["ratios"]):
            rng = np.random.default_rng(zlib.crc32(key.encode()))
            noise = rng.normal(self.noise_mean, self.noise_sd, d["ratios"].shape)
            values[has] = noise[sel[has]]
        elif (arm in ("residual", "residual_rate") or arm.startswith("rinject_")) and len(d["ratios"]):
            scaler, model = soft
            residual = d["ratios"] - model.predict(scaler.transform(self.spectrum_rows(i)))
            values[has] = residual[sel[has]]
            if arm.startswith("rinject_") and self.runs[i][3] is not None:
                after = np.zeros(len(x), bool)
                after[has] = d["stamps"][sel[has]] >= self.runs[i][3]
                values[after] += float(arm.split("_")[1]) * self.within_sd
            if arm == "residual_rate":
                rate = np.zeros((len(x), 2))
                rate[has] = self.rate[key][sel[has]]
                return np.column_stack((base, values, rate))
        if arm == "residual_rate":
            return np.column_stack((base, values, np.zeros((len(x), 2))))
        return np.column_stack((base, values))


def ewma(z, lam=0.2):
    out = np.empty_like(z)
    state = np.zeros(z.shape[1])
    for k in range(len(z)):
        state = lam * z[k] + (1 - lam) * state
        out[k] = state
    return out


def reference_scaler(cohort, feats, normals):
    """Mean and spread of each input per elapsed-time bin over the normal fitting batches."""
    rows = np.concatenate([feats[i] for i in normals])
    bins = np.concatenate([(cohort.runs[i][1] - cohort.runs[i][4]) // BIN for i in normals]).astype(int)
    width = bins.max() + 1
    mean0, sd0 = rows.mean(axis=0), rows.std(axis=0)
    mean = np.tile(mean0, (width, 1))
    sd = np.tile(np.where(sd0 > 0, sd0, 1.0), (width, 1))
    for b in range(width):
        part = rows[bins == b]
        if len(part) >= 30:
            mean[b] = part.mean(axis=0)
            sd[b] = np.maximum(part.std(axis=0), 0.1 * sd[b])
    def transform(i):
        b = np.minimum((cohort.runs[i][1] - cohort.runs[i][4]) // BIN, width - 1).astype(int)
        return (feats[i] - mean[b]) / sd[b]
    return transform


def replay(cohort, model, repeats, exclude_group=None, seed_stride=1000, arms=ARMS):
    """Yield (repeat, fold, arm, calibration maxima, {test index: scores})."""
    groups = cohort.points
    folds = list(GroupKFold(5).split(groups, groups=groups))
    for seed in range(repeats):
        for fold, (train, test) in enumerate(folds):
            normals = sorted({groups[i] for i in train if cohort.normal[i]})
            chosen = set(np.random.default_rng(seed * seed_stride + fold).choice(normals, 5, replace=False))
            fit = [i for i in train if groups[i] not in chosen]
            if exclude_group is not None:
                fit = [i for i in fit if cohort.normal[i] or cohort.detail[cohort.keys[i]]["group"] != exclude_group]
            cal = [min((i for i in train if groups[i] == p and cohort.normal[i]), key=lambda i: cohort.keys[i])
                   for p in sorted(chosen)]
            fit_normals = [i for i in fit if cohort.normal[i]]
            soft = cohort.fit_soft_sensor(fit_normals)
            for arm in arms:
                feats = {i: cohort.features(i, arm, soft) for i in (*fit, *cal, *test)}
                if model == "logistic":
                    x = np.concatenate([feats[i] for i in fit])
                    y = np.concatenate([cohort.runs[i][2] for i in fit])
                    w = np.concatenate([np.full(len(feats[i]), 1 / len(feats[i])) for i in fit])
                    scaler = StandardScaler().fit(x)
                    clf = LogisticRegression(max_iter=500, class_weight="balanced")
                    clf.fit(scaler.transform(x), y, sample_weight=w * len(w) / len(fit))
                    score = lambda i: clf.decision_function(scaler.transform(feats[i]))
                else:
                    if model == "aligned":
                        transform = reference_scaler(cohort, feats, fit_normals)
                    else:
                        transform = StandardScaler().fit(np.concatenate([feats[i] for i in fit_normals])).transform
                    smooth = {i: ewma(transform(i) if model == "aligned" else transform(feats[i])) for i in feats}
                    cov = LedoitWolf().fit(np.concatenate([smooth[i] for i in fit_normals]))
                    precision = cov.precision_
                    score = lambda i: np.einsum("ij,jk,ik->i", smooth[i], precision, smooth[i])
                maxima = np.sort([score(i).max() for i in cal])[::-1]
                yield seed, fold, arm, maxima, {i: score(i) for i in test}


def first_alarm(t, scores, threshold):
    above = np.flatnonzero(scores > threshold)
    return int(t[above[0]]) if len(above) else None


def collect(cohort, model, repeats, **options):
    """Store per-replay outcomes on the threshold grid and at ranks 1-3."""
    records = []
    for seed, fold, arm, maxima, scores in replay(cohort, model, repeats, **options):
        spread = max(maxima[0] - maxima[-1], 1e-12)
        grid = maxima[0] + DELTAS * spread
        for i, s in scores.items():
            key, t, y, onset, start, _ = cohort.runs[i]
            firsts = [first_alarm(t, s, th) for th in grid]
            ranks = [first_alarm(t, s, th) for th in maxima[:3]]
            control = (t < onset) if onset is not None else np.ones(len(t), bool)
            above = s > maxima[0]
            episodes = int(np.sum(above[control] & ~np.r_[False, above[:-1]][control]))
            hours = control.sum() * float(np.median(np.diff(t))) / 3600 if len(t) > 1 else 0.0
            records.append(dict(repeat=seed, fold=fold, arm=arm, index=i, point=cohort.points[i],
                                normal=bool(cohort.normal[i]), eligible=bool(cohort.eligible[i]),
                                onset=onset, observable=cohort.detail[key]["observable"],
                                observable_eligible=bool(cohort.eligible[i]) and
                                cohort.detail[key]["observable"] is not None and
                                cohort.detail[key]["observable"] > start and
                                t[-1] - cohort.detail[key]["observable"] >= WINDOW,
                                group=cohort.detail[key]["group"], firsts=firsts, ranks=ranks,
                                episodes=episodes, control_hours=hours))
    return records


def timely(first, onset, window=WINDOW):
    return first is not None and onset is not None and onset <= first <= onset + window


def point_tables(records, arm):
    """Per operating point: detections and flags on the threshold grid."""
    table = defaultdict(lambda: np.zeros((4, len(DELTAS))))
    for r in records:
        if r["arm"] != arm:
            continue
        row = table[r["point"]]
        if r["eligible"]:
            row[0] += [timely(f, r["onset"]) for f in r["firsts"]]
            row[1] += 1
        elif r["normal"]:
            row[2] += [f is not None for f in r["firsts"]]
            row[3] += 1
    return table


def at_burden(counts, burden):
    det = counts[0] / max(counts[1].max(), 1)
    flag = counts[2] / max(counts[3].max(), 1)
    order = np.argsort(flag, kind="stable")
    flag, det = flag[order], det[order]
    keep = np.r_[True, np.diff(flag) > 0]          # one point per distinct burden level
    best = np.maximum.accumulate(det)              # mixture of adjacent policies
    if not flag[keep][0] <= burden <= flag[keep][-1]:
        return float("nan")                        # burden outside the swept range
    return float(np.interp(burden, flag[keep], best[keep]))


def matched_burden(records, arms, n_boot, seed=2026):
    tables = {a: point_tables(records, a) for a in arms}
    points = sorted(tables[arms[0]])
    stack = {a: np.array([tables[a][p] for p in points]) for a in arms}
    rng = np.random.default_rng(seed)
    picks = rng.integers(len(points), size=(n_boot, len(points)))
    rows = []
    for arm in arms:
        for b in BURDENS:
            est = at_burden(stack[arm].sum(axis=0), b)
            base = REFERENCE.get(arm, "timing")
            ref = at_burden(stack[base].sum(axis=0), b)
            draws = [at_burden(stack[arm][p].sum(axis=0), b) - at_burden(stack[base][p].sum(axis=0), b)
                     for p in picks]
            draws = np.asarray(draws)
            draws = draws[np.isfinite(draws)]
            lo, hi = np.percentile(draws, [2.5, 97.5]) if len(draws) else (np.nan, np.nan)
            rows.append((arm, b, 100 * est, 100 * (est - ref), 100 * lo, 100 * hi))
    return rows


def rank_summary(records, arms):
    """Rank-1 to rank-3 counts, discordance against timing, and alarm burden."""
    by = {(r["arm"], r["repeat"], r["index"]): r for r in records}
    rows = []
    for arm in arms:
        for rank in (1, 2, 3):
            c = defaultdict(int)
            for r in records:
                if r["arm"] != arm:
                    continue
                base = by[(REFERENCE.get(arm, "timing"), r["repeat"], r["index"])]
                f, g = r["ranks"][rank - 1], base["ranks"][rank - 1]
                if r["eligible"]:
                    a, b = timely(f, r["onset"]), timely(g, r["onset"])
                    c["fault"] += 1
                    c["timely"] += a
                    c["gain"] += a and not b
                    c["loss"] += b and not a
                    c["pre_onset"] += f is not None and f < r["onset"]
                    c["absent"] += f is None
                    if r["observable_eligible"]:
                        c["observable_replays"] += 1
                        c["timely_observable"] += timely(f, r["observable"])
                elif r["normal"]:
                    c["normal"] += 1
                    c["flag"] += f is not None
                    c["flag_gain"] += (f is not None) and g is None
                    c["flag_loss"] += (g is not None) and f is None
                if rank == 1:
                    c["episodes"] += r["episodes"]
                    c["control_hours"] += r["control_hours"]
            rows.append((arm, rank, c["fault"], c["timely"], c["gain"], c["loss"], c["pre_onset"],
                         c["absent"], c["observable_replays"], c["timely_observable"], c["normal"], c["flag"], c["flag_gain"],
                         c["flag_loss"], c["episodes"] / c["control_hours"] if c["control_hours"] else ""))
    return rows


def delay_curves(records, arms):
    rows = []
    for arm in arms:
        use = [r for r in records if r["arm"] == arm and r["eligible"]]
        for h in HORIZONS:
            rows.append((arm, int(h), sum(timely(r["ranks"][0], r["onset"], h) for r in use), len(use)))
    return rows


def logo(cohort, repeats, seed_stride):
    """Leave one perturbation group out of fitting; evaluate on that group's eligible faults."""
    present = sorted({cohort.detail[k]["group"] for k, e in zip(cohort.keys, cohort.eligible) if e})
    rows = []
    for group in present:
        records = collect(cohort, "logistic", repeats, exclude_group=group, seed_stride=seed_stride, arms=ARMS)
        for arm in ARMS:
            use = [r for r in records if r["arm"] == arm]
            fault = [r for r in use if r["eligible"] and r["group"] == group]
            normal = [r for r in use if r["normal"]]
            rows.append((group, arm, len({r["index"] for r in fault}), len(fault),
                         sum(timely(r["ranks"][0], r["onset"]) for r in fault),
                         len(normal), sum(r["ranks"][0] is not None for r in normal)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--delays", type=int, nargs="+", default=[60, 120])
    parser.add_argument("--models", nargs="+", default=["logistic", "mewma"], choices=("logistic", "mewma", "aligned"),
                        help="aligned = elapsed-time-referenced MEWMA")
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS + EXTRA,
                        help="input arms; the first must be timing (or timing_only for composition_only)")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--all-tabular", action="store_true")
    parser.add_argument("--skip-logo", action="store_true")
    parser.add_argument("--seed-stride", type=int, default=1000)
    args = parser.parse_args()
    if "timing" not in args.arms or ("composition_only" in args.arms and "timing_only" not in args.arms):
        parser.error("include timing, and timing_only whenever composition_only is used")
    args.arms = ["timing"] + [a for a in args.arms if a != "timing"]
    args.output.mkdir(parents=True, exist_ok=True)
    tables = defaultdict(list)
    for delay in args.delays:
        cohort = Cohort(args.data, delay, args.all_tabular)
        print(f"delay {delay}: {len(cohort.runs)} runs, {cohort.eligible.sum()} eligible faults, "
              f"{cohort.normal.sum()} normal batches, {len(set(cohort.points))} operating points", flush=True)
        for model in args.models:
            records = collect(cohort, model, args.repeats, seed_stride=args.seed_stride, arms=args.arms)
            tag = (model, delay)
            tables["ranks"] += [(*tag, *r) for r in rank_summary(records, args.arms)]
            tables["burden"] += [(*tag, *r) for r in matched_burden(records, args.arms, args.bootstrap)]
            tables["delay"] += [(*tag, *r) for r in delay_curves(records, args.arms)]
            for arm in args.arms:
                t = point_tables(records, arm)
                total = np.sum(list(t.values()), axis=0)
                tables["curve"] += [(*tag, arm, float(d), *map(int, total[:, k]))
                                    for k, d in enumerate(DELTAS)]
            print(f"  {model}: done", flush=True)
        if not args.skip_logo and 60 in args.delays and delay == 60:
            tables["logo"] += [(60, *r) for r in logo(cohort, args.repeats, args.seed_stride)]
    headers = {
        "ranks": "model,delay,arm,rank,fault_replays,timely,gain_vs_timing,loss_vs_timing,pre_onset,absent,"
                 "observable_replays,timely_observable_onset,normal_replays,normal_flags,flag_gain_vs_timing,flag_loss_vs_timing,"
                 "rank1_episodes_per_in_control_hour",
        "burden": "model,delay,arm,burden,detection_pct,difference_vs_timing_pp,lower_pp,upper_pp",
        "delay": "model,delay,arm,horizon_seconds,timely_within_horizon,fault_replays",
        "curve": "model,delay,arm,delta,timely,fault_replays,normal_flags,normal_replays",
        "logo": "delay,held_out_group,arm,fault_batches,fault_replays,timely,normal_replays,normal_flags",
    }
    for name, rows in tables.items():
        write_csv(args.output / f"{name}.csv", headers[name], rows)
    print("\nRank 1: timely detections, gains/losses vs timing, normal flags, in-control alarm episodes per hour")
    for r in tables["ranks"]:
        if r[3] == 1:
            print(f"  {r[0]:8s} {r[1]:>3} {r[2]:14s} timely {r[5]:>4}/{r[4]} (+{r[6]}/-{r[7]})  "
                  f"flags {r[13]:>3}/{r[12]} (+{r[14]}/-{r[15]})  episodes/h {float(r[16] or 0):.2f}")
    print("\nDetection at matched held-out normal-batch burden (percentage points vs timing, 95% interval)")
    for r in tables["burden"]:
        print(f"  {r[0]:8s} {r[1]:>3} {r[2]:14s} burden {r[3]:.2f}: {r[4]:6.2f}%  {r[5]:+6.2f} ({r[6]:+.2f} to {r[7]:+.2f})")
    if tables["logo"]:
        print("\nLeave one perturbation group out (logistic, 60 s, rank 1)")
        for r in tables["logo"]:
            print("  ", *r)


if __name__ == "__main__":
    main()
