"""Paired replay at calibration ranks 1, 2 and 3.

Same fitting and calibration as primary_replay.py, with alarms recorded at the largest,
second-largest and third-largest calibration-batch maxima.

Inputs:  the four archives; --model {logistic,boosting}; --delay seconds.
Outputs: <output>/<model>_<delay>_batch_outcomes.csv, _counts.csv, _splits.csv.
Paper:   Figure 1; Supplementary Tables S2, S5 and S6; input to the audit scripts and
         locked_cohort_replay.py.

Usage:   python analysis/threshold_sweep.py DATA_DIR outputs/thresholds --model logistic --delay 60
"""

import argparse
import csv
import io
import re
import sys
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

def seconds(clock):
    h, m, s = map(int, clock.split(':'))
    return 3600*h + 60*m + s

def index(archive, phase):
    return {s.split('/', 2)[2]: s for s in archive.namelist()
            if s.endswith('.csv') and s.split('/')[1:2] == [phase] and 'water/' in s}

def read(archive, path):
    return list(csv.reader(io.StringIO(archive.read(path).decode('utf-8-sig', errors='replace'))))

def write_csv(path, header, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(header.split(','))
        writer.writerows(rows)

def load(directory, delay):
    paths = [next(directory.glob(f'{prefix}_*.zip')) for prefix in ('00','01','03','08')]
    runs = []
    with ZipFile(paths[0]) as a, ZipFile(paths[1]) as b, ZipFile(paths[2]) as u, ZipFile(paths[3]) as c:
        labels, sensors, flags, nmr, aligned = [index(z, phase) for z, phase in
            ((a,'Operation'),(b,'Operation'),(u,'Operation'),(c,'tabular'),(c,'timeseries'))]
        for k in sorted(labels.keys() & sensors.keys() & flags.keys() & nmr.keys() & aligned.keys()):
            lab, sensor, flag, spectra = [read(z, d[k]) for z,d in
                                         ((a,labels),(b,sensors),(u,flags),(c,nmr))]
            clocks = [r[0] for r in lab[1:]]
            assert clocks == [r[0] for r in sensor[1:]] == [r[0] for r in flag[1:]]
            ts = np.array(list(map(seconds, clocks)))
            assert np.all(np.diff(ts)>0)
            y = np.array([int(r[1]) > 0 for r in lab[1:]])
            onset = int(ts[np.argmax(y)]) if y.any() else None
            x = np.array([r[1:] for r in sensor[1:]], float)
            col = flag[0].index('Data_interpolated')
            observed = np.array([int(r[col]) == 0 for r in flag[1:]])
            previous = np.maximum.accumulate(np.where(observed, np.arange(len(ts)), -1))
            take = np.arange(0, len(ts), 10)
            take = take[previous[take] >= 0]
            comp = {}
            cols = [spectra[0].index(f'x_{name}') for name in ('butan-1-ol','propan-2-ol','water')]
            for row in spectra[1:]:
                stamp = re.search(r'\d{8}-(\d\d)(\d\d)(\d\d)', row[0])
                values = np.array([float(row[j] or 'nan') for j in cols])
                if stamp and np.all(values > 0) and abs(values.sum()-1) < 1e-6:
                    t = seconds(':'.join(stamp.groups()))
                    if ts[0] <= t <= ts[-1]:
                        comp[t] = np.log(values[:2]/values[2])
            stamped = np.array(sorted(comp), dtype=int)
            available = np.searchsorted(stamped+delay, ts[take], side='right')-1
            has_value = available >= 0
            nmr_x = np.zeros((len(take), 4))
            nmr_x[:,0] = has_value
            if has_value.any():
                selected = stamped[available[has_value]]
                nmr_x[has_value,1] = np.log1p(ts[take][has_value]-selected-delay)
                nmr_x[has_value,2:] = [comp[t] for t in selected]
            runs.append((k, ts[take], y[take], onset, ts[0],
                         np.column_stack((x[previous[take]], nmr_x))))
    assert len(runs) == 73
    return runs

def replay(runs, algorithm, repeats):
    groups = np.array([r[0].split('/')[-2] for r in runs])
    folds = list(GroupKFold(5).split(groups, groups=groups))
    assignments, predictions, counts = [], [], []
    for seed in range(repeats):
        totals = np.zeros((3,2,4), dtype=int)
        for fold, (train,test) in enumerate(folds):
            normals = sorted({groups[i] for i in train if runs[i][3] is None})
            stride = 1000  # same calibration draws for every classifier family
            selected = set(np.random.default_rng(seed*stride+fold).choice(normals,5,replace=False))
            fit = [i for i in train if groups[i] not in selected]
            cal = [i for i in train if groups[i] in selected and runs[i][3] is None]
            assert len(cal)==5 and not set(groups[test]) & (set(groups[fit]) | set(groups[cal]))
            excluded = sorted(set(train)-set(fit)-set(cal))
            for role, indices in (('fit',fit),('calibration',cal),('test',test),('excluded',excluded)):
                assignments.extend((seed,fold,role,runs[i][0],groups[i]) for i in indices)
            for variant,width in enumerate((20,22)):
                x = np.concatenate([runs[i][5][:,:width] for i in fit])
                y = np.concatenate([runs[i][2] for i in fit])
                weights = np.concatenate([np.full(len(runs[i][1]),1/len(runs[i][1])) for i in fit])
                scale = StandardScaler().fit(x)
                if algorithm == 'logistic':
                    model = LogisticRegression(max_iter=500,class_weight='balanced')
                else:
                    model = HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=7,
                        l2_regularization=1,class_weight='balanced',early_stopping=False)
                model.fit(scale.transform(x),y,sample_weight=weights*len(weights)/len(fit))
                def score(i):
                    z = scale.transform(runs[i][5][:,:width])
                    return model.decision_function(z) if algorithm=='logistic' else model.predict_proba(z)[:,1]
                thresholds = sorted((max(score(i)) for i in cal), reverse=True)[:3]
                for i in test:
                    key, t, _, onset, start, _ = runs[i]
                    scores = score(i)
                    normal = onset is None
                    eligible = not normal and onset>start and t[-1]-onset>=300
                    for rank, threshold in enumerate(thresholds, 1):
                        alarms = t[scores>threshold]
                        first = int(alarms[0]) if len(alarms) else None
                        clean = eligible and first is not None and onset<=first<=onset+300
                        totals[rank-1,variant] += (normal,normal and first is not None,eligible,clean)
                        predictions.append((seed,fold,rank,('timing','composition')[variant],
                                            key,onset,first,threshold,int(eligible),int(clean)))
        for rank, values in enumerate(totals, 1):
            assert np.all(values[:,0]==20) and np.all(values[:,2]==47)
            a,b = values[:,[1,3]]
            counts.append((seed,rank,*a,*b,int(b[1]>a[1] and b[0]<=a[0])))
        print(algorithm, seed+1, repeats, flush=True)
    return assignments,predictions,counts

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--model',choices=('logistic','boosting'),required=True)
    parser.add_argument('--delay',type=int,choices=(60,120),required=True)
    parser.add_argument('--repeats',type=int,choices=range(1,11),default=10)
    args=parser.parse_args()
    results=replay(load(args.data,args.delay),args.model,args.repeats)
    args.output.mkdir(parents=True,exist_ok=True)
    stem=f'{args.model}_{args.delay}'
    for (suffix,header),rows in zip((
        ('splits','repeat,fold,role,batch,operating_point'),
        ('batch_outcomes','repeat,fold,rank,monitor,batch,onset_second,first_alarm_second,threshold,eligible,clean'),
        ('counts','repeat,rank,timing_normal,timing_clean,composition_normal,composition_clean,gain_without_more_flags')),results):
        write_csv(args.output/f'{stem}_{suffix}.csv',header,rows)
    (args.output/f'{stem}_versions.txt').write_text(
        f'Python {sys.version}\nNumPy {np.__version__}\nscikit-learn {sklearn.__version__}\n',encoding='utf-8')
    counts=np.array(results[2])
    for rank in (1,2,3):
        q=counts[counts[:,1]==rank]
        print(stem,rank,'totals',q[:,2:6].sum(axis=0),'paired gains',q[:,-1].sum())

if __name__=='__main__':
    main()
