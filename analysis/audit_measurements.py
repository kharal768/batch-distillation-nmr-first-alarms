"""Measurement availability, result age and spectrum-row audit.

Reports which eligible fault batches had a usable result by onset and within the response
window, the age of the latest result at first alarms, the observable-onset counts and the
sequential audit of tabular spectrum rows.

Inputs:  the four archives; outputs/thresholds/*_batch_outcomes.csv.
Outputs: printed summaries.
Paper:   Section 4.2 (availability and result age); Supplementary Sections S3 and S4.

Usage:   python analysis/audit_measurements.py
"""
import os

import csv
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from sensitivity_replay import index, read, seconds

d=Path(os.environ.get("BATCH_DISTILLATION_DATA", "Batch_Distillation_v1.1.3"))
with ZipFile(next(d.glob('08_*.zip'))) as n, ZipFile(next(d.glob('03_*.zip'))) as f, ZipFile(next(d.glob('00_*.zip'))) as l:
    tab, ali, flags, lab = index(n,'tabular'),index(n,'timeseries'),index(f,'Operation'),index(l,'Operation')
    keys=sorted(tab.keys() & ali.keys() & flags.keys() & lab.keys())
    assert len(keys)==73
    qc=Counter()
    failed=Counter()
    age={}
    release={}
    duration={}
    observable={}
    label_counts=Counter()
    for k in keys:
        fr=read(f,flags[k])
        ts=np.array([seconds(r[0]) for r in fr[1:]])
        col=fr[0].index('Data_interpolated')
        last=np.maximum.accumulate(np.where([int(r[col])==0 for r in fr[1:]],np.arange(len(ts)),-1))
        take=np.arange(0,len(ts),10)
        take=take[last[take]>=0]
        age[k]=dict(zip(ts[take],ts[take]-ts[last[take]]))
        duration[k]=(ts[take][-1]-ts[take][0])/3600
        labels=read(l,lab[k])
        counts=Counter(int(r[1]) for r in labels[1:])
        label_counts.update(counts)
        detected=next((seconds(r[0]) for r in labels[1:] if int(r[1])==2),None)
        if detected is not None and detected>ts[0] and ts[take][-1]-detected>=300:
            observable[k]=detected
        sr=read(n,tab[k])
        cols=[sr[0].index(x) for x in ('x_butan-1-ol','x_propan-2-ol','x_water')]
        stamps=set()
        for r in sr[1:]:
            stamp=re.search(r'\d{8}-(\d\d)(\d\d)(\d\d)', r[0])
            values=np.array([float(r[j] or 'nan') for j in cols])
            if stamp is None:
                why='no filename time'
            elif not ts[0]<=seconds(':'.join(stamp.groups()))<=ts[-1]:
                why='outside operation'
            elif not np.isfinite(values).all():
                why='nonfinite'
            elif not (values>0).all():
                why='nonpositive'
            elif abs(values.sum()-1)>=1e-6:
                why='closure'
            else:
                why='accepted'
                stamps.add(seconds(':'.join(stamp.groups())))
            qc[why]+=1
            if why in ('nonfinite','nonpositive','closure'):
                failed[k]+=1
        release[k]=sorted(stamps)
    a=np.array([v for batch in age.values() for v in batch.values()])
    print('labels',label_counts, 'observable eligible',len(observable))
    print('qc',qc,'fraction QC batches',len(failed),'largest per batch',max(failed.values(),default=0))
    print('all',len(a),np.percentile(a,[50,95,99,100]),'stale',np.percentile(a[a>0],[50,95,99,100]))
    for p in sorted(Path('outputs/thresholds').glob('*_batch_outcomes.csv')):
        rows=list(csv.DictReader(p.open()))
        delay=int(p.stem.split('_')[1])
        onset={r['batch']:int(r['onset_second']) for r in rows if r['eligible']=='1'}
        refresh=sum(any(z+delay<=t for z in release[k]) and any(t<z+delay<=t+300 for z in release[k]) for k,t in onset.items())
        print(p.stem,'refreshed',refresh)
        strata={}
        for k,t in onset.items():
            past=any(z+delay<=t for z in release[k])
            window=any(t<z+delay<=t+300 for z in release[k])
            strata[k]=('refresh' if window else 'preonly') if past else ('new' if window else 'none')
        print('stratum batches',Counter(strata.values()))
        for m in ('timing','composition'):
            this=[r for r in rows if r['rank']=='1' and r['monitor']==m]
            print(m,'stratum timely',Counter(strata[r['batch']] for r in this if r['clean']=='1'))
            alarm=[r for r in this if r['first_alarm_second']]
            normal=[r for r in this if not r['onset_second']]
            obs=sum(r['batch'] in observable and 0<=int(r['first_alarm_second'])-observable[r['batch']]<=300
                    for r in alarm)
            print(m,'observable timely',obs,'denominator',10*len(observable))
            on_normal=sum(bool(r['first_alarm_second']) for r in normal)
            hours=sum(duration[r['batch']] for r in normal)
            comp_age=[int(r['first_alarm_second'])-max(z+delay for z in release[r['batch']] if z+delay<=int(r['first_alarm_second']))
                      for r in alarm if r['eligible']=='1' and any(z+delay<=int(r['first_alarm_second']) for z in release[r['batch']])]
            print(m,'alarm sensor pct',np.percentile([age[r['batch']][int(r['first_alarm_second'])] for r in alarm],[50,95,99,100]),'first normal per hour',on_normal/hours,'hours',hours,'NMR age', len(comp_age),np.percentile(comp_age,[50,95,100]))
