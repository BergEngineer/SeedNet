#!/usr/bin/env python3
"""Integrate measured power inside digital-trigger windows; never estimate energy from timing."""
import argparse,csv,json,math,statistics
from pathlib import Path

def read_labels(path):
    windows=[];pending=None
    for line in Path(path).read_text().splitlines():
        p=line.strip().split(',')
        if p[0]=='WINDOW':
            if pending is not None or len(p)!=5 or p[2] not in ('inference','active_loop_reference'):raise ValueError('invalid WINDOW sequence')
            pending=dict(model=p[1],kind=p[2],round=int(p[3]),calls=int(p[4]))
            if pending['calls']<=0:raise ValueError('nonpositive call count')
        elif p[0]=='END':
            if pending is None or len(p)!=5 or p[1]!=pending['kind'] or int(p[2])!=pending['round']:raise ValueError('invalid END sequence')
            elapsed=int(p[3])
            if elapsed<=0:raise ValueError('invalid firmware elapsed time')
            windows.append(dict(pending,firmware_us=elapsed));pending=None
    if pending is not None or not windows:raise ValueError('no complete serial windows')
    return windows

def integrate(path,labels):
    source=Path(path)
    with source.open(newline='') as f:
        reader=csv.DictReader(f)
        if tuple(reader.fieldnames or ())!=('t_s','v_v','i_a','trigger'):raise ValueError('expected t_s,v_v,i_a,trigger columns')
        previous=None;high=False;segments=[];start=None;energy=0.;max_dt=0.;count=0
        for line,row in enumerate(reader,2):
            t,v,i=(float(row[k]) for k in ('t_s','v_v','i_a'));trigger=int(row['trigger'])
            if not all(map(math.isfinite,(t,v,i))) or v<0 or trigger not in (0,1):raise ValueError(f'line {line}: invalid signal')
            power=v*i
            if previous is None:
                if trigger:raise ValueError('capture must begin with trigger low')
            else:
                dt=t-previous[0]
                if not dt>0:raise ValueError('timestamps must increase strictly')
                if high:
                    energy+=dt*(previous[1]+power)/2;max_dt=max(max_dt,dt);count+=1
                    if not trigger:
                        duration=t-start
                        if energy<0:raise ValueError('negative measured window energy; check current polarity')
                        if count<10:raise ValueError('fewer than 10 sample intervals in trigger window')
                        segments.append(dict(duration_s=duration,energy_j=energy,max_interval_s=max_dt,sample_intervals=count));high=False
                elif trigger:
                    # Quantization of edges is bounded by the adjacent sample intervals.
                    start=t;energy=0.;max_dt=dt;count=0;high=True
            previous=(t,power)
        if high:raise ValueError('capture ends before falling edge')
    if len(segments)!=len(labels):raise ValueError('trace pulse count differs from serial labels')
    rows=[]
    for s,l in zip(segments,labels):
        # A trace/label mismatch bigger than trigger edge quantization + 2 ms is suspicious.
        if abs(s['duration_s']-l['firmware_us']/1e6)>2*s['max_interval_s']+0.002:raise ValueError('trigger duration differs from firmware log')
        rows.append(dict(l,**s,energy_uj_per_call=s['energy_j']*1e6/l['calls'],mean_power_mw=s['energy_j']/s['duration_s']*1000))
    groups={}
    for r in rows:groups.setdefault((r['model'],r['kind']),[]).append(r)
    summaries=[]
    for (model,kind),rs in groups.items():
        vs=[r['energy_uj_per_call'] for r in rs]
        summaries.append(dict(model=model,kind=kind,windows=len(rs),mean_uj_per_call=statistics.mean(vs),
          sample_sd_uj_per_call=statistics.stdev(vs) if len(vs)>1 else None))
    return dict(windows=rows,summary=summaries,note='Gross measured supplied energy per call. Active-loop reference is reported separately, not automatically subtracted. Measurement accuracy depends on instrument and sample rate; GPIO edge quantization is bounded by adjacent samples.')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('trace',type=Path);p.add_argument('serial_log',type=Path);p.add_argument('--out',type=Path,default=Path('energy_results.json'));a=p.parse_args()
    report=integrate(a.trace,read_labels(a.serial_log));a.out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report['summary'],indent=2))
if __name__=='__main__':main()
