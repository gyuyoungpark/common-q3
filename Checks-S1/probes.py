"""Post-process archived probes only. Python >= 3.10. No field solver."""
import csv, sys, io, json, hashlib, math, cmath, zipfile, argparse
from pathlib import Path
from collections import defaultdict

HERE=Path(__file__).resolve().parent
def readcsv(raw):
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
def writecsv(path,rows):
    with path.open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
def measure(u,v,ref=None):
    # ref defaults to the baseline trace. In the fixed-weight sensitivity
    # check, ref is common to both increments and affects only scaling/mask.
    if ref is None: ref=v
    w=[0.5]+[1.0]*(len(v)-2)+[0.5]
    power=[a*abs(b)**2 for a,b in zip(w,ref)]
    floor=0.1*max(map(abs,ref))
    I=[k for k,x in enumerate(ref) if abs(x)>=floor]
    assert len(I)>=2 and all(abs(u[k])*abs(v[k])>0 for k in I)
    wave=math.sqrt(math.fsum(a*abs(x-y)**2 for a,x,y in zip(w,u,v))/math.fsum(power))
    phase=math.sqrt(math.fsum(power[k]*math.degrees(cmath.phase(u[k]*v[k].conjugate()))**2 for k in I)/math.fsum(power[k] for k in I))
    return wave,phase,len(I)
def order(name,x,metric,d1,d2):
    return dict(series=name,position_nm=x,metric=metric,larger_increment=d1,smaller_increment=d2,ratio=d1/d2,p=math.log2(d1/d2))
def main():
    if not __debug__: raise RuntimeError('Assertions required')
    ap=argparse.ArgumentParser()
    ap.add_argument('dataset',type=Path)
    ap.add_argument('out',type=Path)
    args=ap.parse_args()
    sha=hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    assert sha in ('933702d485c71f952662397c0390184c7b374e7017f60af9bfbdb1c73c6b067a', 'ecb047d94334b7c7a5bafbfda3ea7793fff10dec3ff61c195f541145bf21364d')
    with zipfile.ZipFile(args.dataset) as z:
        assert z.testzip() is None
        runs,pairs,arch,raw=[readcsv(z.read(n+'.csv')) for n in ('runs','comparisons','probe-scores','traces')]
    info={r['id']:r for r in runs}
    assert (len(info),len(pairs),len(arch),len(raw))==(8,6,24,5792)
    samples=defaultdict(dict)
    for line in raw:
        key=line['id']
        assert key in info
        x,k=int(line['x_nm']),int(line['sample'])
        assert 0<=k<=180 and abs(float(line['time_ps'])-0.4*k)<1e-10
        val=complex(float(line['u_x']),float(line['u_z']))
        assert cmath.isfinite(val) and k not in samples[key,x]
        samples[key,x][k]=val
    traces={}
    for key,r in info.items():
        reverse=key.startswith('R')
        lo,hi=(80,168) if reverse else (64,144)
        assert float(r['step_ps'])==(.05 if reverse else .1)
        for d in (12,24,48,56):
            x=-d if reverse else d
            line=samples[key,x]
            assert set(line)==set(range(181))
            traces[key,x]=[line[i] for i in range(lo,hi+1)]
    assert len(samples)==32
    ref={(int(r['row']),int(r['x_nm'])):r for r in arch}
    assert len(ref)==24
    rows=[];scores=[];checks=[]
    def check(a,b):
        diff=abs(a-float(b))
        checks.append(diff)
        assert diff<=2e-13*max(1.,abs(a)),(a,b)
    def evaluate(n,trial,base,meta=None):
        assert trial[0]==base[0]
        t,r=info[trial],info[base]
        assert sum(t[col]!=r[col] for col in ('h_nm','a_nm'))==1
        vals=[]
        for x in sorted(x for k,x in traces if k==base):
            u,v=traces[trial,x],traces[base,x]
            wave,phase,count=measure(u,v)
            ok=wave<=.002 and phase<=.1
            if meta:
                m=ref[n,x]
                assert (m['trial'],m['reference'])==(trial,base)
                assert int(m['samples'])==len(u) and int(m['phase_samples'])==count and m['pass']==str(ok)
                check(wave,m['wave_fraction']);check(phase,m['phase_rms_deg'])
            vals.append(dict(row=n,trial=trial,reference=base,x_nm=x,samples=len(u),phase_samples=count,wave_fraction=wave,phase_deg=phase,passed=ok))
        assert len(vals)==4
        a=max(vals,key=lambda q:q['wave_fraction'])
        b=max(vals,key=lambda q:q['phase_deg'])
        ok=all(q['passed'] for q in vals)
        if meta:
            check(a['wave_fraction'],meta['max_wave_fraction']);check(b['phase_deg'],meta['max_phase_deg'])
            assert meta['spatial_pass']==str(ok)
        rows.append(dict(row=n,trial=trial,reference=base,h0_nm=r['h_nm'],a0_nm=r['a_nm'],h_nm=t['h_nm'],a_nm=t['a_nm'],wave_pct=100*a['wave_fraction'],wave_x_nm=a['x_nm'],phase_deg=b['phase_deg'],phase_x_nm=b['x_nm'],passed=ok))
        scores.extend(vals)
    for i,r in enumerate(pairs,1):
        assert int(r['row'])==i
        evaluate(i,r['trial'],r['reference'],r)
    # Last edge of the four-grid cycle. Compare against the coarser dipole grid.
    evaluate(7,'R-H1a025','R-H1a05')
    assert len(checks)==60
    orders=[]
    a,b,c='R-H2a05','R-H2a025','R-H2a0125'
    for fixed in (False,True):
        name='H2_fixed_finest' if fixed else 'H2_pairwise'
        series={}
        for x in (-56,-48,-24,-12):
            u,v,w=[traces[k,x] for k in (a,b,c)]
            series[x]=(measure(v,u,w if fixed else None),measure(w,v,w if fixed else None))
        for j,key in enumerate(('wave_fraction','phase_deg')):
            for x,(d,e) in series.items():
                orders.append(order(name,x,key,d[j],e[j]))
            orders.append(order(name,'max',key,max(q[0][j] for q in series.values()),max(q[1][j] for q in series.values())))
    # Three-component temporal comparison is separate from Dataset S1.
    time=(HERE/'time-pairs.csv').read_bytes()
    assert hashlib.sha256(time).hexdigest()=='82701bdae970d22baacf5a4351479d4b1b00554cdd3bd0ea0805d788611964a6'
    times=[r for r in readcsv(time) if r['direction']=='reverse' and r['mesh']=='mixed']
    assert len(times)==2 and times[0]['finer']==times[1]['coarser']=='mixed-reverse-2p5'
    assert times[0]['coarser']=='mixed-reverse-5' and times[1]['finer']=='mixed-reverse-1p25'
    orders.append(order('mixed_midpoint_time','whole','H_rms',*[float(r['H_rms']) for r in times]))
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    writecsv(out/'pairs.csv',rows);writecsv(out/'probes.csv',scores);writecsv(out/'orders.csv',orders)
    report=dict(dataset_sha256=sha,trace_rows=len(raw),original_probe_records=24,original_comparisons=6,scalar_values_checked=len(checks),max_abs_diff_fraction_or_degree=max(checks),step_ps_reverse=0.05,post_hoc_row=rows[-1])
    (out/'audit.json').write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps(report,indent=2))
if __name__=='__main__': main()
