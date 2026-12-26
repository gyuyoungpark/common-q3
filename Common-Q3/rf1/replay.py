"""Portable version of the original queue, using only the included pinned files."""
from pathlib import Path
import sys,subprocess,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from guard import *
if (root/'runs').exists():raise SystemExit('Existing results. Use only an empty output location as described in README.')
limits=guard()
for f,h in read(root/'inputs.json')['local'].items():assert sha(root/f)==h
out=root/'runs'
out.mkdir()
pins={f:sha(root/f) for f in ('guard.py','solve.py','queue.py','prepare.py','inputs.json','plan.json','seal.json','replay.py')}
save(out/'start.json',dict(utc=utc(),pins=pins,limits=limits,order=cfg['order'],portable=True))
for i,key in enumerate(cfg['order']):
    d=out/('%02d-%s'%(i+1,key))
    d.mkdir()
    t=time.perf_counter()
    with (d/'log.txt').open('xb') as f:
        s=subprocess.run([sys.executable,'-I','-B','-X','utf8',str(root/'solve.py'),str(i)],stdout=f,stderr=subprocess.STDOUT,timeout=10800)
    save(d/'exit.json',dict(wall_s=time.perf_counter()-t,exit=s.returncode,utc=utc()))
    if s.returncode:raise SystemExit(s.returncode)
    print(d.name,read(d/'record.json')['chi_invT'],flush=True)
for f,h in {**pins,**read(root/'inputs.json')['local']}.items():assert sha(root/f)==h
save(out/'done.json',dict(utc=utc(),unchanged_sources=True,portable=True,records={d.name:sha(d/'record.json') for d in out.iterdir() if d.is_dir()}))
