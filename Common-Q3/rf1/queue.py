import sys,subprocess,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from guard import *
lim=guard()
out=root/'runs'
out.mkdir()
modules=['guard.py','solve.py','queue.py','prepare.py','inputs.json','plan.json','seal.json']
pins={f:sha(root/f) for f in modules}
save(out/'start.json',dict(utc=utc(),pins=pins,limits=lim,order=cfg['order']))
for i,name in enumerate(cfg['order']):
    assert all(sha(root/k)==v for k,v in pins.items())
    d=out/('%02d-%s'%(i+1,name))
    d.mkdir()
    print('starting',i+1,name,utc(),flush=True)
    t=time.perf_counter()
    with (d/'log.txt').open('xb') as f:
        result=subprocess.run([sys.executable,'-I','-B','-X','utf8',str(root/'solve.py'),str(i)],stdout=f,stderr=subprocess.STDOUT,timeout=10800)
    save(d/'exit.json',dict(wall_s=time.perf_counter()-t,exit=result.returncode,utc=utc()))
    print((d/'log.txt').read_text(encoding='utf8')[-1100:],flush=True)
    if result.returncode:raise SystemExit(result.returncode)
    assert not read(d/'record.json')['failed']
assert all(sha(root/k)==v for k,v in pins.items())
for f,h in read(root/'inputs.json')['external'].items():assert sha(root.parent.parent/f)==h
save(out/'done.json',dict(utc=utc(),unchanged_sources=True,records={d.name:sha(d/'record.json') for d in out.iterdir() if d.is_dir()}))
