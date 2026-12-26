"""Pinned read-only inputs to standalone cropped convolution tables and unmodified v6 modules."""
import sys, zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from guard import *
limits=guard()
import numpy as np
base=root.parent.parent
archive=root.parent/'s1-crosscheck-v1/release/Common-Q3-CPiP-Program.zip'
prefix='Common-Q3/plus/mumaxplus/experimental/common_q3/_reference/'
out=root/'inputs'
out.mkdir()
pins={archive:cfg['source_sha256']}
assert sha(archive)==pins[archive]
with zipfile.ZipFile(archive) as z:
    for n in z.namelist():
        if not (n.startswith(prefix) and n.endswith('.py')):continue
        rel=n[len(prefix):]
        if rel not in ('__init__.py','backend_demag_v1.py') and not rel.startswith('independent_fe/'):continue
        dest=out/'_reference'/rel
        assert dest.resolve().is_relative_to(out)
        dest.parent.mkdir(exist_ok=True,parents=True)
        with dest.open('xb') as f:f.write(z.read(n))
lo,hi,bot,top=cfg['bounds_nm']
for av,(folder,qhash,rawhash) in cfg['kernels'].items():
    a=float(av)
    record=base/folder/'completed.json'
    raw=base/folder/'raw-kernel.npz'
    assert sha(record)==qhash and sha(raw)==rawhash
    pins.update({record:qhash,raw:rawhash})
    q=read(record)
    assert q['status']=='COMPLETED_KERNEL_QA' and q['PASS'] and q['raw_sha256']==rawhash
    assert q['contract']['dimensions_nm']==[a,a,cfg['thickness_nm']]
    ny,nx=int((top-bot)/a),int((hi-lo)/a)
    with np.load(raw,allow_pickle=False) as f:
        k=f[q['kernel_main_key']][:,:ny,:nx].copy()
    assert k.shape==(4,ny,nx) and np.isfinite(k).all()
    with (out/('N'+av+'.npy')).open('xb') as f:np.save(f,k,allow_pickle=False)
    print(av,k.shape,k[:,0,0])
files={p.relative_to(root).as_posix():sha(p) for p in out.rglob('*') if p.is_file()}
save(root/'inputs.json',dict(before=utc(),guard=limits,external={p.relative_to(base).as_posix():v for p,v in pins.items()},local=files,plan=plan_sha))
