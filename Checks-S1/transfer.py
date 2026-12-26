"""Static test of the scalar Q3 transfer in the pinned v6 source archive.
No trajectory, initial-value solver, dipole field evaluation or native MuMax+.
"""
import sys, os, hashlib, zipfile, argparse, json, tempfile
from pathlib import Path
from fractions import Fraction as F
for var in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
def primitive(x):
    return 2*x**3-3*x**2+x
def exact(n):
    return [n*(primitive(F(i+1,n))-primitive(F(i,n))) for i in range(n)]
def main():
    if not __debug__: raise RuntimeError('Assertions required')
    ap=argparse.ArgumentParser()
    ap.add_argument('program',type=Path)
    ap.add_argument('out',type=Path)
    args=ap.parse_args()
    sha=hashlib.sha256(args.program.read_bytes()).hexdigest()
    assert sha in ('c440e48eab770db1474ac6f129877bf5891910130263f1bc47b575a8001f852d', '6ae3e4309a1a22a1a8eb4052aec3b8fd697e98015b01479153aefe7cd67df762')
    import numpy as np
    import scipy
    assert exact(2)==[0,0] and exact(4)==[F(3,8),-F(3,8),-F(3,8),F(3,8)]
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        fe=Path(temp)/'independent_fe'
        fe.mkdir()
        with zipfile.ZipFile(args.program) as z:
            for module in ('__init__','assembly','basis','space','mesh','exchange_material_v1'):
                f=module+'.py'
                (fe/f).write_bytes(z.read('Common-Q3/plus/mumaxplus/experimental/common_q3/_reference/independent_fe/'+f))
        sys.path.insert(0,temp)
        from independent_fe.mesh import uniform_mesh
        from independent_fe.assembly import Q3Model
        assert Path(sys.modules['independent_fe.assembly'].__file__).parent==fe.resolve()
        # Coordinates in nm. Uniform in y and through the thickness.
        m=Q3Model(uniform_mesh((-160.,160.,-4.,4.),1.0),
            {'thickness_m':2.e-9,'A_J_per_m':13.e-12,'Ms_A_per_m':860.e3})
        assert len(m.nodes_m)==961*25 and not len(m.dependent_node_indices)
        r=(m.nodes_m[:,0]*1.e9+160.)%1.
        f=6*r*r-6*r+1
        assert abs(np.max(np.abs(f))-1)<1.e-12
        stats=[]
        for n in (2,4):
            P,g=m.cell_average_matrix(1/n,return_metadata=True)
            assert P.shape==(320*8*n*n,24025)
            y=P@f
            target=np.tile([float(x) for x in exact(n)],len(y)//n)
            defect=float(np.max(np.abs(y-target)))
            const=float(np.max(np.abs(P@np.ones(P.shape[1])-1.)))
            J=m.J_Am2
            moment=float(np.max(np.abs((m.Ms_A_per_m*g['cuboid_volume_m3']*(P.T@np.ones(P.shape[0]))-J)/J)))
            assert np.min(J)>0 and max(defect,const,moment)<1.e-12
            stats.append(dict(a_nm=1/n,shape=list(P.shape),nullity_lower_bound=max(0,P.shape[1]-P.shape[0]),
                exact_pattern=[str(x) for x in exact(n)],max_abs_Pf=float(np.max(np.abs(y))),
                max_abs_error=defect,max_constant_error=const,max_relative_moment_error=moment))
        assert not any(k in sys.modules for k in ('mumaxplus','torch','cupy'))
    result=dict(archive_sha256=sha,python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__,tests=stats)
    with args.out.open('x',encoding='utf8') as fp:json.dump(result,fp,indent=2)
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
