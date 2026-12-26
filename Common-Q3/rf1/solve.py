"""One frozen harmonic linear response, no time stepping and no GPU imports."""
import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from guard import *
limits=guard()
sys.path.insert(0,str(root/'inputs'))
import numpy as np, scipy
from scipy import sparse as sp
from scipy.sparse.linalg import LinearOperator,splu,gmres
from numpy.linalg import norm
from _reference.independent_fe.mesh import uniform_mesh,refine_marked
from _reference.independent_fe.assembly import Q3Model
from _reference.backend_demag_v1 import AdjointDemag2D,OPERATOR_ID

def make_mesh(h,patch):
    m=uniform_mesh(cfg['bounds_nm'],h)
    if patch:
        tags=[c.key for c in m.cells if patch[0]<=m.cell_bounds_nm(c)[0]<patch[1]]
        rr=refine_marked(m,tags)
        assert not rr.balance_added_keys
        m=rr.mesh
    return m
d=cfg['drive']
def g(x_nm):
    u=x_nm-d['x0_nm']
    return np.exp(-.5*(u/d['sigma_nm'])**2)*np.cos(2*np.pi*u/d['lambda_nm'])
def rf(points):
    out=np.zeros((*points.shape[:-1],3))
    out[...,0]=d['B1_T']*g(points[...,0]*1e9)
    return out
def rot(v):return np.column_stack((-v[:,1],v[:,0]))
def clock():return np.array([time.perf_counter(),time.process_time()])
def main():
    idx=int(sys.argv[1])
    key=cfg['order'][idx]
    h,patch,a=cfg['cases_base_nm_and_patch_and_aux_nm'][key]
    here=root/'runs'/('%02d-%s'%(idx+1,key))
    assert here.is_dir() and not (here/'record.json').exists()
    for n,s in read(root/'inputs.json')['local'].items():assert sha(root/n)==s
    kernel=np.load(root/'inputs'/('N'+str(a)+'.npy'),allow_pickle=False)
    Ms=cfg['Ms_A_m']
    t=cfg['thickness_nm']*1e-9
    x0,x1,y0,y1=cfg['bounds_nm']
    vol=(x1-x0)*(y1-y0)*1e-18*t
    alpha=cfg['alpha']
    w=2*np.pi*cfg['GHz']*1e9
    om=w/cfg['gamma_rad_s_T']
    begin=clock()
    m=make_mesh(h,patch)
    model=Q3Model(m,dict(thickness_m=t,A_J_per_m=cfg['A_J_m'],Ms_A_per_m=Ms))
    J=model.J_Am2
    n=len(J)
    D=1/np.sqrt(J)
    K=2*model.K_J
    F=model.field_load_J(rf,order=d['Gauss'])[:,:2].copy()
    c1=clock()
    P,geom=model.cell_average_matrix(a,return_metadata=True)
    demag=AdjointDemag2D(P,geom,kernel,Ms,workers=1)
    mz=np.zeros((n,3))
    mz[:,2]=1
    stat=demag.full_static_action(mz)
    beta=cfg['Bz_T']-(stat[:,2]+K@mz[:,2])/J
    # Local part of the constrained Hessian in sqrt(moment) coordinates.
    W=sp.diags(D,format='csr')
    S=(W@K@W+sp.diags(beta)).tocsr()
    def dem(u):return demag.apply_response(u,eta=1.)
    def linear(z):
        v=z.reshape(n,2)
        return (S@v+D[:,None]*dem(v*D[:,None])+1j*om*(rot(v)+alpha*v)).ravel()
    c2=clock()
    Lp,Lm=[splu((S+sp.eye(n)*(1j*om*alpha+sign*om)).tocsc()) for sign in (-1.,1.)]
    def inv(z):
        x,y=z.reshape(n,2).T
        l=Lp.solve(x+1j*y)
        r=Lm.solve(x-1j*y)
        return np.column_stack((.5*(l+r),-.5j*(l-r))).ravel()
    b=(F*D[:,None]).ravel()
    op=LinearOperator((2*n,2*n),matvec=linear,dtype=complex)
    pre=LinearOperator((2*n,2*n),matvec=inv,dtype=complex)
    hist=[]
    c3=clock()
    z,info=gmres(op,b/norm(b),M=pre,atol=0,rtol=1e-12,restart=40,maxiter=10,callback_type='pr_norm',callback=hist.append)
    z*=norm(b)
    u=z.reshape(n,2)*D[:,None]
    end=clock()
    cost_peak=psutil.Process().memory_info()
    # Independent unscaled operator form, power balance, quadrature and work checks.
    raw=(K@u+dem(u)+J[:,None]*(beta[:,None]*u+1j*om*(alpha*u+rot(u)))-F)
    residual=norm(raw*D[:,None])/norm(b)
    power_in=-.5*w*np.vdot(F,u).imag
    power_loss=.5*w*om*alpha*np.sum(J[:,None]*abs(u)**2)
    F2=model.field_load_J(rf,order=d['audit_Gauss'])[:,:2]
    Vg=sum(np.sum(volume*g(points[:,:,0]*1e9)**2) for _,_,_,_,volume,points in model.iter_quadrature_geometry(d['audit_Gauss']))
    chi=np.vdot(F,u)/(Ms*d['B1_T']**2*Vg)
    Vaux=geom['cuboid_volume_m3']
    ptv=P.T@np.full(P.shape[0],Ms*Vaux)
    # Deterministic disjoint-support probes across inner band edges.
    x=model.nodes_m[:,0]*1e9
    band=patch or (-24,24)
    lfg=(x>band[0]+1e-6)&(x<band[1]-1e-6)
    rng=np.random.default_rng(75523)
    left=rng.normal(size=(n,2))*lfg[:,None]
    right=rng.normal(size=(n,2))*(~lfg[:,None])
    reaction={}
    for name,act in [('exchange',lambda v:K@v),('dipole',dem)]:
        lr=float(np.sum(right*act(left)))
        rl=float(np.sum(left*act(right)))
        reaction[name]=dict(inner_to_outer_J=lr,outer_to_inner_J=rl,relative=abs(lr-rl)/max(abs(lr),abs(rl),1e-290))
    assert all(abs(pair['inner_to_outer_J'])>0 for pair in reaction.values())
    pu=(P@u).reshape(*geom['shape_yx'],2)
    if a==0.125:pu=pu.reshape(pu.shape[0]//2,2,pu.shape[1]//2,2,2).mean((1,3))
    checks=dict(positive_J_and_static_axial_field=bool(min(J)>0 and min(beta)>0),
        moment_sum_rel=abs(J.sum()/(Ms*vol)-1),max_PTvolume_moment_rel=max(abs(ptv/J-1)),
        max_Pconstant_abs=max(abs(P@np.ones(n)-1)),torque_T=max(norm(stat[:,:2],axis=1)/J),
        max_rhs_quadrature_rel=norm(F2-F)/norm(F),reciprocity_rel=max(o['relative'] for o in reaction.values()),
        true_relative_residual=residual,relative_loss_balance=abs(power_in/power_loss-1),
        max_transverse=max(norm(u,axis=1)))
    bad=[k for k,v in checks.items() if (not v if isinstance(v,bool) else v>cfg['qa'][k])]
    if info:bad.append('GMRES_info')
    if power_in<=0:bad.append('passivity')
    with (here/'field.npz').open('xb') as f:np.savez(f,xy_m=model.nodes_m[:,:2],moment_Am2=J,load_J=F,spin=u,cell_avg_025=pu,trace_bounds_nm=model.element_bounds_nm)
    parts=dict(fe_load=c1-begin,P_FFT_static=c2-c1,LU=c3-c2,GMRES=end-c3,setup=c3-begin,total=end-begin)
    peak=psutil.Process().memory_info()
    res=dict(name=key,utc=utc(),limits=limits,plan=plan_sha,backend=OPERATOR_ID,python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
        cells=len(m.cells),nodes=n,all_nodes=len(model.all_nodes_m),constraints=len(model.all_nodes_m)-n,aux=P.shape[0],
        chi_invT=[chi.real,chi.imag],loss_W=power_in,loss_damping_W=power_loss,Vg_m3=Vg,
        min_J_Am2=min(J),sum_J_Am2=J.sum(),min_beta_T=min(beta),QA=checks,failed=bad,work=reaction,
        iterations=len(hist),info=int(info),history=hist,wall_s={k:v[0] for k,v in parts.items()},cpu_s={k:v[1] for k,v in parts.items()},
        through_solve_commit_MiB=cost_peak.peak_pagefile/2**20,peak_commit_MiB=peak.peak_pagefile/2**20,peak_RSS_MiB=peak.peak_wset/2**20,field_sha256=sha(here/'field.npz'))
    save(here/'record.json',res)
    print(key,n,info,len(hist),float(residual),'QA failures',bad,'seconds',float(parts['total'][0]),flush=True)
    if bad:raise SystemExit(3)
if __name__=='__main__':main()
