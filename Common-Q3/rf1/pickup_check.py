"""Post-processing only. Tensor cubic reconstruction from 0.25 nm volume averages.
Each 1 nm tile lies in one leaf for all seven meshes. Four subcell means per
coordinate determine the full cubic. No FE basis, load vector or solve here.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from guard import *
guard()
import numpy as np
d=cfg['drive']
analysis=read(root/'analysis.json')
F={}
edges=np.linspace(-1,1,5)
# A[j,k] is the j-th subinterval average of Legendre k on the tile.
A=np.array([[np.polynomial.Legendre.basis(k).integ()(b)-np.polynomial.Legendre.basis(k).integ()(a) for k in range(4)] for a,b in zip(edges[:-1],edges[1:])])/.5
inv=np.linalg.inv(A)
def eval_matrix(t):return np.polynomial.legendre.legvander(t,3)@inv
t,w=np.polynomial.legendre.leggauss(18)
xp=np.arange(-64,64)[:,None]+(t[None,:]+1)/2
gp=np.exp(-((xp-.7)/6.)**2/2)*np.cos(2*np.pi*(xp-.7)/5.5)
proj=eval_matrix(t)
verify={}
profiles={}
for k in analysis['cost']:
    i=cfg['order'].index(k)+1
    case=root/'runs'/('%02d-%s'%(i,k))
    r=read(case/'record.json')
    assert sha(case/'field.npz')==r['field_sha256']
    with np.load(case/'field.npz',allow_pickle=False) as f:
        fxy=f['cell_avg_025']
    F[k]=fxy
    myavg=fxy.mean(axis=0)[:,0].reshape(128,4)
    u=myavg@proj.T
    est=np.sum(gp*u*w)/(np.sum(gp**2*w)*1e-4)
    v=complex(*r['chi_invT'])
    verify[k]=dict(chi_per_T=[est.real,est.imag],rel=abs(est/v-1))
    assert verify[k]['rel']<1e-10
    profiles[k]=(myavg@eval_matrix(np.linspace(-1,1,32,endpoint=False)).T).ravel()
# Integrate the full polynomial L2 errors with a product 4-point rule, not a nodal sample.
p,q=np.polynomial.legendre.leggauss(4)
R=eval_matrix(p)*np.sqrt(q[:,None]/2)
def weighted(a):
    b=a.reshape(16,4,128,4,2)
    return np.einsum('ij,kl,ajblc->abikc',R,R,b,optimize=True)
U={k:weighted(a) for k,a in F.items()}
err={}
for k,j in [(k,j) for j in ['H2','H1a'] for k in ['H4','mixed','shift']]+[('H2','H1'),('H2','H1a')]:
    calc=lambda v:float(np.linalg.norm(v))
    delta=U[k]-U[j]
    err[k+'_'+j]=dict(full_pct=100*calc(delta)/calc(U[j]),center_pct=100*calc(delta[:,40:88])/calc(U[j][:,40:88]))
save(root/'pickup_check.json',dict(verification=verify,max_rel=max(v['rel'] for v in verify.values()),condition=float(np.linalg.cond(A)),polynomial_L2=err))
with (root/'profiles.npz').open('xb') as f: np.savez(f,x_nm=np.arange(-64,64,1./32),**profiles)
print('maximum independent pickup discrepancy',max(v['rel'] for v in verify.values()))
print(err)
