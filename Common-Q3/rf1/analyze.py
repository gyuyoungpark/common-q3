"""Archive-only comparison with stage gates read from the unmodified plan."""
import sys,statistics,math,csv,cmath
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from guard import *
guard()
import numpy as np
out=root/'runs'
start=read(out/'start.json')
end=read(out/'done.json')
for f,h in start['pins'].items():assert sha(root/f)==h
assert start['order']==cfg['order'] and end['unchanged_sources']
for f,h in read(root/'inputs.json')['local'].items():assert sha(root/f)==h
records={}
arrays={}
qa={}
rows=[]
for idx,k in enumerate(cfg['order']):
    d=out/('%02d-%s'%(idx+1,k))
    assert sha(d/'record.json')==end['records'][d.name]
    r=read(d/'record.json')
    ex=read(d/'exit.json')
    assert r['plan']==plan_sha and r['name']==k and not r['failed'] and ex['exit']==0 and ex['wall_s']<10800
    assert r['peak_commit_MiB']<4096 and r['limits']==start['limits']
    assert sha(d/'field.npz')==r['field_sha256']
    r['inclusive_s']=ex['wall_s']
    for key,value in r['QA'].items():
        assert value if isinstance(value,bool) else value<=cfg['qa'][key]
        qa[key]=max(value,qa.get(key,value))
    records.setdefault(k,[]).append(r)
    with np.load(d/'field.npz',allow_pickle=False) as f:
        field=f['cell_avg_025']
        if k not in arrays:arrays[k]=field
        # Cross-check analytic normalization, a direct real-period reconstruction and original projection math.
        assert np.isfinite(field).all() and field.shape==(64,512,2)
        drv=cfg['drive']
        sig=drv['sigma_nm']*1e-9
        exact_g2=math.sqrt(math.pi)*sig*(1+math.exp(-(2*math.pi*drv['sigma_nm']/drv['lambda_nm'])**2))/2
        assert abs(r['Vg_m3']/(exact_g2*16e-9*2e-9)-1)<1e-12
        extracted=np.sum(f['load_J'][:,0]*f['spin'][:,0])/(cfg['Ms_A_m']*r['Vg_m3']*drv['B1_T']**2)
        assert abs(extracted/complex(*r['chi_invT'])-1)<1e-12
    rows.append(dict(run=d.name,mesh=k,nodes=r['nodes'],elements=r['cells'],aux=r['aux'],iterations=r['iterations'],
                  **dict((a+'_s',v) for a,v in r['wall_s'].items()),cpu_total_s=r['cpu_s']['total'],inclusive_s=r['inclusive_s'],
                  commit_MiB=r['peak_commit_MiB'],through_solve_commit_MiB=r['through_solve_commit_MiB'],RSS_MiB=r['peak_RSS_MiB'],
                  chi_real_invT=r['chi_invT'][0],chi_imag_invT=r['chi_invT'][1],loss_W=r['loss_W']))
assert len(rows)==len(end['records'])
def rec(k):return records[k][0]
def chi(k):return complex(*rec(k)['chi_invT'])
def stats(k):
    rr=[r for r in rows if r['mesh']==k]
    metrics={p:statistics.median(d[p] for d in rr) for p in rr[0] if p not in ['mesh','run']}
    metrics.update(repeats=len(rr),minimum_s=min(d['total_s'] for d in rr),maximum_s=max(d['total_s'] for d in rr),
                   maximum_commit_MiB=max(d['commit_MiB'] for d in rr),constraints=rec(k)['constraints'])
    return metrics
repeat=max(abs(complex(*r['chi_invT'])/chi(k)-1) for k in records for r in records[k])
assert repeat<=cfg['qa']['repeat_chi_rel']
x=np.abs((np.arange(512)+.5)*.25-64)
masks={'all':x>=0,'center':x<24,'interfaces':abs(x-24)<4,'exterior':x>=24}
def cmp(k,j,limits):
    v=chi(k)/chi(j)
    wave=100*abs(v-1)
    phase=abs(math.degrees(cmath.phase(v)))
    ac=np.exp(2j*math.pi*np.arange(240)/240.)
    rf=lambda n:np.real(chi(n)*ac)
    assert abs(wave-100*np.linalg.norm(rf(k)-rf(j))/np.linalg.norm(rf(j)))<1e-11
    full=np.linalg.norm(arrays[j])
    fields={}
    for label,m in masks.items():
        err=np.linalg.norm((arrays[k]-arrays[j])[:,m,:])
        ref=np.linalg.norm(arrays[j][:,m,:])
        fields[label]=dict(local_pct=100*err/ref,pct_of_full=100*err/full,ref_pct_of_full=100*ref/full)
    return dict(test=k,ref=j,wave_pct=wave,phase_deg=phase,amplitude_signed_pct=100*(abs(v)-1),power_signed_pct=100*(rec(k)['loss_W']/rec(j)['loss_W']-1),meets_limits=wave<=limits[0] and phase<=limits[1],fields=fields)
edges=[cmp(k,j,cfg['reference_max_pct_deg']) for k,j in cfg['reference_edges_test_denominator']]
valid=all(e['meets_limits'] for e in edges)
cases={j:{k:cmp(k,j,cfg['candidate_max_pct_deg']) for k in ['H4','mixed','shift']} for j in ['H2','H1a']}
stats_all={k:stats(k) for k in records}
same_nodes=rec('mixed')['nodes']==rec('shift')['nodes']
desired=valid and all(not c['H4']['meets_limits'] and c['mixed']['meets_limits'] for c in cases.values())
strong=desired and same_nodes and all(c['H4']['wave_pct']>5 and not c['shift']['meets_limits'] for c in cases.values())
def ratios(a,b):
    return {q:stats_all[a][q]/stats_all[b][q] for q in ['nodes','total_s','cpu_total_s','commit_MiB','through_solve_commit_MiB','RSS_MiB','GMRES_s','setup_s','inclusive_s']}
results=dict(utc=utc(),plan=plan_sha,qa_max=qa,repeat_relative=repeat,ref_valid=valid,edges=edges,candidates=cases,same_nodes=same_nodes,desired=desired,strong=strong,
             cost=stats_all,mixed_over_H2=ratios('mixed','H2'),mixed_over_H4=ratios('mixed','H4'),max_commit_MiB=max(r['commit_MiB'] for r in rows))
save(root/'analysis.json',results)
with (root/'cost.csv').open('x',encoding='utf8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print('valid,desired,strong',valid,desired,strong)
for r in edges+[v for c in cases.values() for v in c.values()]:
    print(r['test'],r['ref'],*[round(r[k],9) for k in ['wave_pct','phase_deg','power_signed_pct']],*[round(f['local_pct'],5) for f in r['fields'].values()])
for k,v in stats_all.items():print(k,*[round(v[q],4) for q in ['nodes','total_s','cpu_total_s','commit_MiB','GMRES_s','setup_s']])
