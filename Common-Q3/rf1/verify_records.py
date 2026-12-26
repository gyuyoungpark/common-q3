"""RF1 archive integrity, cached verdicts and cost rows only. No solver imports."""
import sys, json, io, csv, zipfile, hashlib
from pathlib import Path
if not __debug__:raise RuntimeError("Run without -O")
rf=Path(__file__).resolve().parent
def digest(b):return hashlib.sha256(b).hexdigest()
def check_zip(ar):
    assert ar.testzip() is None and len(ar.namelist())==len(set(ar.namelist()))
    entries={name:h for h,name in (t.split('  ',1) for t in ar.read('SHA256SUMS.txt').decode().splitlines())}
    assert set(entries)|{'SHA256SUMS.txt'}==set(ar.namelist())
    for name,h in entries.items():assert digest(ar.read(name))==h,name
with zipfile.ZipFile(sys.argv[1]) as ar:
    check_zip(ar)
    def read(n):return ar.read('RF1/'+n)
    def obj(n):return json.loads(read(n))
    def table(n):return list(csv.DictReader(io.StringIO(read(n).decode())))
    for n in ['seal.json','plan.json','inputs.json']:
        assert read(n)==(rf/n).read_bytes()
    seal=obj('seal.json')
    plan=obj('plan.json')
    assert digest(read('plan.json'))==seal['sha256']=='59981b9bf6eff8f0f8ab9c6c21fa6169678e9507b4e0fbe2cecadc68c08cb40b'
    for f,h in obj('inputs.json')['local'].items():
        assert digest((rf/f).read_bytes())==h,f
    start=obj('runs/start.json')
    end=obj('runs/done.json')
    assert seal['UTC']<start['utc']<end['utc'] and end['unchanged_sources']
    for f,h in start['pins'].items():assert digest((rf/f).read_bytes())==h,f
    a=obj('analysis.json')
    assert a['plan']==seal['sha256']
    costs=table('cost.csv')
    assert [r['mesh'] for r in costs]==start['order']==plan['order']
    assert len(costs)==len(end['records'])==13
    for row in costs:
        name=row['run']
        directory='runs/'+name+'/'
        b=read(directory+'record.json')
        assert digest(b)==end['records'][name]
        r=json.loads(b)
        assert digest(read(directory+'field.npz'))==r['field_sha256']
        assert not r['failed'] and obj(directory+'exit.json')['exit']==0 and r['plan']==a['plan']
        assert float(row['total_s'])==r['wall_s']['total']
        assert float(row['commit_MiB'])==r['peak_commit_MiB']<4096
        assert int(row['nodes'])==r['nodes'] and row['mesh']==r['name']
        assert [float(row[k]) for k in ('chi_real_invT','chi_imag_invT')]==r['chi_invT']
    medians=table('medians.csv')
    assert len(medians)==len(a['cost'])==7
    for row in medians:
        mesh=row['case']
        for k,v in a['cost'][mesh].items(): assert float(row[k])==v
        records=[r for r in costs if r['mesh']==mesh]
        assert len(records)==int(row['repeats'])
        for k in ['total_s','commit_MiB','RSS_MiB','GMRES_s','P_FFT_static_s']:
            assert sorted(float(r[k]) for r in records)[len(records)//2]==float(row[k])
    pairs=table('comparisons.csv')
    assert len(pairs)==10
    for row in pairs:
        if row['comparison']=='reference':
            d=next(k for k in a['edges'] if [k['test'],k['ref']]==[row['test'],row['ref']])
            lim=plan['reference_max_pct_deg']
        else:
            d=a['candidates'][row['ref']][row['test']]
            lim=plan['candidate_max_pct_deg']
        assert float(row['wave_pct'])==d['wave_pct'] and float(row['phase_deg'])==d['phase_deg']
        assert d['meets_limits']==(d['wave_pct']<=lim[0] and d['phase_deg']<=lim[1])
    assert a['ref_valid'] and a['same_nodes']
    for tests in a['candidates'].values():
        assert tests['mixed']['meets_limits'] and not tests['shift']['meets_limits'] and not tests['H4']['meets_limits']
    print('Archived data verified: 13 records, 7 configurations, 4 reference edges and 6 candidate comparisons. No simulation.')
