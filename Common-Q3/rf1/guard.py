"""Run in our own process only. Windows x64 nested Job limit, no other PID accessed."""
import sys, os, hashlib, json, datetime, ctypes as c
from pathlib import Path
import psutil
root=Path(__file__).resolve().parent
plan_sha='59981b9bf6eff8f0f8ab9c6c21fa6169678e9507b4e0fbe2cecadc68c08cb40b'
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def save(path,o):
    with path.open('x',encoding='utf8') as f: json.dump(o,f,ensure_ascii=False,indent=2,allow_nan=False)
def utc(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):return json.loads(p.read_bytes())
assert sha(root/'plan.json')==read(root/'seal.json')['sha256']==plan_sha and not sys.flags.optimize and sys.flags.isolated
cfg=read(root/'plan.json')
def guard():
    assert os.name=='nt' and c.sizeof(c.c_void_p)==8
    for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
        os.environ[v]='1'
    p=psutil.Process()
    p.cpu_affinity([15])
    p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    k=c.WinDLL('kernel32',use_last_error=True)
    k.CreateJobObjectW.restype=c.c_void_p
    job=c.c_void_p(k.CreateJobObjectW(None,None))
    # JOBOBJECT_EXTENDED_LIMIT_INFORMATION x64, flags and ProcessMemoryLimit
    a=c.create_string_buffer(144)
    c.c_uint32.from_buffer(a,16).value=0x100
    c.c_size_t.from_buffer(a,112).value=4*2**30
    if not job or not k.SetInformationJobObject(job,9,c.byref(a),144) or not k.AssignProcessToJobObject(job,c.c_void_p(-1)):
        raise c.WinError(c.get_last_error())
    get=c.create_string_buffer(144)
    if not k.QueryInformationJobObject(job,9,c.byref(get),144,None):raise c.WinError(c.get_last_error())
    assert c.c_size_t.from_buffer(get,112).value==4*2**30 and c.c_uint32.from_buffer(get,16).value & 0x100
    assert p.cpu_affinity()==[15] and p.nice()==psutil.BELOW_NORMAL_PRIORITY_CLASS
    return {'cpu':p.cpu_affinity(),'priority':p.nice().name,'cap_bytes':4*2**30}
if __name__=='__main__':print(guard())
