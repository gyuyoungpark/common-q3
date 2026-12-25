"""Optional 20% time estimate margin for mixed-reverse-1p25 at 72 ps only."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
INPUTS=ROOT/"inputs"
EXPECTED=ROOT/"expected"
MANIFEST=ROOT/"SHA256SUMS.txt"
PILOT="mixed-forward-2p5"
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS",
             "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OMP_THREAD_LIMIT"):
    os.environ[name]="1"


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def inspect():
    # Every file in the distributed source package is listed except the manifest itself.
    seen=set()
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        h,k=line.split("  ",1)
        p=(ROOT/k).resolve()
        if not p.is_relative_to(ROOT) or k in seen or digest(p)!=h:
            raise ValueError("Package checksum mismatch for "+k)
        seen.add(k)
    from driver.propagate import _read_case,_input,_INPUTS
    for n in _INPUTS:
        _input(INPUTS,n)
    for required in ("q3.py","bootstrap.py","driver/propagate.py","driver/limits.py",
                     "driver/score.py","expected/a0-fine.npz","plus/CMakeLists.txt",
                     "plus/src/bindings/pybind11/CMakeLists.txt"):
        if required not in seen:
            raise ValueError("Manifest missing "+required)
    for length in (4,72):
        for case in cases(length).values():
            _read_case(case,INPUTS)
    r=json.loads((EXPECTED/"receipt.json").read_bytes())
    if (digest(EXPECTED/"replay.json")!=r["replay_sha256"] or
        r["status"]!="REFINED_PASS_PRIOR_FAIL" or r["failed"]!=["reverse-72-fine"]):
        raise ValueError("Incorrect archival reference")
    return {"status":"SOURCE_AND_INPUTS_VERIFIED","files":len(seen),
            "package":digest(MANIFEST),"binding_loaded":False,
            "historical_status":r["status"],"historical_failure":r["failed"]}


def cases(duration):
    result={}
    for side,pitch in (("forward",.5),("reverse",.25)):
        for mesh in ("mixed","H2"):
            for label,dt in (("5",.005),("2p5",.0025),("1p25",.00125)):
                if dt==.00125 and (mesh,side)!=("mixed","reverse"):
                    continue
                result[f"{mesh}-{side}-{label}"]=dict(mesh=mesh,direction=side,
                    duration_ps=duration,dt_ps=dt,alpha=0,aux_nm=pitch)
    return result


def output_json(path,obj):
    text=json.dumps(obj,allow_nan=False,indent=2)
    with path.open("x",encoding="utf-8") as f:
        f.write(text+"\n")


def folder(base,key,length):
    return base/(key+"-"+str(length)+"ps")


def recorded(base,key,length,package):
    directory=folder(base,key,length)
    r=json.loads((directory/"completed.json").read_bytes())
    path=directory/"raw.npz"
    if (r.get("status")!="TRAJECTORY_ONLY" or r["case"]!=cases(length)[key] or
        r["package"]!=package or r["raw_sha256"]!=digest(path)):
        raise ValueError("Wrong run, different package, or damaged data in "+directory.name)
    return r,path


def commands():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    sub=parser.add_subparsers(dest="command",required=True)
    sub.add_parser("inspect",help="Validate package and inputs, no native import")
    sub.add_parser("plan",help="Print all trajectory settings without running")
    sub.add_parser("check-build",help="Inspect local ABI, binary and receipt, no native import")
    sub.add_parser("check-import",help="Load the private DOUBLE binding and Q3 classes without constructing a magnet")
    run=sub.add_parser("run",help="Run exactly one new trajectory",allow_abbrev=False)
    run.add_argument("case",choices=list(cases(4)))
    run.add_argument("--ps",choices=(4,72),required=True,type=int)
    run.add_argument("--allow-gpu-execution",required=True,action="store_true")
    check=sub.add_parser("compare",help="Evaluate a complete direction using new files only")
    check.add_argument("direction",choices=("forward","reverse"))
    for p in (run,check):
        p.add_argument("--root",type=Path,required=True,help="User-selected result parent outside the package")
    return parser.parse_args()


def main():
    args=commands()
    if not (args.command=="run" and args.case=="mixed-reverse-1p25" and args.ps==72 and args.allow_gpu_execution):
        raise SystemExit("This launcher is restricted to a 72 ps mixed-reverse-1p25 run. Use q3.py for all other commands.")
    header=inspect()
    if args.command=="inspect":
        return header
    if args.command=="plan":
        return dict(example=PILOT,short=cases(4),transmission=cases(72),simulation_started=False)
    import bootstrap
    if args.command=="check-build":
        return bootstrap.inspect_build()
    if args.command=="check-import":
        import tempfile
        with tempfile.TemporaryDirectory(prefix="q3-import-") as cache:
            os.environ["MPLCONFIGDIR"]=cache
            os.environ["CUDA_VISIBLE_DEVICES"]="-1"
            info=bootstrap.activate()
            import mumaxplus as mx
            bootstrap.check_import(mx)
            from mumaxplus.experimental.common_q3 import Q3Film,Q3Strip,Q3Midpoint
            from mumaxplus.experimental.common_q3.short_step import ShortStepMidpoint
            from driver import score
            return dict(status="IMPORT_ONLY",precision=mx.FP_PRECISION,version=mx.__version__,
                        api=[cls.__name__ for cls in (Q3Film,Q3Strip,Q3Midpoint,ShortStepMidpoint)])
    # No imports of the physical library and no output creation above this point.
    info=bootstrap.inspect_build()
    binary=digest(Path(info["binary"]))
    package=header["package"]
    base=args.root.expanduser().resolve()
    if base.is_relative_to(ROOT):
        raise ValueError("Use an output directory outside this package.")
    if args.command=="run":
        case=cases(args.ps)[args.case]
        out=folder(base,args.case,args.ps)
        if args.ps==72:
            pilot,pilot_path=recorded(base,args.case,4,package)
            if pilot["binary_sha256"]!=binary:
                raise ValueError("Use the same private build as the pilot.")
            predicted=1.2*18*pilot["metrics"]["integration_s"]+120
            if not (0<predicted<10800):
                raise RuntimeError("Projected 72 ps duration exceeds the preset budget.")
    else:
        out=base/("comparison-"+args.direction)
        chosen={k:v for k,v in cases(72).items() if v["direction"]==args.direction}
        paths={}
        for k in chosen:
            rec,paths[k]=recorded(base,k,72,package)
            if rec["binary_sha256"]!=binary:
                raise ValueError("Runs must use one native build.")
    if out.exists():
        raise FileExistsError(f"Preserving existing output {out}. Select a new result root.")
    from driver.limits import Guard
    import psutil
    out.mkdir(parents=True,exist_ok=False)
    guard=None
    try:
        guard=Guard(out)
        os.environ["MPLCONFIGDIR"]=str(out/"mpl")
        bootstrap.activate()
        import mumaxplus as mx
        bootstrap.check_import(mx)
        from driver import propagate,score
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            if args.command=="run":
                metrics=propagate.run(case,INPUTS,out,guard)
                result=dict(status="TRAJECTORY_ONLY",case=case,metrics=metrics,raw_sha256=digest(out/"raw.npz"))
                if args.ps==72:
                    result["prefix"]=score.prefix(out/"raw.npz",pilot_path)
                    result["pilot_sha256"]=pilot["raw_sha256"]
                if args.case==PILOT and args.ps==4:
                    result["example"]=score.example(out/"raw.npz",EXPECTED/"a0-fine.npz")
                    if not result["example"]["agreement"]:
                        output_json(out/"disagreement.json",result)
                        raise RuntimeError("Archived 4 ps example disagrees with this build.")
            else:
                result=score.study(paths,chosen,args.direction,INPUTS,guard)
                result["inputs_sha256"]={k:digest(p) for k,p in paths.items()}
        result.update(package=package,binary_sha256=binary,resources=guard.record())
        output_json(out/"completed.json",result)
        return result
    except Exception as exc:
        output_json(out/"failure.json",dict(error=type(exc).__name__,reason=str(exc),package=package))
        raise
    finally:
        if guard is not None:
            guard.stop.set()


if __name__=="__main__":
    answer=main()
    print(json.dumps(answer,indent=2,allow_nan=False))
    sys.exit(2 if answer.get("status")=="NOT_QUALIFIED" else 0)
