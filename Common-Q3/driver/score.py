"""Postprocess only files supplied by an explicit user request."""
from pathlib import Path
import json
import numpy as np


def relative(a, b):
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Shape or finite-value check failed")
    norm = np.linalg.norm(b)
    if not norm > 0:
        raise ValueError("The reference has zero norm")
    return float(np.linalg.norm(a-b)/norm)


def example(raw, ref):
    """An installation diagnostic with a saved source signal, not a spatial test."""
    with np.load(raw, allow_pickle=False) as new, np.load(ref, allow_pickle=False) as old:
        t = old["times_ps"][old["sample_indices"]]
        np.testing.assert_allclose(new["times_ps"], t, rtol=0, atol=1e-13)
        np.testing.assert_array_equal(new["nodes_nm"], old["nodes_nm"])
        np.testing.assert_allclose(new["J"], old["J"], rtol=1e-12, atol=0.)
        u, b = new["source_signal"], old["source_signal"]
        if b.shape != (11,) or min(np.min(abs(u)),np.min(abs(b))) <= 1.e-6*np.sqrt(np.mean(abs(b)**2)):
            raise ValueError("Source probe has insufficient phase support")
        metrics = dict(offset_rms=relative(new["offsets"],old["offsets"]),
                       signal_rms=relative(u,b),
                       phase_deg=float(np.rad2deg(np.sqrt(np.mean(np.angle(u*b.conj())**2)))),
                       equilibrium_rms=relative(new["q"],old["q"]),
                       energy_record_rms=relative(new["excess_J"],old["excess_J"]))
        metrics["agreement"] = (max(metrics["offset_rms"],metrics["signal_rms"]) <= .001
                                and metrics["phase_deg"] <= .1)
        return metrics


def prefix(full, pilot):
    """Check saved states and every-step energy for the matching first 4 ps."""
    with np.load(full,allow_pickle=False) as a, np.load(pilot,allow_pickle=False) as b:
        for key in ("dt_ps","aux_nm","source_nm","nodes_nm","q","J","tangent_seed"):
            np.testing.assert_array_equal(a[key],b[key])
        np.testing.assert_array_equal(a["times_ps"][:11],b["times_ps"])
        v=b["offsets"]
        u=a["offsets"][:11]
        weight=np.sqrt(b["J"])[None,:,None]
        rms=relative(u*weight,v*weight)
        peak=float(np.max(abs(u-v))/np.max(abs(v)))
        energy=b["excess_J"]
        discrepancy=float(np.max(abs(a["excess_J"][:len(energy)]-energy))/energy[0])
        if not (max(rms,peak)<=1e-10 and 0<=discrepancy<=1e-8):
            raise ArithmeticError("The first 4 ps disagree with the corresponding pilot.")
        return dict(J_rms=rms, peak_relative=peak, energy_peak_relative=discrepancy)


def port_errors(a, b, side, plan, time_pair):
    """Table S17 and Figure 3. Never align, rescale or fit either record."""
    t = b["times_ps"]
    np.testing.assert_array_equal(t, a["times_ps"])
    np.testing.assert_allclose(t, np.arange(181)*.4, rtol=0, atol=1e-13)
    lo,hi = plan["arrival_ps"][side]
    ii = np.flatnonzero((t >= lo-1e-13) & (t <= hi+1e-13))
    np.testing.assert_allclose(t[ii[[0,-1]]], [lo,hi], rtol=0, atol=1e-13)
    if len(ii) != (81 if side=="forward" else 89):
        raise ValueError("Window differs from the protocol")
    for raw in (a,b):
        np.testing.assert_array_equal(raw["ports_nm"],plan["ports_nm"])
        if raw["signals"].shape != (181,8) or not np.isfinite(raw["signals"]).all():
            raise ValueError("Invalid transmitted signals")
    w=np.ones(len(ii))
    w[[0,-1]]=.5  # equal output spacing cancels in both ratios
    ports={}
    for j,pos in enumerate(plan["ports_nm"]):
        if pos*plan["source"]["centres_nm"][side] >= 0:
            continue
        x,y=a["signals"][ii,j],b["signals"][ii,j]
        amp=abs(y)
        mask=(amp>0)&(amp>=.1*amp.max())
        power=w*amp**2
        if power.sum()<=0 or mask.sum()<2 or not np.all(abs(x[mask])>0):
            raise ValueError("Insufficient phase support")
        phase=np.angle(x[mask]*y[mask].conj())
        ports[str(pos)]=dict(wave_relative=float(np.sqrt((w@abs(x-y)**2)/power.sum())),
                             phase_rms_deg=float(np.degrees(np.sqrt(np.average(phase**2,weights=power[mask])))),
                             phase_samples=int(mask.sum()))
    if len(ports)!=4:
        raise ValueError("Expected four downstream ports")
    wave=max(p["wave_relative"] for p in ports.values())
    angle=max(p["phase_rms_deg"] for p in ports.values())
    return dict(ports=ports, max_wave_relative=wave, max_phase_deg=angle,
                ports_pass=(wave<=(.001 if time_pair else .02) and angle<=(.1 if time_pair else 1.)))


def time_pair(a_path,b_path,fine_case,inputs,guard):
    from .propagate import compare_h
    H=compare_h(a_path,b_path,fine_case,inputs,guard)
    plan=json.loads((inputs/'strip-protocol.json').read_bytes())
    with np.load(a_path,allow_pickle=False) as a, np.load(b_path,allow_pickle=False) as b:
        weight=np.sqrt(b["J"])[None,:,None]
        J=relative(a["offsets"]*weight,b["offsets"]*weight)
        stats=port_errors(a,b,fine_case["direction"],plan,True)
    return dict(H_rms=H,J_rms=J,passed=bool(H<=.001 and J<=.001 and stats["ports_pass"]),**stats)


def study(paths, cases, side, inputs, guard):
    """Use predeclared adjacent pairs. Retain the earlier reverse result even if it fails."""
    plan=json.loads((inputs/'strip-protocol.json').read_bytes())
    prefix=lambda mesh:mesh+"-"+side+"-"
    pairs={}
    for mesh in ("mixed","H2"):
        p=prefix(mesh)
        pairs[mesh+"_original"]=time_pair(paths[p+"5"],paths[p+"2p5"],cases[p+"2p5"],inputs,guard)
    selected="mixed_original"
    if side=="reverse":
        p=prefix("mixed")
        selected="mixed_refined"
        pairs[selected]=time_pair(paths[p+"2p5"],paths[p+"1p25"],cases[p+"1p25"],inputs,guard)
    clocks=pairs[selected]["passed"] and pairs["H2_original"]["passed"]
    a_path,b_path=(paths[prefix(x)+"2p5"] for x in ("mixed","H2"))
    with np.load(a_path,allow_pickle=False) as a, np.load(b_path,allow_pickle=False) as b:
        e1=relative(a["initial_field"],b["initial_field"])
        e2=relative(a["initial_cartesian"],b["initial_cartesian"])
        for r in (a,b):
            if r["dt_ps"].item()!=.0025 or r["initial_field"].shape!=(10240,3) or r["initial_cartesian"].shape!=(10240,3):
                raise ValueError("Primary case or initial-field geometry differs")
        stats=port_errors(a,b,side,plan,False)
    valid=bool(clocks and max(e1,e2)<=.001 and stats["ports_pass"])
    original=pairs["mixed_original"]
    earlier_failure=(side=="reverse" and not original["passed"])
    h_only=(earlier_failure and original["H_rms"]>.001 and original["J_rms"]<=.001
            and original["ports_pass"])
    label="MATCHED_PASS"
    if earlier_failure:
        label="REFINED_PASS_PRIOR_FAIL" if h_only else "REFINED_PASS_DIFFERENT_PRIOR_FAILURE"
    return dict(direction=side,time_pairs=pairs,mixed_time_pair_used=selected,
                qualified_clocks=clocks,primary_dt_ps=.0025,
                tangent_initial_relative=e1,cartesian_initial_relative=e2,
                four_ports=stats,matched_qualified=valid,
                status=label if valid else "NOT_QUALIFIED",
                reproduces_archived_time_pattern=bool(valid and (side=="forward" or h_only)),
                scope="Regenerated time and transmission metrics only. No broadband reflectance or cost test.")
