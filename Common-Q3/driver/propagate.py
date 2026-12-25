"""Nonlinear DMI strip demonstration and time refinement on regenerated states.

Use the program's command line. The caller selects isolated DOUBLE bindings,
sets resource limits and owns the new output directory. Importing this file
does not initialize the solver. Relative errors are fractions, not percentages.
"""

import hashlib
import json
import math
from pathlib import Path
import time


_INPUTS = {
    "strip-protocol.json": "cfbeb918b34cbacd153745fbbf8d8b3c6d84fc7e39837696a795077f6be86401",
    "midpoint-plan.json": "40d26cad9bf28a60af0160c8c3f14222b43a575d15d0a855f81d333c573a5424",
    "common-physical-master.npz": "0426ead7dd2c04b61907391c0728f0444a679a74e85fd9cd38cda3501d4d8f21",
    "kernel-a05.npy": "3ffac551a1885dda5e326288e483d0626c1eaa212ef34ffbd7d1c5022f511c5b",
    "kernel-a025.npy": "ad34903fbb90bb8a859ffe8b423ee35a03c89fa78c03200590022beeb79a8869",
}
_PITCH_NM = {"forward": 0.5, "reverse": 0.25}
_STATES = {"mixed": 3967, "H2": 6253}


def _input(folder, name):
    path = Path(folder) / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != _INPUTS[name]:
        raise ValueError(f"Input differs from the strip benchmark: {name}")
    return path


def _read_case(case, inputs):
    # The archival strip file supplies the geometry, material and observation
    # rules. Its historical linear clocks are NOT the nonlinear step sizes.
    side = case["direction"]
    mesh = case["mesh"]
    duration = case["duration_ps"]
    dt = case["dt_ps"]
    if side not in _PITCH_NM or mesh not in _STATES or duration not in (4, 72):
        raise ValueError("Expected forward/reverse, mixed/H2 and 4/72 ps")
    aux = _PITCH_NM[side]
    refined = side == "reverse" and mesh == "mixed" and dt == 0.00125
    if not refined and dt not in (0.005, 0.0025):
        raise ValueError("Unsupported midpoint step for this direction and mesh")
    if case.get("alpha", 0) != 0 or case.get("aux_nm", aux) != aux:
        raise ValueError("This benchmark requires undamped propagation and its fixed dipole grid")
    plan = json.loads(_input(inputs, "strip-protocol.json").read_text(encoding="utf-8"))
    spec = dict(plan["candidate" if mesh == "mixed" else "reference"], aux_nm=aux)
    return plan, spec, mesh, side, int(duration), float(dt)


def _check(metrics, gate, key, value, limit=None):
    x = float(value)
    bound = gate[key] if limit is None else limit
    if not 0 <= x <= bound:
        raise ArithmeticError(f"{key} = {x:.15g} outside [0, {bound}]")
    metrics[key] = x


def _seed(np, q, tangent):
    """Displacement on the unit sphere without subtraction of near-equal numbers."""
    d2 = np.sum(tangent * tangent, axis=1)[:, None]
    if not np.isfinite(d2).all() or np.max(d2) >= 1:
        raise ValueError("Initial field lies outside the tangent chart")
    return tangent - q * (d2 / (1 + np.sqrt(1 - d2)))


def _cross_checks(np, wave, film, method, metrics, gate, pilot):
    """Test both cross-cut derivatives and the constrained Hessian before stepping."""
    q = wave.m
    _check(metrics, gate, "torque_T", np.max(np.linalg.norm(method.reference_torque, axis=1)))
    normal = np.sum(q * method.reference_field, axis=1)
    np.testing.assert_allclose(normal, wave.normal, rtol=1e-11, atol=1e-11)
    rng = np.random.default_rng(12162026)
    left = wave.nm[:, 0] < 0
    x, y = rng.normal(size=(2, wave.n, 3))
    x[~left] = 0.
    y[left] = 0.
    xy = float(np.sum(x * film._gradient(y)))
    yx = float(np.sum(y * film._gradient(x)))
    if not (abs(xy) > 0 and abs(yx) > 0):
        raise ArithmeticError("Missing cross-cut coupling")
    metrics["work_J"] = [xy, yx]
    _check(metrics, gate, "adjoint", abs(xy - yx) / max(abs(xy), abs(yx)))
    probe = (rng if pilot else np.random.default_rng(1216)).normal(size=2 * wave.n)
    direct = (wave.tangent_map.T @ film._gradient(wave.cartesian(probe)).T.ravel()
              + np.tile(normal, 2) * probe)
    restricted = wave.hess(probe)
    _check(metrics, gate, "tangent_parity",
           np.linalg.norm(direct - restricted) / np.linalg.norm(restricted), 1e-10)


def _pilot_parity(np, wave, method, baseline, u0):
    """The H2 four-picosecond controls compare the first three steps to GMRES."""
    x, y = u0.copy(), u0.copy()
    sqrt_j = np.sqrt(wave.model.J_Am2)[:, None]
    maximum = 0.
    for _ in range(3):
        x = method.advance_offset(x)[0]
        y = baseline.advance_offset(y)[0]
        error = np.linalg.norm((x - y) * sqrt_j) / np.linalg.norm(y * sqrt_j)
        if not 0 <= error <= 1e-8:
            raise ArithmeticError(f"First-three-step GMRES discrepancy: {error}")
        maximum = max(maximum, float(error))
    return maximum


def run(case: dict, inputs: Path, output: Path, guard=None) -> dict:
    """Generate one lossless trajectory. A successful run qualifies no clock pair."""
    plan, spec, mesh, side, duration, dt = _read_case(case, inputs)
    gate = json.loads(_input(inputs, "midpoint-plan.json").read_text(encoding="utf-8"))["gate"]
    target = Path(output) / "raw.npz"
    if target.exists() or not target.parent.is_dir():
        raise FileExistsError("Supply a fresh, already-created output directory")
    if guard is None:
        guard = lambda stage: None
    guard("strip assembly")
    import numpy as np
    import mumaxplus as mx
    from mumaxplus.experimental.common_q3 import Q3Film, Q3Midpoint, Q3Strip
    from mumaxplus.experimental.common_q3.repeated import LastActionFilm
    from mumaxplus.experimental.common_q3.short_step import ShortStepMidpoint

    if mx.FP_PRECISION != "DOUBLE":
        raise RuntimeError("This benchmark requires the DOUBLE MuMax+ binding")
    wave = Q3Strip(plan, spec)
    q, j = wave.m, wave.model.J_Am2
    total = float(j.sum())
    if (wave.n != _STATES[mesh] or not np.all(j > 0) or
            not abs(total / 4.4032e-18 - 1) <= 1e-10 or not wave.hess_lower_T > 0 or
            not wave.torque_T[-1] <= gate["torque_T"] or (wave.ny, wave.nx) != (16, 640)):
        raise ArithmeticError("Mesh, moment, equilibrium or Hessian check failed")
    with np.load(_input(inputs, "common-physical-master.npz"), allow_pickle=False) as master:
        wave.set_initial_field(master["source_nodes_nm"], master["forward"], master["reverse"])
        tangent = wave.cartesian(wave.source(side)[0])
        if mesh == "H2":
            np.testing.assert_array_equal(master["source_nodes_nm"], wave.nm)
            raw = master[side]
            projected = raw - q * np.sum(raw * q, axis=1, keepdims=True)
            if not np.linalg.norm(tangent - projected) <= 1e-12 * np.linalg.norm(projected):
                raise ArithmeticError("H2 tangent disagrees with the master")
    u = _seed(np, q, tangent)
    # Use the archived solver selection. Both correction paths include
    # the full nonlocal field in the residual of the same midpoint equation.
    short_step = mesh == "H2" or dt == 0.00125
    film_class = LastActionFilm if short_step else Q3Film
    method_class = ShortStepMidpoint if short_step else Q3Midpoint
    film_kw = dict(D_J_per_m2=plan["D_J_per_m2"],
                   bias_T=(0., plan["bias_y_T"], 0.), backend="mumax-fft")
    integration_kw = dict(gamma_rad_s_T=plan["gamma_rad_s_T"], alpha=0., dt_ps=dt)
    film = film_class(wave.model, spec["aux_nm"], **film_kw)
    method = method_class(film, q, **integration_kw)
    metrics = dict(states=int(wave.n), total_moment_Am2=total, dt_ps=dt,
                   aux_nm=spec["aux_nm"], method=method_class.__name__)
    pilot = duration == 4 and side == "forward" and mesh == "mixed"
    _cross_checks(np, wave, film, method, metrics, gate, pilot)
    if duration == 4 and mesh == "H2":
        basic = Q3Film(wave.model, spec["aux_nm"], **film_kw)
        baseline = Q3Midpoint(basic, q, **integration_kw)
        metrics["three_step_parity"] = _pilot_parity(np, wave, method, baseline, u)
        del basic, baseline
    steps = round(duration / dt)
    stride = round(plan["sample_ps"] / dt)
    if steps % stride or steps * dt != duration or stride * dt != plan["sample_ps"]:
        raise ValueError("Incompatible output and time-step clocks")
    count = steps // stride + 1
    times = np.arange(count) * plan["sample_ps"]
    offsets = np.empty((count, wave.n, 3))
    profiles = np.empty((count, wave.nx, 2))
    energy = np.empty(steps + 1)
    diagnostics = np.empty((steps, 5))
    energy_scale = plan["bias_y_T"] * total
    energy[0] = method.excess_J(u)
    if not energy[0] > 0:
        raise ArithmeticError("Nonpositive initial excitation")
    guard("begin midpoint integration")
    start = time.perf_counter()
    for i in range(steps + 1):
        if i % stride == 0:
            offsets[i // stride] = u
            section = (wave.P @ u).reshape(wave.ny, wave.nx, 3).mean(axis=0)
            profiles[i // stride] = section[:, [0, 2]]
        if i == steps:
            break
        old = u
        u, b, r, n_updates = method.advance_offset(old)
        mid = q + .5 * (old + u)
        inc = method.scale * np.cross(mid, b)
        energy[i + 1] = method.excess_J(u)
        diagnostics[i] = (
            np.max(abs(np.linalg.norm(q + u, axis=1) - 1)),
            max(np.max(abs(u - old - inc)), np.max(abs(r))),
            abs(energy[i + 1] - energy[i] + np.sum(j[:, None] * b * r)) / energy_scale,
            np.max(abs(j @ u - j @ old - j @ inc - j @ r)) / total,
            n_updates,
        )
        if (i + 1) % 20 == 0:
            guard("midpoint integration")
    metrics.update(integration_s=time.perf_counter() - start,
                   linear_iterations=int(method.linear_iterations),
                   dipole_calls=int(film._dipole.real_calls),
                   max_newton_updates=int(diagnostics[:, 4].max()),
                   initial_excess_J=float(energy[0]), final_excess_J=float(energy[-1]))
    for col, key in enumerate(("unit", "newton", "energy_identity", "moment_identity")):
        _check(metrics, gate, key, diagnostics[:, col].max())
    _check(metrics, gate, "linear_solve", method.linear_max)
    _check(metrics, gate, "energy_balance", np.max(abs(energy / energy[0] - 1)))
    _check(metrics, gate, "raw_conservation", np.max(abs(energy / energy[0] - 1)))

    guard("sampled strip output")
    radius = plan["probe_halfwidth_nm"]
    center = plan["source"]["centres_nm"][side]
    weights = np.asarray(wave.P[abs(wave.common_nm[:, 0] - center) <= radius].mean(axis=0)).ravel()
    np.testing.assert_allclose(weights.sum(), 1., rtol=1e-13)
    source = (offsets[:, :, 0] + 1j * offsets[:, :, 2]) @ weights
    xz = profiles[:, :, 0] + 1j * profiles[:, :, 1]
    ports = np.asarray(plan["ports_nm"])
    signals = np.column_stack(
        [xz[:, abs(wave.common_x_nm - p) <= radius].mean(axis=1) for p in ports])
    arrays = dict(q=q, J=j, nodes_nm=wave.nm, offsets=offsets, excess_J=energy,
                  diagnostics=diagnostics, ports_nm=ports, signals=signals,
                  x_probe_nm=wave.common_x_nm, height_average_xz=profiles, times_ps=times,
                  tangent_seed=tangent, initial_field=wave.P @ tangent,
                  initial_cartesian=wave.P @ offsets[0], source_signal=source,
                  source_weights=weights, dt_ps=dt, aux_nm=spec["aux_nm"], source_nm=center)
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise FloatingPointError("Nonfinite strip record")
    with target.open("xb") as stream:
        np.savez(stream, **arrays)
    return metrics


def _clock_record(np, path, plan, spec, mesh, side, duration, dt):
    """Validate the native sampled state and clock before rebuilding the CPU form."""
    n = _STATES[mesh]
    times = np.arange(round(duration / plan["sample_ps"]) + 1) * plan["sample_ps"]
    with np.load(path, allow_pickle=False) as raw:
        if (raw["dt_ps"].item() != dt or raw["aux_nm"].item() != spec["aux_nm"] or
                raw["source_nm"].item() != plan["source"]["centres_nm"][side] or
                raw["excess_J"].shape != (round(duration / dt) + 1,)):
            raise ValueError("Trajectory step, auxiliary pitch, direction or record length differs")
        np.testing.assert_array_equal(raw["times_ps"], times)
        records = {k: raw[k] for k in ("nodes_nm", "q", "J", "offsets")}
    shapes = {"nodes_nm": (n, 2), "q": (n, 3), "J": (n,), "offsets": (len(times), n, 3)}
    for key, value in records.items():
        if value.shape != shapes[key] or value.dtype != np.float64 or not np.isfinite(value).all():
            raise ValueError(f"Unexpected {key} in {path}")
    if (not np.all(records["J"] > 0) or
            np.max(abs(np.linalg.norm(records["q"], axis=1) - 1.)) > 1e-12):
        raise ValueError("Invalid moment weights or equilibrium state")
    return records


def compare_h(coarse_npz_path: Path, fine_npz_path: Path, case: dict, inputs: Path,
              guard=None) -> float:
    """Return the relative tangent-energy RMS for an adjacent pair (Eq. S35).

    The case names the finer step. This is a CPU evaluation on the saved native
    equilibrium. The extension namespace needs the MuMax+ binding, but this
    function never creates a world, solves equilibrium or advances a state.
    Both records must have been generated using run() above.
    """
    plan, spec, mesh, side, duration, dt = _read_case(case, inputs)
    _read_case(dict(case, dt_ps=2 * dt), inputs)
    if guard is None:
        guard = lambda stage: None
    guard("CPU time comparison")
    import numpy as np
    from mumaxplus.experimental.common_q3._reference.backend_demag_v1 import FFTNewell2D, MU0
    from mumaxplus.experimental.common_q3._reference.dmi_core import assemble_dmi
    from mumaxplus.experimental.common_q3.strip import build_model

    coarse = _clock_record(np, coarse_npz_path, plan, spec, mesh, side, duration, 2 * dt)
    fine = _clock_record(np, fine_npz_path, plan, spec, mesh, side, duration, dt)
    for key in ("nodes_nm", "q", "J"):
        np.testing.assert_array_equal(coarse[key], fine[key])
    np.testing.assert_array_equal(coarse["offsets"][0], fine["offsets"][0])
    model = build_model(plan, spec)
    q, j = fine["q"], fine["J"]
    np.testing.assert_array_equal(model.nodes_m * 1e9, fine["nodes_nm"])
    np.testing.assert_array_equal(model.J_Am2, j)
    p, geometry = model.cell_average_matrix(spec["aux_nm"], return_metadata=True)
    kernel_name = "kernel-a05.npy" if side == "forward" else "kernel-a025.npy"
    kernel = np.load(_input(inputs, kernel_name), allow_pickle=False)
    if kernel.shape != (4, *geometry["shape_yx"]):
        raise ValueError("Archived Newell kernel does not match the auxiliary mesh")
    dipole = FFTNewell2D(kernel)
    coefficient = MU0 * model.Ms_A_per_m**2 * geometry["cuboid_volume_m3"]
    sx, sy = assemble_dmi(model, plan["D_J_per_m2"])
    exchange = 2 * model.K_J
    # The bias enters the radial correction even though its Euclidean
    # second derivative vanishes. All vectors below are in laboratory axes.
    grad = exchange @ q + coefficient * (p.T @ dipole.apply(p @ q))
    grad[:, 0] += sx @ q[:, 2]
    grad[:, 1] += sy @ q[:, 2] - j * plan["bias_y_T"]
    grad[:, 2] += sx.T @ q[:, 0] + sy.T @ q[:, 1]
    normal = -np.sum(q * grad, axis=1) / j
    first = np.array([1., 0., 0.]) - q[:, :1] * q
    first /= np.linalg.norm(first, axis=1)[:, None]
    second = np.cross(q, first)
    scale = np.sqrt(j)

    def tangent(offsets):
        weighted = offsets * scale[None, :, None]
        return np.hstack([np.einsum("tij,ij->ti", weighted, axis) for axis in (first, second)])

    def quadratic(z):
        a, b = z.reshape(2, len(j))
        v = (first * a[:, None] + second * b[:, None]) / scale[:, None]
        aux = p @ v
        ex = np.sum(v * (exchange @ v))
        dmi = 2 * (v[:, 0] @ (sx @ v[:, 2]) + v[:, 1] @ (sy @ v[:, 2]))
        demag = coefficient * np.sum(aux * dipole.apply(aux))
        return float(ex + dmi + demag + normal @ (a * a + b * b))

    errors, norms = [], []
    for f, c in zip(tangent(fine["offsets"]), tangent(coarse["offsets"]), strict=True):
        errors.append(quadratic(f - c))
        norms.append(quadratic(f))
        guard("CPU quadratic forms")
    if not np.isfinite([errors, norms]).all() or min(errors) < 0 or min(norms) <= 0:
        raise ArithmeticError("Invalid tangent quadratic forms")
    return math.sqrt(math.fsum(errors) / math.fsum(norms))
