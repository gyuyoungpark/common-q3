"""Finite Q3 strip with the archived linearized LLG and Gauss-8 propagator."""

import copy
import time

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from ._reference.dmi_core import Film
from ._reference.independent_fe.assembly import Q3Model
from ._reference.independent_fe.mesh import uniform_mesh, refine_marked
from .gauss8_linear import HighGauss
from .native import MuMaxAuxiliaryDemag


def to_physical(s):
    """Proper rotation: local +z is laboratory +y."""
    return np.column_stack((s[:, 0], s[:, 2], -s[:, 1]))


def from_physical(s):
    return np.column_stack((s[:, 0], -s[:, 2], s[:, 1]))


def build_model(plan, case):
    mesh = uniform_mesh(plan["bounds_nm"], case["H_nm"])
    if "fine_left_of_nm" in case:
        fine_half = [c.key for c in mesh.cells
                     if mesh.cell_bounds_nm(c)[1] <= case["fine_left_of_nm"]]
        mesh = refine_marked(mesh, fine_half, min_macro_nm=2).mesh
    return Q3Model(mesh, {"A_J_per_m": plan["A_J_per_m"], "Ms_A_per_m": plan["Ms_A_per_m"],
                          "thickness_m": plan["thickness_nm"] * 1e-9})


class InPlaneFilm(Film):
    def action(self, local_values):
        return from_physical(super().action(to_physical(local_values)))


class Q3Strip:
    """In-plane Q3 equilibrium and J-weighted tangent dynamics in a finite strip.

    The default uses a private MuMax+ FFT for every equilibrium and Hessian
    operation. A supplied CPU kernel selects the original reference path.
    """

    def __init__(self, plan, case, *, reference_kernel=None):
        plan = copy.deepcopy(plan)
        native = MuMaxAuxiliaryDemag if reference_kernel is None else None
        self.source = None
        self.plan = plan
        self.model = build_model(plan, case)
        self.n = len(self.model.J_Am2)
        self.nm = self.model.nodes_m * 1e9
        self.gamma_ps = plan["gamma_rad_s_T"] * 1e-12
        self.film = InPlaneFilm(self.model, reference_kernel, case["aux_nm"], plan["D_J_per_m2"],
                                 {"finite_bias_T": plan["bias_y_T"],
                                  "gates": {"own_equilibrium_torque_T": plan["gate"]["torque_T"]}},
                                 native_demag=native)
        m, grad, torque, positive_floor = self.film.equilibrium()
        self.m = to_physical(m)
        self.torque_T = torque
        self.hess_lower_T = positive_floor
        sx, sy = self.film.dmi
        self.xyz = sparse.bmat([[self.film.K, None, sx], [None, self.film.K, sy],
                               [sx.T, sy.T, self.film.K]], format="csr")
        s1 = np.array([1., 0., 0.]) - m[:, :1] * m
        e1 = s1 / np.linalg.norm(s1, axis=1)[:, None]
        e2 = np.cross(m, e1)
        basis = [to_physical(e) / self.film.sqrtJ[:, None] for e in (e1, e2)]
        # Tangent coordinates are blocked, with both components in actual-J whitened units.
        self.tangent_map = sparse.bmat(
            [[sparse.diags(e[:, j]) for e in basis] for j in range(3)], format="csr")
        self.normal = -np.sum(m * grad, axis=1) / self.model.J_Am2
        self.local = (self.tangent_map.T @ self.xyz @ self.tangent_map +
                      sparse.diags(np.tile(self.normal, 2))).tocsr()
        self.sqrt_moment = self.film.sqrtJ
        self.mass_factor = splu(self.model.mass_consistent_Am2.tocsc())
        self.P, geom = self.model.cell_average_matrix(plan["output_cell_nm"], return_metadata=True)
        self.ny, self.nx = geom["shape_yx"]
        self.common_nm = geom["centers_m"] * 1e9
        self.common_x_nm = self.common_nm[:self.nx, 0]
        self.I = sparse.eye(self.n, format="csr")
        self.R = sparse.bmat([[None, -self.I], [self.I, None]], format="csr")

    def hess(self, z):
        field = self.cartesian(z)
        q = self.film.demag.full_static_action(field)
        return self.local @ z + self.tangent_map.T @ q.T.ravel()

    def cartesian(self, z):
        return (self.tangent_map @ z).reshape(3, self.n).T

    def alpha(self, terminated):
        if not terminated:
            return np.full(self.n, self.plan["main_alpha"])
        endpoint = self.plan["termination"]
        begin = endpoint["begin_abs_x_nm"]
        end = max(abs(np.asarray(self.plan["bounds_nm"][:2])))
        u = np.clip((abs(self.nm[:, 0]) - begin) / (end - begin), 0., 1.)
        return endpoint["max_alpha"] * np.sin(np.pi / 2 * u) ** 2


    def set_initial_field(self, source_nodes_nm, forward, reverse):
        """Bind the same physical laboratory-frame master to each trial space."""
        master = build_model(self.plan, self.plan["reference"])
        if not np.array_equal(source_nodes_nm, master.nodes_m*1e9):
            raise ValueError("Master coordinates do not match the registered H2 mesh")
        dataset = {}
        for name, field in (("forward", forward), ("reverse", reverse)):
            field = np.asarray(field)
            if (field.shape != (len(master.J_Am2), 3) or field.dtype != np.float64
                    or not np.isfinite(field).all()):
                raise ValueError("Expected a finite float64 H2 master of shape (N, 3)")
            dataset[name] = field.copy()
        _attach_master(self, master, dataset)

    def integrate(self, direction, dt_ps, duration_ps, *, guard, progress):
        """Run a lossless packet under the registered physical observation clock."""
        if direction not in ("forward", "reverse") or self.source is None:
            raise ValueError("Bind the master and select forward or reverse propagation")
        if not 0 < dt_ps <= self.plan["sample_ps"] <= duration_ps:
            raise ValueError("Invalid time increment or duration")
        if self.plan["main_alpha"] != 0:
            raise ValueError("This packet protocol requires zero Gilbert damping")
        result = _trajectory(self, self.plan, direction, dt_ps, False, guard, progress,
                             duration=duration_ps)
        result["initial_field"] = self.P @ self.cartesian(result["z"][0])
        return result

    def centered_probe(self, z):
        observation = (self.P @ self.cartesian(z)).reshape(self.ny, self.nx, 3)
        height_average = observation.mean(axis=0)
        return height_average[:, 0] + 1j * height_average[:, 2], observation

    def hdiff(self, reference, candidate):
        numerator = denominator = 0.
        for one, two in zip(reference, candidate, strict=True):
            delta = one - two
            numerator += np.dot(delta, self.hess(delta))
            denominator += np.dot(one, self.hess(one))
        return float(np.sqrt(numerator / denominator))


def _attach_master(wave, master_model, dataset):
    """Preserve one physical field over every nested Q3 trial space."""
    same_space = np.array_equal(master_model.nodes_m, wave.model.nodes_m)
    candidate_finer = len(master_model.J_Am2) < wave.n
    if candidate_finer:
        intermediate = master_model.space.evaluate_matrix(wave.model.nodes_m)
    elif not same_space:
        intermediate = wave.model.space.evaluate_matrix(master_model.nodes_m)

    def transfer(direction):
        raw = dataset[direction]
        if same_space:
            lab = raw
        elif candidate_finer:
            lab = intermediate @ raw
        else:
            force = intermediate.T @ (master_model.mass_consistent_Am2 @ raw)
            lab = wave.mass_factor.solve(force)
        z = wave.tangent_map.T @ (wave.model.J_Am2[:, None] * lab).T.ravel()
        absolute = float(np.max(np.linalg.norm(wave.cartesian(z), axis=1)))
        return z, {"initial_projected_peak": absolute, "single_filtered_master": True,
                   "nested_Q3_exact_L2_rhs": True}

    wave.source = transfer



def _trajectory(wave, plan, direction, dt, termination, guard, progress, *, duration=None):
    begin = time.perf_counter()
    z, source = wave.source(direction)
    sign = 1 if direction == "forward" else -1
    cuts = np.array([48., 56.])
    cut_mask = np.array([sign * wave.nm[:, 0] <= -p + 1e-10 for p in cuts], dtype=float)
    cut_mask = np.tile(cut_mask, (1, 2))
    outer_mask = np.tile((sign * wave.nm[:, 0] < -112.).astype(float), 2)
    probe_indices = [abs(wave.common_x_nm - x) <= plan["probe_halfwidth_nm"] for x in plan["ports_nm"]]
    total = plan["duration_ps"] if duration is None else duration
    ns = round(total / dt)
    stride = round(plan["sample_ps"] / dt)
    if (abs(ns*dt-total) > 1e-12 or abs(stride*dt-plan["sample_ps"]) > 1e-12
            or ns % stride):
        raise ValueError("Time and sampling clocks must be integer related")
    count = ns // stride + 1
    track = np.empty((count, 2*wave.n))
    E = np.empty(count)
    diss = np.empty(count)
    cut_E = np.empty((count, len(cuts)))
    cut_diss = np.empty_like(cut_E)
    outer = np.empty(count)
    centroid = np.empty(count)
    port_signal = np.empty((count, len(probe_indices)), dtype=complex)
    field = np.empty((count, wave.nx, 2))
    heat = np.zeros(2 * wave.n)
    compute = HighGauss(wave, dt, termination)
    for i in range(ns + 1):
        if i % stride == 0:
            j = i // stride
            track[j] = z
            e = .5 * z * wave.hess(z)
            E[j], diss[j] = np.sum(e), np.sum(heat)
            cut_E[j], cut_diss[j] = cut_mask @ e, cut_mask @ heat
            outer[j] = outer_mask @ e
            q, physical = wave.centered_probe(z)
            for v, where in enumerate(probe_indices):
                port_signal[j, v] = np.mean(q[where])
            field[j] = np.stack((q.real, q.imag), axis=-1)
            intensity = np.sum(physical**2, axis=(0, 2))
            centroid[j] = (wave.common_x_nm @ intensity) / np.sum(intensity)
        if i == ns:
            break
        z, loss_increment = compute.update(z)
        if loss_increment is not None:
            heat += loss_increment
        if (i+1) % 40 == 0:
            progress({"step": i+1, "total_steps": ns, "elapsed_s": time.perf_counter() - begin})
        if i % 10 == 0:
            guard("actual time integration")
    balance = float(np.max(abs(E + diss - E[0])) / E[0])
    if not E[0] > 0 or not np.isfinite(balance) or balance > plan["gate"]["energy_relative"]:
        raise FloatingPointError(f"Source energy or Gauss energy balance failed: {balance}")
    return {"times_ps": np.arange(count)*plan["sample_ps"],
            "z": track, "signed_direction": sign, "energy_J": E,
            "dissipation_J": diss, "regional_energy_J": cut_E, "regional_dissipation_J": cut_diss,
            "upstream_outer_energy_J": outer, "cut_distances_nm": cuts, "ports_nm": np.asarray(plan["ports_nm"]),
            "signals": port_signal, "height_average_xz": field, "initial_centroid_nm": float(centroid[0]),
            "centroid_nm": centroid, "elapsed_seconds": time.perf_counter() - begin,
            "resources": guard.metadata(), "source": source, "integrator": {
                "relative_true_residual_max": compute.maximum_residual,
                "mean_iterations": compute.iterations / ns, "max_iterations": compute.max_iters_step,
                "relative_energy_plus_Gilbert_loss_error": balance, "dt_ps": dt, "actual_steps": ns}}
