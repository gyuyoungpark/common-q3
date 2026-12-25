"""Common Q3 interfacial DMI on the existing constrained magnetic space."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg, gmres, splu
from .independent_fe.assembly import Q3Model
from .independent_fe.basis import tensor_quadrature, unit_basis
from .independent_fe.mesh import uniform_mesh, refine_marked
from .independent_fe.loads import assemble_source, assemble_source_independent
from .backend_demag_v1 import AdjointDemag2D, MU0


def make_model(bounds_nm, macro_nm, patch_halfwidth_nm=None, *, plan):
    mesh = uniform_mesh(bounds_nm, macro_nm)
    if patch_halfwidth_nm is not None:
        radius = patch_halfwidth_nm
        marked = []
        for cell in mesh.cells:
            xmin, xmax, ymin, ymax = mesh.cell_bounds_nm(cell)
            if max(abs(xmin), abs(xmax), abs(ymin), abs(ymax)) <= radius:
                marked.append(cell.key)
        if not marked:
            raise ValueError("Fine patch did not mark any physical elements")
        mesh = refine_marked(mesh, marked, min_macro_nm=1).mesh
    material = {"A_J_per_m": plan["A_J_per_m"], "Ms_A_per_m": plan["Ms_A_per_m"],
                "thickness_m": plan["thickness_nm"] * 1e-9}
    return Q3Model(mesh, material)


def assemble_dmi(model, signed_D_J_per_m2):
    """Return skew spatial matrices for E_D = m_x^T S_x m_z + m_y^T S_y m_z."""
    D = float(signed_D_J_per_m2)
    if not np.isfinite(D):
        raise ValueError("Finite signed D required")
    count = len(model.J_Am2)
    if D == 0:
        return (sparse.csr_matrix((count, count)),) * 2
    shape_values, derivatives, weights, _ = tensor_quadrature(order=4)
    quadrature = np.einsum("qi,qja,q->aij", shape_values, derivatives, weights)
    conn = model.elements_all
    heights = model.element_bounds_m[:, 3] - model.element_bounds_m[:, 2]
    widths = model.element_bounds_m[:, 1] - model.element_bounds_m[:, 0]
    row = np.repeat(conn, 16, axis=1).ravel()
    col = np.tile(conn, (1, 16)).ravel()
    full_count = model.C.shape[0]
    matrices = []
    for k, length in enumerate((heights, widths)):
        skew_local = quadrature[k] - quadrature[k].T
        v = D * model.thickness_m * length[:, None, None] * skew_local
        assembled = sparse.coo_matrix((v.ravel(), (row, col)), shape=(full_count, full_count)).tocsr()
        matrices.append((model.C.T @ assembled @ model.C).tocsr())
    return tuple(matrices)


def dmi_action(spin, sx, sy):
    return np.column_stack((sx @ spin[:, 2], sy @ spin[:, 2],
                            sx.T @ spin[:, 0] + sy.T @ spin[:, 1]))


def face_witness(model, matrices, D):
    """Independent strong derivative and integration of element faces."""
    xy = model.nodes_m
    x0, y0 = model.bounds_nm[:, 0] * 1e-9
    side = (model.bounds_nm[0, 1] - model.bounds_nm[0, 0]) * 1e-9
    u, v = ((xy - np.array([x0, y0])) / side).T
    nodal = np.column_stack((u, v, 1 + u + 2 * v))
    full = model.C @ nodal
    physical = np.zeros_like(full)
    interface = np.zeros_like(full)
    q, w = np.polynomial.legendre.leggauss(5)
    q, w = (q + 1) / 2, w / 2
    bas, _ = unit_basis(q)
    left, _ = unit_basis(np.array([0.]))
    right, _ = unit_basis(np.array([1.]))
    body = model.mesh.bounds_nm
    n, _, W, _ = tensor_quadrature(order=5)
    volume_weights = n.T @ W
    bulk = np.zeros_like(full)
    for e, b in enumerate(model.element_bounds_nm):
        ids = model.elements_all[e]
        dx, dy = (b[1] - b[0]) * 1e-9, (b[3] - b[2]) * 1e-9
        coeff = D * model.thickness_m
        # With m=(u,v,1+u+2v), div m_parallel=2/side.
        np.add.at(bulk, ids, 2 * coeff * dx * dy / side *
                  volume_weights[:, None] * np.array([1., 2., -2.]))
        for axis, direction, end, length, basis_face in (
                (0, -1, 0, dy, np.einsum("qi,j->qij", bas, left[0])),
                (0,  1, 1, dy, np.einsum("qi,j->qij", bas, right[0])),
                (1, -1, 2, dx, np.einsum("i,qj->qij", left[0], bas)),
                (1,  1, 3, dx, np.einsum("i,qj->qij", right[0], bas))):
            f = basis_face.reshape(len(q), 16)
            values = f @ full[ids]
            traction = np.zeros_like(values)
            traction[:, axis] = -direction * values[:, 2]
            traction[:, 2] = direction * values[:, axis]
            dest = physical if b[end] == body[end] else interface
            np.add.at(dest, ids, coeff * length * f.T @ (w[:, None] * traction))
    g = dmi_action(nodal, *matrices)
    expected_g = model.C.T @ (bulk + physical + interface)
    scale = abs(D) * side * model.thickness_m
    expected_energy = -3.5 * D * side * model.thickness_m
    differential = np.sum(g * np.array([1., 2., 3.]))
    return {"affine_energy_relative": float(abs(.5 * np.sum(nodal * g) - expected_energy) / abs(expected_energy)),
            "affine_variation_relative": float(abs(differential + D * side * model.thickness_m) / scale),
            "strong_weak_gradient_relative": float(np.linalg.norm(g - expected_g) / np.linalg.norm(g)),
            "assembled_internal_trace_relative": float(np.linalg.norm(model.C.T @ interface) / scale),
            "physical_trace_norm_J": float(np.linalg.norm(model.C.T @ physical)),
            "hanging_nodes": len(model.dependent_node_indices)}


class Film:
    def __init__(self, model, kernel, aux_nm, D, plan, *, native_demag=None):
        self.model = model
        self.D = float(D)
        self.plan = plan
        self.n = len(model.J_Am2)
        self.sqrtJ = np.sqrt(model.J_Am2)
        self.dmi = assemble_dmi(model, self.D)
        self.K = (2 * model.K_J).tocsr()
        proj, geom = model.cell_average_matrix(aux_nm, return_metadata=True)
        if native_demag is None:
            self.demag = AdjointDemag2D(proj, geom, kernel, model.Ms_A_per_m)
            diag = self.demag.kernel.circulant_symbol_indicators()
        else:
            if kernel is not None:
                raise ValueError("The native FFT constructs its own dipole kernel")
            self.demag = native_demag(proj, geom, model.Ms_A_per_m)
            diag = self.demag.symbol_diagnostics()
        self.zeeman = np.zeros((self.n, 3))
        self.zeeman[:, 2] = -plan["finite_bias_T"] * model.J_Am2
        whiten = sparse.diags(1 / self.sqrtJ)
        self.exchange_white = (whiten @ self.K @ whiten).tocsr()
        mass = whiten @ model.mass_consistent_Am2 @ whiten
        self.mass_upper = float(np.max(np.asarray(abs(mass).sum(axis=1)).ravel()))
        self.dipole_floor = MU0 * model.Ms_A_per_m * min(0, diag["minimum_real_full_symbol"]
                                                          - diag["maximum_raw_symbol_imaginary_row_sum"])
        self.symmetry_diagnostic = diag
        self.dmi_floor = -(D ** 2) / (model.A_J_per_m * model.Ms_A_per_m)

    def action(self, values):
        return self.K @ values + dmi_action(values, *self.dmi) + self.demag.full_static_action(values)

    def tangent(self, m, gradient):
        along_x = np.array([1., 0., 0.]) - m[:, :1] * m
        e1 = along_x / np.linalg.norm(along_x, axis=1)[:, None]
        e2 = np.cross(m, e1)
        normal = -np.sum(m * gradient, axis=1) / self.model.J_Am2
        diagonal = np.tile(normal, 2)

        def lift(z):
            return (e1 * z[:self.n, None] + e2 * z[self.n:, None]) / self.sqrtJ[:, None]

        def pull(cartesian):
            return np.r_[np.sum(cartesian * e1, axis=1), np.sum(cartesian * e2, axis=1)] / np.tile(self.sqrtJ, 2)

        def hess(z):
            return pull(self.action(lift(z))) + diagonal * z

        lower = float(np.min(normal) + self.mass_upper * (self.dipole_floor + self.dmi_floor))
        return lift, pull, hess, normal, lower

    def equilibrium(self):
        m = np.tile([0., 0., 1.], (self.n, 1))
        history = []
        initial_scale = self.plan["gates"]["own_equilibrium_torque_T"]
        for _ in range(18):
            gradient = self.action(m) + self.zeeman
            torque = np.cross(m, gradient / self.model.J_Am2[:, None])
            maximum = float(np.max(np.linalg.norm(torque, axis=1)))
            history.append(maximum)
            lift, pull, hess, normal, lower = self.tangent(m, gradient)
            if lower <= 0.0:
                raise FloatingPointError("High-field tangent lower witness was nonpositive")
            if maximum <= initial_scale:
                return m, gradient, history, lower
            factor = splu((self.exchange_white + sparse.diags(normal)).tocsc())
            op = LinearOperator((2 * self.n, 2 * self.n), matvec=hess, dtype=np.float64)
            pc = LinearOperator(op.shape, matvec=lambda z: np.r_[
                factor.solve(z[:self.n]), factor.solve(z[self.n:])], dtype=np.float64)
            step, status = cg(op, -pull(gradient), M=pc, rtol=1e-10, maxiter=180)
            if status:
                raise FloatingPointError(f"Equilibrium Newton direction CG info={status}")
            direction = lift(step)
            for backtrack in range(12):
                trial = m + 0.5 ** backtrack * direction
                trial /= np.linalg.norm(trial, axis=1)[:, None]
                delta = trial - m
                predicted = np.sum(gradient * delta) + .5 * np.sum(delta * self.action(delta))
                if predicted < 0:
                    m = trial
                    break
            else:
                raise FloatingPointError("Equilibrium Newton line search did not decrease energy")
        raise FloatingPointError(f"Equilibrium torque did not converge: {history}")

    def response(self, m, gradient):
        omega = 2 * np.pi * self.plan["frequency_GHz"] * 1e9
        w = omega / self.plan["gamma_rad_s_T"]
        alpha = self.plan["alpha"]
        B0 = self.plan["drive_T"]
        source = assemble_source(self.model, 16)
        comparison = assemble_source_independent(self.model, 20)
        err = max(float(np.max(abs(source[k] - comparison[k])) / np.max(abs(comparison[k])))
                  for k in ("ell_Am2", "central_weights"))
        err = max(err, abs(source["G_volume_m3"] / comparison["G_volume_m3"] - 1))
        if err > self.plan["gates"]["source_controls"]:
            raise FloatingPointError(f"Independent drive quadrature mismatch: {err}")
        lift, pull, hess, normal, _ = self.tangent(m, gradient)
        n = self.n
        shifted = self.exchange_white + sparse.diags(normal + MU0 * self.model.Ms_A_per_m / 4.)
        I = sparse.eye(n, format="csc")
        factors = [splu((shifted + (sign * w - 1j * alpha * w) * I).tocsc())
                   for sign in (1, -1)]

        def operator(z):
            return hess(z) - 1j * w * np.r_[-z[n:], z[:n]] - 1j * alpha * w * z

        def precondition(z):
            plus = factors[0].solve(z[:n] + 1j * z[n:])
            minus = factors[1].solve(z[:n] - 1j * z[n:])
            return np.r_[(plus + minus) / 2, (plus - minus) / (2j)]

        size = 2 * n
        A = LinearOperator((size, size), matvec=operator, dtype=np.complex128)
        P = LinearOperator(A.shape, matvec=precondition, dtype=np.complex128)
        load = np.zeros((n, 3))
        load[:, 0] = B0 * source["ell_Am2"]
        rhs = pull(load)
        rtol = self.plan["gates"]["harmonic_gmres_rtol"]
        iteration = []
        z, info = gmres(A, rhs, M=P, rtol=rtol, restart=60, maxiter=12,
                        callback=iteration.append, callback_type="pr_norm")
        absolute_residual = np.linalg.norm(A @ z - rhs)
        residual = float(absolute_residual / np.linalg.norm(rhs))
        if info or residual > rtol:
            raise FloatingPointError(f"Nonzero-D true returned GMRES residual {residual}; info {info}")
        u = lift(z)
        chi = source["central_weights"] @ u[:, :2] / B0
        work = float(omega / 2 * np.imag(np.sum(load * u)))
        loss = float(alpha * w * omega / 2 * np.linalg.norm(z) ** 2)
        load[:, 0] = B0 * comparison["ell_Am2"]
        alt = pull(load)
        # Dissipative shift gives inverse 2-norm <=1/(alpha*w) in whitened coordinates.
        account = ((absolute_residual + np.linalg.norm(alt - rhs)) / (alpha * w)
                   * np.linalg.norm(comparison["central_weights"] / self.sqrtJ) / B0
                   + np.linalg.norm((comparison["central_weights"] - source["central_weights"]) @ u[:, :2]) / B0)
        return u, chi, {"true_relative_residual": residual, "iterations": len(iteration),
                        "source_quadrature_relative": err, "work_W": work, "Gilbert_loss_W": loss,
                        "power_closure_relative": abs(work / loss - 1.),
                        "max_transverse": float(np.max(np.linalg.norm(u, axis=1))),
                        "chi_residual_source_relative_indicator": float(account / np.linalg.norm(chi))}


