"""Fixed-step, three-component implicit midpoint for a static quadratic Q3 energy."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, gmres, splu

from .film import Q3Film


def _cross_matrix(s):
    """Sparse v -> s cross v, with blocked xyz components."""
    x, y, z = (sparse.diags(column) for column in s.T)
    return sparse.bmat([[None, -z, y], [z, None, -x], [-y, x, None]], format="csr")


class Q3Midpoint:
    """Midpoint for the explicit Landau-Lifshitz form of Gilbert dynamics.

    All residuals and Jacobian products use the full nonlocal field. The
    local part of the initial Jacobian supplies a reusable preconditioner.
    The step returns a fresh state. There is no spin renormalization.
    The midpoint itself can lie inside the unit sphere. A Q3Film supplies
    a fixed laboratory-frame loading, exchange, DMI and nonlocal dipoles.
    """

    def __init__(self, film, initial, *, gamma_rad_s_T, alpha, dt_ps):
        if not isinstance(film, Q3Film):
            raise TypeError("Expected a laboratory-frame Q3Film")
        for x in (gamma_rad_s_T, alpha, dt_ps):
            if np.ndim(x) or np.asarray(x).dtype.kind not in "fiu":
                raise TypeError("Integration parameters must be real scalars")
        self.film = film
        self.gamma = float(gamma_rad_s_T)
        self.alpha = float(alpha)
        self.dt = float(dt_ps) * 1e-12
        if (not np.isfinite([self.gamma, self.alpha, self.dt]).all()
                or self.gamma <= 0 or self.alpha < 0 or self.dt <= 0):
            raise ValueError("Require positive gamma, positive step and nonnegative damping")
        self.J = film.nodal_moment_Am2
        if not np.isfinite(self.J).all() or np.any(self.J <= 0):
            raise ValueError("All integrated moments must be positive and finite")
        self.size = len(self.J)
        initial = self._state(initial)
        if np.max(abs(np.linalg.norm(initial, axis=1) - 1)) > 1e-12:
            raise ValueError("Initial spins must have unit length")
        self.scale = -self.gamma * self.dt / (1 + self.alpha**2)
        _, field = film.energy_and_field(initial)
        self.reference = initial.copy()
        self.reference_field = field
        self.reference_torque = np.cross(initial, field)
        self.factor = self._preconditioner(initial, field)
        self.linear_max = 0.
        self.linear_iterations = 0

    def _state(self, value):
        x = np.asarray(value)
        if (x.shape != (self.size, 3) or x.dtype != np.float64
                or not np.isfinite(x).all()):
            raise ValueError("Expected a finite float64 (N, 3) spin array")
        return x

    def _preconditioner(self, spins, field):
        K = self.film._exchange
        dx, dy = self.film._dmi
        local = sparse.bmat([[K, None, dx], [None, K, dy], [dx.T, dy.T, K]], format="csr")
        db = sparse.diags(-1 / np.tile(self.J, 3)) @ local
        cross = _cross_matrix(spins)
        dc = cross @ db - _cross_matrix(field)
        jac = dc + self.alpha * (cross @ dc - _cross_matrix(np.cross(spins, field)))
        system = sparse.eye(3*self.size, format="csc") - (.5*self.scale)*jac
        lu = splu(system.tocsc())
        return LinearOperator(system.shape, matvec=lu.solve, dtype=np.float64)

    def increment(self, spins, field):
        c = np.cross(spins, field)
        return self.scale * (c + self.alpha * np.cross(spins, c))

    def derivative(self, spins, field, v):
        """Directional derivative of dt times the off-sphere Gilbert RHS."""
        db = -self.film._gradient(v) / self.J[:, None]
        c = np.cross(spins, field)
        dc = np.cross(v, field) + np.cross(spins, db)
        return self.scale * (dc + self.alpha * (np.cross(v, c) + np.cross(spins, dc)))

    def _correction(self, mid, field, residual):
        def product(v):
            d = self.derivative(mid, field, v.reshape(3, self.size).T)
            return v - .5*d.T.ravel()

        op = LinearOperator(self.factor.shape, matvec=product, dtype=np.float64)
        rhs = -residual.T.ravel()
        history = []
        delta, info = gmres(op, rhs, M=self.factor, rtol=1e-11, atol=0.,
                            restart=30, maxiter=10, callback=history.append,
                            callback_type="pr_norm")
        relative = float(np.linalg.norm(op @ delta - rhs) / np.linalg.norm(rhs))
        if info or not np.isfinite(relative) or relative > 1e-10:
            raise FloatingPointError(f"Newton linear solve failed: {info}, {relative}")
        self.linear_max = max(self.linear_max, relative)
        self.linear_iterations += len(history)
        return delta.reshape(3, self.size).T

    def field_change(self, offset):
        return -self.film._gradient(offset) / self.J[:, None]

    def excess_J(self, offset):
        """Exact quadratic expansion E(reference + offset) - E(reference)."""
        offset = self._state(offset)
        average = self.reference_field + .5*self.field_change(offset)
        return -float(np.sum(self.J[:, None] * offset * average))

    def _offset_rhs(self, offset):
        db = self.field_change(offset)
        b = self.reference_field + db
        torque = self.reference_torque + np.cross(self.reference, db) + np.cross(offset, b)
        return self.scale*(torque + self.alpha*np.cross(self.reference+offset, torque)), b

    def advance_offset(self, previous):
        """Advance the complete three-component displacement from a fixed reference.

        Keeping small displacements separately preserves longitudinal increments
        when excitation energies are many orders below the total field energy.
        """
        previous = self._state(previous)
        if np.max(abs(np.linalg.norm(self.reference + previous, axis=1) - 1)) > 1e-12:
            raise ValueError("Offset does not correspond to unit spins")
        change, _ = self._offset_rhs(previous)
        for updates in range(21):
            state = previous + change
            mid_offset = .5*(state + previous)
            mid = self.reference + mid_offset
            increment, field = self._offset_rhs(mid_offset)
            defect = change - increment
            residual = state - previous - increment
            error = float(np.max(abs(residual)))
            solve_tol = max(2e-19, 8*np.finfo(float).eps*np.max(abs(state)))
            if np.isfinite(error) and error <= 1e-13 and np.max(abs(defect)) <= solve_tol:
                if np.max(abs(np.linalg.norm(self.reference + state, axis=1) - 1)) > 1e-12:
                    raise FloatingPointError("Endpoint length check failed")
                return state, field, residual, updates
            if not np.isfinite(error) or updates == 20:
                break
            change += self._correction(mid, field, defect)
        raise FloatingPointError(f"Midpoint failed after {updates} Newton updates: {error}")

    def advance(self, previous):
        """Return full spins, midpoint field (T), internal defect and Newton count.

        The defect is computed before the final floating-point addition of
        the reference. For small signals keep offsets with advance_offset.
        """
        state, field, residual, updates = self.advance_offset(self._state(previous)-self.reference)
        return self.reference+state, field, residual, updates
