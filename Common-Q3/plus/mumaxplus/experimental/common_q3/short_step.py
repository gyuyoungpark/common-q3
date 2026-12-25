"""Opt-in midpoint solver for short steps with small preconditioned remainder."""
import numpy as np

from .midpoint import Q3Midpoint


class ShortStepMidpoint(Q3Midpoint):
    """Keep the nonlinear equation, change the linear correction solver.

    For sufficiently small time steps the factored local Jacobian is close
    to the complete Jacobian. Perform stationary residual corrections with
    that factorization. Accept only on the unpreconditioned residual of the
    complete system including the dipole term. Failure raises immediately
    without changing the time step or switching solvers.
    """

    def _correction(self, mid, field, residual):
        rhs = -residual.T.ravel()
        norm = np.linalg.norm(rhs)
        defect = rhs.copy()
        delta = np.zeros_like(rhs)
        for _ in range(12):
            delta += self.factor @ defect
            v = delta.reshape(3, self.size).T
            change = self.derivative(mid, field, v)
            defect = rhs - (delta - .5 * change.T.ravel())
            relative = float(np.linalg.norm(defect) / norm)
            self.linear_iterations += 1
            if not np.isfinite(relative):
                break
            if relative <= 1e-11:
                self.linear_max = max(self.linear_max, relative)
                return v
        raise FloatingPointError(f"Preconditioned iteration failed: {relative}")
