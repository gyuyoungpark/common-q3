"""Shared exchange, interfacial DMI and dipole energy for Q3 nodal spins."""

import numpy as np

from ._reference.backend_demag_v1 import AdjointDemag2D
from ._reference.dmi_core import assemble_dmi, dmi_action, make_model
from ._reference.independent_fe.assembly import Q3Model
from .native import MuMaxAuxiliaryDemag


def _real_array(value, shape, label):
    value = np.asarray(value)
    if value.shape != shape or value.dtype.kind not in "fiu":
        raise ValueError(f"{label} must be a real array of shape {shape}")
    value = value.astype(np.float64, copy=False)
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{label} must be finite")
    return value


class Q3Film:
    """One common energy on independent Q3 spins, including hanging constraints.

    The default backend requires the archived dimensionless Newell kernel
    octant (xx, yy, zz, xy), with y-outer/x-fast order. Native MuMax+ FFT is
    an experimental backend selected explicitly. Its numerical parity has
    a separate validation scope. The texture has one layer through thickness.
    The caller must supply a reference octant for the declared auxiliary
    cuboid dimensions. Array shape alone cannot authenticate the geometry.
    """

    def __init__(self, model, aux_nm, *, D_J_per_m2=0.0, bias_T=(0., 0., 0.),
                 kernel_octant=None, backend="reference"):
        if not isinstance(model, Q3Model):
            raise TypeError("model must be the bundled constrained Q3Model")
        if backend not in ("reference", "mumax-fft"):
            raise ValueError("backend must be 'reference' or 'mumax-fft'")
        if (backend == "reference") != (kernel_octant is not None):
            raise ValueError("Supply kernel_octant exactly for the reference backend")
        self._model = model
        self._shape = (len(model.J_Am2), 3)
        self._exchange = 2.0 * model.K_J
        self._dmi = assemble_dmi(model, D_J_per_m2)
        self._bias = model.field_load_J(_real_array(bias_T, (3,), "bias_T"))
        projection, geometry = model.cell_average_matrix(aux_nm, return_metadata=True)
        if backend == "reference":
            self._dipole = AdjointDemag2D(
                projection, geometry, kernel_octant, model.Ms_A_per_m,
            )
        else:
            self._dipole = MuMaxAuxiliaryDemag(projection, geometry, model.Ms_A_per_m)

    @classmethod
    def from_rectangle(cls, bounds_nm, macro_nm, *, aux_nm, thickness_nm,
                       Ms_A_per_m, A_J_per_m, patch_halfwidth_nm=None, **energy):
        """Build the validated Q3 geometry with an optional centered refinement.

        Give bounds in (xmin, xmax, ymin, ymax) order. An element is marked
        when it lies entirely inside the requested central square.
        """
        model = make_model(
            bounds_nm, macro_nm, patch_halfwidth_nm,
            plan={"thickness_nm": thickness_nm, "Ms_A_per_m": Ms_A_per_m,
                  "A_J_per_m": A_J_per_m},
        )
        return cls(model, aux_nm, **energy)

    @property
    def nodal_moment_Am2(self):
        """Integrated positive weights of the independent magnetic states."""
        return self._model.J_Am2.copy()

    @property
    def nodes_m(self):
        """Coordinates in independent-state order."""
        return self._model.nodes_m.copy()

    def represented_moment_Am2(self, spins):
        return self._model.J_Am2 @ _real_array(spins, self._shape, "spins")

    def _gradient(self, spins):
        """Energy derivative before the linear applied-field term, in joules."""
        return (self._exchange @ spins + dmi_action(spins, *self._dmi)
                + self._dipole.full_static_action(spins))

    def energy_and_field(self, spins):
        """Return total energy in joules and the nodal effective field in tesla."""
        spins = _real_array(spins, self._shape, "spins")
        internal = self._gradient(spins)
        energy = float(np.sum(spins * (0.5 * internal - self._bias)))
        field = (self._bias - internal) / self._model.J_Am2[:, None]
        return energy, field

    def llg_rhs(self, spins, *, gamma_rad_s_T, alpha=0.0):
        """Return the constrained-nodal Gilbert RHS in inverse seconds."""
        spins = _real_array(spins, self._shape, "spins")
        gamma = float(gamma_rad_s_T)
        if not np.isfinite(gamma) or gamma <= 0.0:
            raise ValueError("gamma_rad_s_T must be finite and positive")
        alpha = np.asarray(alpha)
        if alpha.shape == ():
            alpha = np.full(len(spins), alpha)
        alpha = _real_array(alpha, (len(spins),), "alpha")[:, None]
        if np.any(alpha < 0.0):
            raise ValueError("alpha must be nonnegative")
        _, field = self.energy_and_field(spins)
        precession = np.cross(spins, field)
        return -gamma * (precession + alpha * np.cross(spins, precession)) / (1 + alpha**2)
