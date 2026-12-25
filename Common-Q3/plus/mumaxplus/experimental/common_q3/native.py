"""Reuse native MuMax+ FFT only on auxiliary cuboids."""

import importlib
from threading import Lock

import numpy as np

from ._reference.backend_demag_v1 import FFTNewell2D, MU0


class MuMaxAuxiliaryDemag:
    """Finite free-space native field, lifted to the Q3 energy derivative."""

    def __init__(self, projection, geometry, Ms_A_per_m, *, api=None):
        if api is None:
            api = importlib.import_module("mumaxplus")
        if api.FP_PRECISION != "DOUBLE":
            raise RuntimeError("The native Q3 adapter requires MuMax+ DOUBLE precision")
        self._ny, self._nx = map(int, geometry["shape_yx"])
        self._projection = projection
        self._ms = Ms_A_per_m
        self._volume = geometry["cuboid_volume_m3"]
        self._world = api.World(tuple(geometry["cell_size_m"]), pbc_repetitions=(0, 0, 0))
        grid = api.Grid((self._nx, self._ny, 1))
        self._carrier = api.Ferromagnet(self._world, grid)
        self._field = self._carrier.demag_field
        self._lock = Lock()
        self.real_calls = 0
        self.complex_calls = 0

    def full_static_action(self, spins):
        # A shifted Gauss solve uses a complex Krylov space. Normalizing a
        # complex direction in the real MuMax+ setter would lose its phase.
        if np.iscomplexobj(spins):
            self.complex_calls += 1
            return self.full_static_action(spins.real) + 1j*self.full_static_action(spins.imag)
        averages = self._projection @ spins
        field = self._auxiliary_field(averages)
        self.real_calls += 1
        return (-self._ms * self._volume) * (self._projection.T @ field)

    def _auxiliary_field(self, averages):
        # The MuMax+ direction setter normalizes each vector. Put the magnitude
        # into Msat to encode exactly Ms*P*s, including overshoots and zeros.
        lengths = np.linalg.norm(averages, axis=1)
        directions = np.zeros_like(averages)
        directions[:, 0] = 1.0
        np.divide(averages, lengths[:, None], out=directions, where=lengths[:, None] > 0)
        vector_shape = (3, 1, self._ny, self._nx)
        with self._lock:
            self._carrier.msat = (self._ms * lengths).reshape((1, 1, self._ny, self._nx))
            self._carrier.magnetization = np.ascontiguousarray(directions.T.reshape(vector_shape))
            field = np.asarray(self._field.eval())
        if (field.shape != vector_shape or field.dtype != np.float64
                or not np.all(np.isfinite(field))):
            raise RuntimeError("Unexpected native auxiliary field shape, precision or value")
        return field.reshape(3, -1).T

    def symbol_diagnostics(self):
        """Measure the actual native kernel for the floating stability check."""
        octant = np.empty((4, self._ny, self._nx))
        impulse = np.zeros((self._ny * self._nx, 3))
        for component in range(3):
            impulse[0, component] = 1.
            response = -self._auxiliary_field(impulse) / (MU0*self._ms)
            octant[component] = response[:, component].reshape(self._ny, self._nx)
            if component == 0:
                octant[3] = response[:, 1].reshape(self._ny, self._nx)
            impulse[0, component] = 0.
        return FFTNewell2D(octant).circulant_symbol_indicators()
