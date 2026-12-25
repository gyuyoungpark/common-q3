"""Matrix-free, reciprocal finite-body auxiliary demagnetizing action.

No kernel is generated and no physical problem is solved on import.  Execution
belongs to the root's separately reviewed, once-only CPU driver.  The caller
supplies the raw Newell/octant tensor; this module neither symmetrizes nor clips
it.  The stored ordering is (Nxx,Nyy,Nzz,Nxy), y outer/x fast, one cuboid layer.
Nxz=Nyz=0 is the declared thickness-reflection model, not an inferred small-term
cutoff.  In particular this is *not* a periodic physical boundary condition:
zero padding embeds the finite Toeplitz product into an FFT convolution.

Energy convention: Q = mu0 Ms^2 Vaux P.T N P and E_d=1/2 s.T Q s.
Only P is an auxiliary representation; it owns no state, moment or exchange.
"""
from __future__ import annotations

import hashlib
import math
import numpy as np
from scipy import fft, sparse

MU0 = 4.0 * math.pi * 1e-7
OPERATOR_ID = 'finite-Toeplitz-realFFT-adjoint-P-reciprocal-eta-v1'


def _shape_yx(shape):
    values = tuple(int(x) for x in shape)
    if len(values) != 2 or min(values) < 1:
        raise ValueError('Positive (ny,nx) is required')
    return values


def _matrix_columns(value, rows, allowed):
    """Return a validated 2D matrix and remember the original vector shape."""
    array = np.asarray(value)
    was_vector = array.ndim == 1
    if was_vector:
        array = array[:, None]
    if array.ndim != 2 or array.shape[0] != rows or array.shape[1] not in allowed:
        raise ValueError('Unexpected vector/component shape')
    if array.dtype.kind not in 'fci' or not np.all(np.isfinite(array)):
        raise ValueError('Finite numerical values are required')
    dtype = np.complex128 if np.iscomplexobj(array) else np.float64
    return np.asarray(array, dtype=dtype), was_vector


class FFTNewell2D:
    """Finite cuboid Toeplitz action from an externally authenticated octant.

    Public inputs use (ny*nx, components).  apply_perp accepts two columns x,y;
    apply accepts three columns x,y,z.  apply_scalar accepts a one-column (or
    flat) vector and an explicit diagonal component xx/yy/zz.  Complex inputs
    are evaluated as independent real/imaginary products, so no imaginary
    output is discarded or repaired.  SciPy FFT workers are fixed to one.
    """

    def __init__(self, kernel_octant, *, workers=1, fft_shape_yx=None):
        if workers != 1:
            raise ValueError('This frozen backend permits one FFT worker only')
        kernel = np.asarray(kernel_octant)
        if (kernel.ndim != 3 or kernel.shape[0] != 4 or
                kernel.dtype != np.dtype(np.float64) or
                not np.all(np.isfinite(kernel))):
            raise ValueError('Raw finite float64 octant shape (4,ny,nx) required')
        self.shape_yx = _shape_yx(kernel.shape[1:])
        self.ny, self.nx = self.shape_yx
        self.naux = self.ny * self.nx
        minimum = (2 * self.ny - 1, 2 * self.nx - 1)
        if fft_shape_yx is None:
            self.fft_shape_yx = tuple(fft.next_fast_len(v, real=True) for v in minimum)
        else:
            self.fft_shape_yx = _shape_yx(fft_shape_yx)
            if any(a < b for a, b in zip(self.fft_shape_yx, minimum)):
                raise ValueError('FFT dimensions must cover the entire finite convolution')
        fy, fx = self.fft_shape_yx
        dy = np.arange(-(self.ny - 1), self.ny, dtype=np.int64)
        dx = np.arange(-(self.nx - 1), self.nx, dtype=np.int64)
        embed_y, embed_x = dy % fy, dx % fx
        abs_y, abs_x = np.abs(dy), np.abs(dx)
        sign_xy = np.sign(dy)[:, None] * np.sign(dx)[None, :]
        spectra = []
        # Component-by-component construction bounds temporary retained memory.
        for component in range(4):
            embedded = np.zeros((fy, fx), dtype=np.float64)
            physical = kernel[component][np.ix_(abs_y, abs_x)]
            if component == 3:
                physical = physical * sign_xy
            embedded[np.ix_(embed_y, embed_x)] = physical
            spectra.append(fft.rfft2(embedded, workers=1))
        self._spectra = np.stack(spectra, axis=0)
        self._raw_octant_sha256 = hashlib.sha256(
            np.ascontiguousarray(kernel).view(np.uint8)).hexdigest()
        self.metadata = {
            'operator_id': OPERATOR_ID,
            'shape_yx': list(self.shape_yx),
            'fft_shape_yx': list(self.fft_shape_yx),
            'minimum_no_wrap_shape_yx': list(minimum),
            'octant_sha256_float64_C_order': self._raw_octant_sha256,
            'retained_kernel_spectra_bytes': int(self._spectra.nbytes),
            'raw_octant_retained_by_backend': False,
            'kernel_layout': 'Nxx,Nyy,Nzz even/even; Nxy odd in each x/y; Nxz=Nyz=0 by thickness reflection',
            'boundary': 'Finite zero-extended Toeplitz product, no physical PBC',
            'FFT_workers': 1,
            'kernel_eigenvalue_clipping': False,
            'kernel_symmetrization_or_parity_averaging': False,
            'complex_input': 'Two independent real FFT products; no imaginary output clipping',
        }

    def _real_action(self, vectors, components):
        if np.iscomplexobj(vectors):
            raise ValueError('Internal real path received complex input')
        nc = vectors.shape[1]
        shaped = vectors.reshape(self.ny, self.nx, nc)
        transformed = fft.rfft2(shaped, s=self.fft_shape_yx, axes=(0, 1), workers=1)
        if components == 'xyz':
            products = np.empty_like(transformed)
            products[..., 0] = self._spectra[0] * transformed[..., 0] + self._spectra[3] * transformed[..., 1]
            products[..., 1] = self._spectra[3] * transformed[..., 0] + self._spectra[1] * transformed[..., 1]
            products[..., 2] = self._spectra[2] * transformed[..., 2]
        elif components == 'xy':
            products = np.empty_like(transformed)
            products[..., 0] = self._spectra[0] * transformed[..., 0] + self._spectra[3] * transformed[..., 1]
            products[..., 1] = self._spectra[3] * transformed[..., 0] + self._spectra[1] * transformed[..., 1]
        else:
            index = {'xx': 0, 'yy': 1, 'zz': 2}[components]
            products = transformed * self._spectra[index, ..., None]
        convolved = fft.irfft2(products, s=self.fft_shape_yx, axes=(0, 1), workers=1)
        return np.array(convolved[:self.ny, :self.nx, :].reshape(self.naux, nc), copy=True)

    def _action(self, vectors, components):
        if np.iscomplexobj(vectors):
            return self._real_action(vectors.real, components) + 1j * self._real_action(vectors.imag, components)
        return self._real_action(vectors, components)

    def apply(self, vectors):
        array, _ = _matrix_columns(vectors, self.naux, (3,))
        return self._action(array, 'xyz')

    def apply_perp(self, vectors):
        array, _ = _matrix_columns(vectors, self.naux, (2,))
        return self._action(array, 'xy')

    def apply_scalar(self, vector, component='zz'):
        if component not in ('xx', 'yy', 'zz'):
            raise ValueError('A scalar diagonal component xx/yy/zz is required')
        array, was_vector = _matrix_columns(vector, self.naux, (1,))
        result = self._action(array, component)
        return result[:, 0] if was_vector else result

    def raw_symbol_components(self):
        """Return a read-only view of raw xx,yy,zz,xy rFFT symbols.

        No physical action is evaluated, no imaginary residual is discarded,
        and no Hermitian averaging or eigenvalue repair is performed.
        """
        result = self._spectra.view()
        result.flags.writeable = False
        return result

    def circulant_symbol_indicators(self):
        """Floating symbol diagnostics for an independently reviewed bound.

        Exact real centrally even embeddings have Hermitian real symbols.
        This reports the *raw* floating imaginary residual separately and the
        analytic minimum of the real2x2 transverse symbol without clipping.
        It is NOT an interval/roundoff-certified lower bound by itself.
        """
        raw = self._spectra
        a, b, z, c = (raw[index].real for index in range(4))
        transverse_lower = .5 * (a + b - np.sqrt((a - b) ** 2 + 4 * c ** 2))
        imaginary_row_sum = np.maximum(
            np.maximum(np.abs(raw[0].imag) + np.abs(raw[3].imag),
                       np.abs(raw[1].imag) + np.abs(raw[3].imag)),
            np.abs(raw[2].imag))
        return {
            'minimum_real_transverse_symbol': float(np.min(transverse_lower)),
            'minimum_real_zz_symbol': float(np.min(z)),
            'minimum_real_full_symbol': float(min(np.min(transverse_lower), np.min(z))),
            'maximum_raw_symbol_imaginary_abs': float(np.max(np.abs(raw.imag), initial=0.)),
            'maximum_raw_symbol_imaginary_row_sum': float(np.max(imaginary_row_sum, initial=0.)),
            'maximum_raw_symbol_H_minus_Hstar_row_sum': float(2 * np.max(imaginary_row_sum, initial=0.)),
            'kernel_symbol_clipping': False,
            'Hermitian_averaging': False,
            'formal_scope': 'Floating diagnostics only; a rigorous circulant/Toeplitz lower bound requires separately reviewed FFT and assembly rounding allowances. No positivity PASS is implied.',
        }

    def apply_response(self, vectors, *, eta=1.0, region_mask=None):
        """N_eta q = eta*Nq+(1-eta)[M N(Mq)+(I-M)N((I-M)q)].

        The same mask is applied on *both* sides.  All auxiliary/state degrees
        of freedom remain present.  This is the response kernel only: callers
        must keep the original full static first variation at s0.
        """
        array, was_vector = _matrix_columns(vectors, self.naux, (1, 2, 3))
        components = {1: 'zz', 2: 'xy', 3: 'xyz'}[array.shape[1]]
        eta = float(eta)
        if not math.isfinite(eta) or not 0 <= eta <= 1:
            raise ValueError('Reciprocal PSD interpolation requires 0<=eta<=1')
        if eta == 1:
            result = self._action(array, components)
        else:
            mask = np.asarray(region_mask)
            if mask.dtype != np.dtype(bool) or mask.size != self.naux:
                raise ValueError('A physical auxiliary-cuboid Boolean mask is required')
            inside = mask.reshape(self.naux, 1)
            outside = ~inside
            diagonal = (inside * self._action(inside * array, components) +
                        outside * self._action(outside * array, components))
            result = diagonal if eta == 0 else eta * self._action(array, components) + (1 - eta) * diagonal
        return result[:, 0] if was_vector else result


def square_auxiliary_mask(geometry, R_nm):
    """Declare C_R=[-R,R]^2 by aligned *whole-cell* integer ranges.

    No node-coordinate or small-coefficient threshold is used.  Alignment is
    checked to1e-10 of one auxiliary cell, accommodating the coordinate
    arithmetic used by the archived mesh; no boundary cuts a cuboid.
    """
    ny, nx = _shape_yx(geometry['shape_yx'])
    centers = np.asarray(geometry['centers_m'], dtype=np.float64)
    size = np.asarray(geometry['cell_size_m'], dtype=np.float64)
    if centers.shape != (ny * nx, 3) or size.shape != (3,) or np.any(size <= 0):
        raise ValueError('Regular single-layer cuboid geometry is required')
    if not np.all(np.isfinite(centers)) or not np.all(np.isfinite(size)):
        raise ValueError('Nonfinite auxiliary geometry')
    R = float(R_nm) * 1e-9
    if not math.isfinite(R) or R <= 0:
        raise ValueError('Positive physical R_nm required')
    low = centers[0, :2] - size[:2] / 2
    count_xy = (nx, ny)
    intervals = []
    for axis in (0, 1):
        raw = ((-R - low[axis]) / size[axis], (R - low[axis]) / size[axis])
        limits = tuple(int(round(v)) for v in raw)
        if any(abs(v - i) > 1e-10 for v, i in zip(raw, limits)):
            raise ValueError('Physical partition edge does not align with auxiliary cuboid edges')
        if not 0 <= limits[0] < limits[1] <= count_xy[axis]:
            raise ValueError('Physical response partition must lie inside the full body')
        intervals.append(limits)
    # Require the declared geometry to match y-outer/x-fast, not just its first
    # center.  This prevents a silent mismatch of P rows and a spatial mask.
    grid = centers.reshape(ny, nx, 3)
    target_x = low[0] + (np.arange(nx) + .5) * size[0]
    target_y = low[1] + (np.arange(ny) + .5) * size[1]
    tolerance = 1e-10 * min(size[:2])
    if (np.max(np.abs(grid[..., 0] - target_x[None, :]), initial=0.) > tolerance or
            np.max(np.abs(grid[..., 1] - target_y[:, None]), initial=0.) > tolerance):
        raise ValueError('Auxiliary centers do not have the declared regular row ordering')
    mask = np.zeros((ny, nx), dtype=bool)
    (ix0, ix1), (iy0, iy1) = intervals
    mask[iy0:iy1, ix0:ix1] = True
    metadata = {'R_nm': float(R_nm), 'integer_x_range_half_open': [ix0, ix1],
                'integer_y_range_half_open': [iy0, iy1],
                'inside_cuboids': int(np.count_nonzero(mask)),
                'outside_cuboids': int(mask.size - np.count_nonzero(mask)),
                'classification': 'Declared cell-edge alignment and integer whole-cuboid intervals; y outer/x fast'}
    return mask.ravel(), metadata


class AdjointDemag2D:
    """Q response action with exact sparse transpose and one energy coefficient.

    full_static_action(s0) is always the physical full kernel.  apply_response
    takes a *perturbation* delta_s and must not replace static beta.  The global
    diagnostic energy is E_eta(s)=E_full(s)+1/2 delta_s.T (Q_eta-Q)delta_s,
    delta_s=s-s0.  Its gradient is Qs+(Q_eta-Q)(s-s0); this preserves energy and
    first variation at s0 and scales both reaction directions together.
    """

    def __init__(self, P, geometry, kernel_octant, Ms_A_per_m, *, workers=1):
        if not sparse.issparse(P):
            raise ValueError('P must be an explicitly sparse exact auxiliary average map')
        self.P = P.tocsr(copy=False)
        if self.P.dtype != np.dtype(np.float64) or not np.all(np.isfinite(self.P.data)):
            raise ValueError('Finite float64 P is required; no dtype conversion or normalization')
        self.geometry = geometry
        self.kernel = FFTNewell2D(kernel_octant, workers=workers)
        if self.P.shape[0] != self.kernel.naux or _shape_yx(geometry['shape_yx']) != self.kernel.shape_yx:
            raise ValueError('P rows, geometry and raw kernel layout must agree')
        self.Ms_A_per_m = float(Ms_A_per_m)
        volume = float(geometry['cuboid_volume_m3'])
        if not math.isfinite(self.Ms_A_per_m) or self.Ms_A_per_m <= 0 or not math.isfinite(volume) or volume <= 0:
            raise ValueError('Positive actual Ms and auxiliary volume are required')
        self.coefficient_J = MU0 * self.Ms_A_per_m ** 2 * volume
        self.nstates = self.P.shape[1]
        self._masks = {}
        self.metadata = {
            **self.kernel.metadata,
            'P_shape': list(self.P.shape), 'P_nnz': int(self.P.nnz),
            'P_storage_bytes': int(self.P.data.nbytes + self.P.indices.nbytes + self.P.indptr.nbytes),
            'Q_coefficient_J': self.coefficient_J,
            'Q_definition': 'mu0 Ms^2 Vaux P.T N P, no extra1/2 in action',
            'demag_energy_definition': '1/2 s.T Q s',
            'auxiliary_independent_states': 0,
            'auxiliary_independent_moment': 0,
            'P_row_renormalization': False,
            'reaction': 'Exact stored sparse P transpose on both regions; no one-way field injection',
        }

    def partition(self, R_nm):
        radius = float(R_nm)
        if radius not in self._masks:
            self._masks[radius] = square_auxiliary_mask(self.geometry, radius)
        return self._masks[radius]

    def full_static_action(self, equilibrium):
        array, was_vector = _matrix_columns(equilibrium, self.nstates, (1, 2, 3))
        represented = np.asarray(self.P @ array)
        auxiliary = self.kernel.apply_response(represented, eta=1.)
        result = self.coefficient_J * np.asarray(self.P.T @ auxiliary)
        return result[:, 0] if was_vector else result

    def apply_response(self, delta_s, *, eta=1.0, R_nm=None):
        array, was_vector = _matrix_columns(delta_s, self.nstates, (1, 2, 3))
        represented = np.asarray(self.P @ array)
        mask = None if float(eta) == 1 else self.partition(R_nm)[0]
        auxiliary = self.kernel.apply_response(represented, eta=eta, region_mask=mask)
        result = self.coefficient_J * np.asarray(self.P.T @ auxiliary)
        return result[:, 0] if was_vector else result

    def correction_energy_and_gradient(self, spins, equilibrium, *, eta, R_nm):
        """Return the *correction* in E_eta, for real3-component spin states.

        The caller adds this gradient to the original full gradient and does
        not add an extra auxiliary exchange/moment/energy.  It is deliberately
        not a normalized/symmetrized total-energy convenience function.
        """
        s, _ = _matrix_columns(spins, self.nstates, (3,))
        s0, _ = _matrix_columns(equilibrium, self.nstates, (3,))
        if np.iscomplexobj(s) or np.iscomplexobj(s0):
            raise ValueError('Energy correction is defined for real physical states')
        delta = s - s0
        gradient = self.apply_response(delta, eta=eta, R_nm=R_nm) - self.apply_response(delta, eta=1.)
        return float(.5 * np.sum(delta * gradient)), gradient

