"""Independent cubic tensor basis and integrals; no numerical work on import.

The polynomial coefficients are constructed from their interpolation roots rather
than importing the archived candidate's basis or quadrature implementation.
All numerical routines are deferred until an explicitly authorized caller uses
them. Their numerical identity/accuracy has not been tested by source review.
"""
from __future__ import annotations
from functools import lru_cache


def gll_unit_nodes():
    """Return the four degree-three GLL nodes in the unit interval."""
    import math
    return (0.0, (1.0-1.0/math.sqrt(5.0))/2.0,
            (1.0+1.0/math.sqrt(5.0))/2.0, 1.0)


@lru_cache(maxsize=1)
def lagrange_coefficients():
    """Four increasing-power coefficient rows, independently root-expanded."""
    import numpy as np
    nodes = gll_unit_nodes()
    result = []
    for i, xi in enumerate(nodes):
        coefficient = np.asarray([1.0])
        denominator = 1.0
        for j, xj in enumerate(nodes):
            if j != i:
                coefficient = np.convolve(coefficient, np.asarray([-xj, 1.0]))
                denominator *= xi-xj
        result.append(coefficient/denominator)
    coefficients = np.asarray(result, dtype=np.float64)
    coefficients.flags.writeable = False
    return coefficients


def unit_basis(points, degree=3):
    """Values and d/du at flattened unit coordinates; shapes (Q,4),(Q,4)."""
    import numpy as np
    if degree != 3:
        raise ValueError('This independent comparator implements degree exactly3')
    x = np.asarray(points, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(x)):
        raise ValueError('Nonfinite basis coordinate')
    coefficients = lagrange_coefficients()
    values = np.column_stack([np.polynomial.polynomial.polyval(x, c)
                              for c in coefficients])
    derivatives = np.column_stack([
        np.polynomial.polynomial.polyval(x, np.arange(1, len(c))*c[1:])
        for c in coefficients])
    return values, derivatives


def unit_interval_integrals(lower, upper):
    """Exact polynomial antiderivatives over an interval, with no row repair."""
    import math
    import numpy as np
    a, b = float(lower), float(upper)
    if not math.isfinite(a) or not math.isfinite(b) or b < a:
        raise ValueError('Finite ordered integration interval required')
    coefficients = lagrange_coefficients()
    result = []
    for c in coefficients:
        # b**(k+1)-a**(k+1)=(b-a)*sum_{j=0}**k b**(k-j)*a**j.
        # This avoids subtracting two nearly equal primitive evaluations for
        # small auxiliary intervals near u=1. It does not renormalize a row.
        terms = [float(coefficient)/(k+1)*math.fsum(
            b**(k-j)*a**j for j in range(k+1))
            for k, coefficient in enumerate(c)]
        result.append((b-a)*math.fsum(terms))
    return np.asarray(result, dtype=np.float64)


def tensor_quadrature(degree=3, order=4):
    """Unit-square Q3 values, unit gradients, weights and (u,v) points.

    The local order is y-outer/x-inner. NumPy's Gauss rule is used directly,
    independently of the candidate quadrature helper. Gauss4 integrates the
    polynomial exchange/consistent-mass/integrated-moment forms exactly in
    real arithmetic. Source quadrature can request16 or20 without changing
    basis construction.
    """
    import numpy as np
    if degree != 3:
        raise ValueError('This independent tensor rule implements degree exactly3')
    if isinstance(order, bool) or int(order) != order or int(order) < 1:
        raise ValueError('Positive integer quadrature order required')
    q, w = np.polynomial.legendre.leggauss(int(order))
    q, w = (q+1.0)/2.0, w/2.0
    value, derivative = unit_basis(q)
    n = int(order)**2
    N = np.empty((n, 16), dtype=np.float64)
    D = np.empty((n, 16, 2), dtype=np.float64)
    W = np.empty(n, dtype=np.float64)
    points = np.empty((n, 2), dtype=np.float64)
    k = 0
    for j in range(int(order)):
        for i in range(int(order)):
            N[k] = np.outer(value[j], value[i]).ravel()
            D[k, :, 0] = np.outer(value[j], derivative[i]).ravel()
            D[k, :, 1] = np.outer(derivative[j], value[i]).ravel()
            W[k] = w[j]*w[i]
            points[k] = (q[i], q[j])
            k += 1
    return N, D, W, points


def tensor_values(points_unit):
    """Paired (u,v) point values, with local y-outer/x-inner ordering."""
    import numpy as np
    points = np.asarray(points_unit, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError('Expected a (Q,2) coordinate array')
    x, _ = unit_basis(points[:, 0])
    y, _ = unit_basis(points[:, 1])
    return np.einsum('qi,qj->qij', y, x).reshape(-1, 16)
