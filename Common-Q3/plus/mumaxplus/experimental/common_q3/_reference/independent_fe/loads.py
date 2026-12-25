# Source quadrature GEOMETRY algorithms are shared with the archived driver.
# All basis evaluation uses independent_fe.basis.unit_basis. Scientific imports
# are lazy; no source quadrature/observation calculation was executed here.
"""Weak compact-source and fixed physical receiver integrals; no work on import.

Primary source integration uses boundary-split Cartesian nested Gauss rules.
The independent control uses boundary-split polar integration per leaf.
No nodal field samples, weight repair, mesh-dependent observation averages,
or physical calculation is run by merely importing this module.
"""
from __future__ import annotations

import math
from .basis import unit_basis as _basis


def profile_nm(radius_nm):
    import numpy as np
    r = np.asarray(radius_nm, dtype=np.float64)
    c = np.ones_like(r)
    v = (r-6.)/2.
    transition = (r > 6.) & (r < 8.)
    c[transition] = 1.-10.*v[transition]**3+15.*v[transition]**4-6.*v[transition]**5
    c[r >= 8.] = 0.
    return np.exp(-r*r/8.)*c


def _gauss(order):
    import numpy as np
    if int(order) not in (16, 20):
        raise ValueError('Registered source Gauss order16 or20 required')
    return np.polynomial.legendre.leggauss(int(order))


def _unique_sorted(values, tolerance=1e-13):
    ordered = sorted(float(x) for x in values)
    result = []
    for x in ordered:
        if not result or abs(x-result[-1]) > tolerance:
            result.append(x)
    return result


def _shape(model, bounds, x_nm, y_nm):
    import numpy as np
    vx, _ = _basis((np.asarray(x_nm)-bounds[0])/(bounds[1]-bounds[0]), model.degree)
    vy, _ = _basis((np.asarray(y_nm)-bounds[2])/(bounds[3]-bounds[2]), model.degree)
    return np.einsum('qi,qj->qij', vy, vx).reshape(-1, (model.degree+1)**2)


def _source_finish(model, all_load_nm2, g_area_nm2, order, method):
    import numpy as np
    volume_factor = 1e-18*model.thickness_m
    volume = float(g_area_nm2*volume_factor)
    if not np.isfinite(volume) or volume <= 0:
        raise ValueError('Positive finite compact-source integral required')
    ell_all = model.Ms_A_per_m*all_load_nm2*volume_factor
    ell = np.asarray(model.constraint.T@ell_all).ravel()
    # Divide by the physical G integral, never by a computed sum of nodal weights.
    weights = ell/(model.Ms_A_per_m*volume)
    return {'ell_Am2': ell, 'G_volume_m3': volume, 'central_weights': weights,
            'metadata': {'method': method, 'order': int(order), 'sigma_nm': 2.,
                         'cutoff_nm': [6., 8.], 'row_order': 'independent nodal values',
                         'source_weak_integral': True, 'nodal_sampling': False,
                         'weight_renormalization': False, 'central_weight_sum': float(np.sum(weights))}}


def assemble_source(model, order=16):
    """Ms integral N_eff G dV and fixed G-weighted observation.

    At each leaf, split x at circle/rectangle intersections for radii6/8nm;
    map x=r*sin(theta) using r6 for |x|<=6 and r8 outside. Split y exactly
    at the same circle boundaries before Gauss integration. This removes
    support kinks and the square-root endpoint geometry from the primary
    tensor integral. Branch partitions use geometry only, not response data.
    """
    import numpy as np
    q, w = _gauss(order)
    all_load = np.zeros(len(model.all_nodes_m))
    g_area = 0.
    for e, b in enumerate(model.element_bounds_nm):
        xlo, xhi = max(b[0], -8.), min(b[1], 8.)
        if xhi <= xlo or b[3] <= -8. or b[2] >= 8.:
            continue
        cuts = [xlo, xhi]
        cuts.extend(x for x in (-6., 0., 6.) if xlo < x < xhi)
        for radius in (6., 8.):
            for y in (b[2], b[3]):
                if abs(y) <= radius:
                    cross = math.sqrt(max(0., radius*radius-y*y))
                    cuts.extend(x for x in (-cross, cross) if xlo < x < xhi)
        cuts = _unique_sorted(cuts)
        local = np.zeros((model.degree+1)**2)
        for a, z in zip(cuts[:-1], cuts[1:]):
            radius = 6. if max(abs(a), abs(z)) <= 6. else 8.
            ta, tz = math.asin(a/radius), math.asin(z/radius)
            theta = (ta+tz)/2+(tz-ta)*q/2
            xs = radius*np.sin(theta)
            wx = w*(tz-ta)/2*radius*np.cos(theta)
            for x, xweight in zip(xs, wx):
                outer = math.sqrt(max(0., 64.-x*x))
                yl, yh = max(b[2], -outer), min(b[3], outer)
                if yh <= yl:
                    continue
                ycuts = [yl, yh]
                if abs(x) < 6.:
                    inner = math.sqrt(max(0., 36.-x*x))
                    ycuts.extend(y for y in (-inner, inner) if yl < y < yh)
                for ya, yz in zip(sorted(ycuts)[:-1], sorted(ycuts)[1:]):
                    ys = (ya+yz)/2+(yz-ya)*q/2
                    weights = xweight*w*(yz-ya)/2
                    G = profile_nm(np.sqrt(x*x+ys*ys))
                    shape = _shape(model, b, np.full_like(ys, x), ys)
                    local += (weights*G)@shape
                    g_area += float(np.sum(weights*G))
        np.add.at(all_load, model.elements_all[e], local)
    return _source_finish(model, all_load, g_area, order, 'Cartesian circle-split transformed Gauss')


def _angle_breaks(bounds):
    values = [0., math.pi/2, math.pi, 3*math.pi/2, 2*math.pi]
    for x in bounds[:2]:
        for y in bounds[2:]:
            if x != 0. or y != 0.:
                values.append(math.atan2(y, x) % (2*math.pi))
    for radius in (6., 8.):
        for x in bounds[:2]:
            if abs(x) <= radius:
                a = math.acos(x/radius)
                values.extend((a, (2*math.pi-a) % (2*math.pi)))
        for y in bounds[2:]:
            if abs(y) <= radius:
                a = math.asin(y/radius)
                values.extend((a % (2*math.pi), (math.pi-a) % (2*math.pi)))
    return _unique_sorted(values)


def _ray_interval(bounds, theta):
    lo, hi = 0., 8.
    for minimum, maximum, direction in ((bounds[0], bounds[1], math.cos(theta)),
                                        (bounds[2], bounds[3], math.sin(theta))):
        if abs(direction) < 1e-15:
            if not minimum <= 0 <= maximum:
                return None
            continue
        first, last = minimum/direction, maximum/direction
        lo, hi = max(lo, min(first, last)), min(hi, max(first, last))
    return (lo, hi) if hi > lo else None


def assemble_source_independent(model, order=20):
    """Independent polar leaf integral, split at ray/leaf and radius6/8 edges."""
    import numpy as np
    q, w = _gauss(order)
    all_load = np.zeros(len(model.all_nodes_m))
    g_area = 0.
    for e, b in enumerate(model.element_bounds_nm):
        if b[1] <= -8. or b[0] >= 8. or b[3] <= -8. or b[2] >= 8.:
            continue
        local = np.zeros((model.degree+1)**2)
        cuts = _angle_breaks(b)
        for a, z in zip(cuts[:-1], cuts[1:]):
            angles = (a+z)/2+(z-a)*q/2
            wa = w*(z-a)/2
            for theta, angle_weight in zip(angles, wa):
                interval = _ray_interval(b, float(theta))
                if interval is None:
                    continue
                lo, hi = interval
                radial = [lo]+([6.] if lo < 6. < hi else [])+[hi]
                for ra, rz in zip(radial[:-1], radial[1:]):
                    rs = (ra+rz)/2+(rz-ra)*q/2
                    weights = angle_weight*w*(rz-ra)/2*rs
                    G = profile_nm(rs)
                    shape = _shape(model, b, rs*math.cos(theta), rs*math.sin(theta))
                    local += (weights*G)@shape
                    g_area += float(np.sum(weights*G))
        np.add.at(all_load, model.elements_all[e], local)
    return _source_finish(model, all_load, g_area, order, 'Independent polar ray/leaf-split Gauss')


def assemble_receivers(model, receivers):
    """Exact represented-field integrals over registered physical cuboids.

    Cuboid thickness cancels analytically from this magnetization average.
    Tensor Gauss2 exactly integrates cubic basis on each clipped rectangle;
    the fixed physical4nm width is never replaced by mesh-node selection.
    """
    import numpy as np
    from scipy import sparse
    q, w = np.polynomial.legendre.leggauss(2)
    rows, cols, values = [], [], []
    metadata = []
    for ri, receiver in enumerate(receivers):
        axis = receiver['axis']
        distance = float(receiver['signed_distance_nm'])
        width = float(receiver['square_width_nm'])
        if axis not in ('x', 'y') or width <= 0:
            raise ValueError('Finite x/y square receiver required')
        cx, cy = (distance, 0.) if axis == 'x' else (0., distance)
        box = np.asarray([cx-width/2, cx+width/2, cy-width/2, cy+width/2])
        domain = model.bounds_nm
        if box[0] < domain[0, 0] or box[1] > domain[0, 1] or box[2] < domain[1, 0] or box[3] > domain[1, 1]:
            raise ValueError('Receiver outside physical body')
        load = np.zeros(len(model.all_nodes_m))
        area = 0.
        for e, b in enumerate(model.element_bounds_nm):
            xa, xz = max(box[0], b[0]), min(box[1], b[1])
            ya, yz = max(box[2], b[2]), min(box[3], b[3])
            if xz <= xa or yz <= ya:
                continue
            xs, ys = (xa+xz)/2+(xz-xa)*q/2, (ya+yz)/2+(yz-ya)*q/2
            vx, _ = _basis((xs-b[0])/(b[1]-b[0]), model.degree)
            vy, _ = _basis((ys-b[2])/(b[3]-b[2]), model.degree)
            ix = w@vx*(xz-xa)/2
            iy = w@vy*(yz-ya)/2
            np.add.at(load, model.elements_all[e], np.outer(iy, ix).ravel())
            area += (xz-xa)*(yz-ya)
        result = np.asarray(model.constraint.T@load).ravel()/(width*width)
        occupied = np.flatnonzero(result != 0.)
        rows.extend([ri]*len(occupied))
        cols.extend(occupied)
        values.extend(result[occupied])
        metadata.append({'axis': axis, 'signed_distance_nm': distance, 'square_width_nm': width,
                         'bounds_nm': box.tolist(), 'covered_area_nm2': float(area),
                         'physical_area_nm2': width*width, 'weight_sum': float(np.sum(result)),
                         'weight_renormalization': False})
    W = sparse.coo_matrix((values, (rows, cols)), shape=(len(receivers), len(model.nodes_m))).tocsr()
    return W, metadata


def evaluate_observables(model, source, receiver_matrix, displacement_xy, *,
                         B_amplitude_T, omega_rad_per_s, alpha, gamma_rad_per_s_T):
    """Fixed physical harmonic outputs and actual-J source/Gilbert work."""
    import numpy as np
    u = np.asarray(displacement_xy)
    if u.shape != (len(model.nodes_m), 2) or not np.all(np.isfinite(u)):
        raise ValueError('Finite physical nodal displacement(N,2) required')
    B = float(B_amplitude_T)
    omega = float(omega_rad_per_s)
    if B <= 0 or omega <= 0 or alpha < 0 or gamma_rad_per_s_T <= 0:
        raise ValueError('Positive B/omega/gamma and nonnegative alpha required')
    central = np.asarray(source['central_weights']@u).ravel()/B
    receivers = np.asarray(receiver_matrix@u)/B
    work = 0.5*omega*B*float(np.imag(source['ell_Am2']@u[:, 0]))
    loss = float(alpha)*omega*omega/(2*float(gamma_rad_per_s_T))*float(np.sum(model.J_Am2[:, None]*abs(u)**2))
    return {'central_per_T': central, 'receivers_per_T': receivers,
            'source_work_W': work, 'Gilbert_loss_W': loss}
