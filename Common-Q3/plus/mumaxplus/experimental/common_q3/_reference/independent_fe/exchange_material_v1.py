"""Positive scalar piecewise-constant exchange coefficients; stdlib only.

This is a material/partition description, not an FE assembler or executable
physical plan. Rectangular regions are integrated on their exact intersections
with each element. No averaged coefficient, fitted interface term, tensor A or
additional magnetic moment is introduced.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
import math
from numbers import Real

SCHEMA = 'positive-piecewise-constant-scalar-exchange-v1'
MAX_REGIONS = 64


def _positive_scalar(value, label):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(label+' must be a positive real scalar')
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(label+' must be finite and strictly positive')
    return result


def _bounds(value, label):
    if not isinstance(value, (tuple, list)) or len(value) != 4:
        raise ValueError(label+' must be [xmin,xmax,ymin,ymax] in nm')
    if any(isinstance(x, bool) or not isinstance(x, Real) for x in value):
        raise TypeError(label+' coordinates must be finite real scalars')
    result = tuple(float(x) for x in value)
    if (not all(math.isfinite(x) for x in result)
            or not result[0] < result[1] or not result[2] < result[3]):
        raise ValueError(label+' must have finite positive widths')
    return result


@dataclass(frozen=True)
class ExchangeRegion:
    bounds_nm: tuple
    A_J_per_m: float

    def __post_init__(self):
        object.__setattr__(self, 'bounds_nm', _bounds(self.bounds_nm, 'Exchange region'))
        object.__setattr__(self, 'A_J_per_m', _positive_scalar(self.A_J_per_m, 'Region A'))


@dataclass(frozen=True)
class PositiveScalarExchange:
    background_A_J_per_m: float
    domain_bounds_nm: tuple
    regions: tuple = ()

    def __post_init__(self):
        background = _positive_scalar(self.background_A_J_per_m, 'Background A')
        domain = _bounds(self.domain_bounds_nm, 'Material domain')
        if not isinstance(self.regions, (tuple, list)) or len(self.regions) > MAX_REGIONS:
            raise ValueError('Exchange regions must be a bounded list of at most '+str(MAX_REGIONS))
        if not all(isinstance(region, ExchangeRegion) for region in self.regions):
            raise TypeError('Exchange regions must be validated ExchangeRegion values')
        regions = tuple(sorted(self.regions, key=lambda r: (r.bounds_nm, r.A_J_per_m)))
        for index, region in enumerate(regions):
            x0, x1, y0, y1 = region.bounds_nm
            if not (domain[0] <= x0 < x1 <= domain[1]
                    and domain[2] <= y0 < y1 <= domain[3]):
                raise ValueError('An exchange region extends outside the physical body')
            for other in regions[:index]:
                a0, a1, b0, b1 = other.bounds_nm
                if max(x0, a0) < min(x1, a1) and max(y0, b0) < min(y1, b1):
                    raise ValueError('Exchange regions overlap in positive physical area')
        # A region identical to the background changes no physical coefficient.
        # Remove it canonically, retaining the original uniform assembly route.
        regions = tuple(region for region in regions if region.A_J_per_m != background)
        object.__setattr__(self, 'background_A_J_per_m', background)
        object.__setattr__(self, 'domain_bounds_nm', domain)
        object.__setattr__(self, 'regions', regions)

    @classmethod
    def from_material(cls, material, domain_bounds_nm):
        if 'A_tensor_J_per_m' in material:
            raise ValueError('This contract supports positive scalar A only, not tensor A')
        configured = material.get('exchange_regions', ())
        if not isinstance(configured, (tuple, list)) or len(configured) > MAX_REGIONS:
            raise ValueError('exchange_regions must be a bounded list')
        regions = []
        for item in configured:
            if not isinstance(item, dict) or set(item) != {'bounds_nm', 'A_J_per_m'}:
                raise ValueError('Each exchange region requires exactly bounds_nm and A_J_per_m')
            regions.append(ExchangeRegion(item['bounds_nm'], item['A_J_per_m']))
        return cls(material['A_J_per_m'], domain_bounds_nm, tuple(regions))

    @property
    def is_uniform(self):
        return not self.regions

    def unit_subcells(self, cell_bounds_nm):
        """Return ((ua,ub,va,vb), A) pieces, y-outer/x-inner.

        All physical coefficient faces are cut before integration. Membership
        uses interval containment, not midpoint sampling or averaged A. The
        returned immutable tuples are also the coefficient-distribution cache
        signature. Shared material faces have zero measure and no extra owner.
        """
        x0, x1, y0, y1 = _bounds(tuple(cell_bounds_nm), 'Element bounds')
        domain = self.domain_bounds_nm
        if not (domain[0] <= x0 < x1 <= domain[1] and domain[2] <= y0 < y1 <= domain[3]):
            raise ValueError('Element extends outside its material domain')
        relevant = tuple(region for region in self.regions
                         if max(x0, region.bounds_nm[0]) < min(x1, region.bounds_nm[1])
                         and max(y0, region.bounds_nm[2]) < min(y1, region.bounds_nm[3]))
        xs, ys = {x0, x1}, {y0, y1}
        for region in relevant:
            a, b, c, d = region.bounds_nm
            xs.update((max(x0, a), min(x1, b)))
            ys.update((max(y0, c), min(y1, d)))
        xs, ys = sorted(xs), sorted(ys)
        result = []
        for ya, yb in zip(ys[:-1], ys[1:]):
            for xa, xb in zip(xs[:-1], xs[1:]):
                coefficient = self.background_A_J_per_m
                for region in relevant:
                    a, b, c, d = region.bounds_nm
                    if a <= xa < xb <= b and c <= ya < yb <= d:
                        coefficient = region.A_J_per_m
                        break
                ua = 0. if xa == x0 else (xa-x0)/(x1-x0)
                ub = 1. if xb == x1 else (xb-x0)/(x1-x0)
                va = 0. if ya == y0 else (ya-y0)/(y1-y0)
                vb = 1. if yb == y1 else (yb-y0)/(y1-y0)
                if not (0 <= ua < ub <= 1 and 0 <= va < vb <= 1):
                    raise FloatingPointError('A physical material subcell collapsed in unit coordinates')
                result.append(((ua, ub, va, vb), coefficient))
        return tuple(result)

    def metadata(self):
        physical = {'schema': SCHEMA,
                    'domain_bounds_nm': list(self.domain_bounds_nm),
                    'background_A_J_per_m': self.background_A_J_per_m,
                    'regions': [{'bounds_nm': list(region.bounds_nm), 'A_J_per_m': region.A_J_per_m}
                                for region in self.regions]}
        canonical = {'schema': SCHEMA,
                     'domain_bounds_nm_hex': [value.hex() for value in self.domain_bounds_nm],
                     'background_A_J_per_m_hex': self.background_A_J_per_m.hex(),
                     'regions': [{'bounds_nm_hex': [value.hex() for value in region.bounds_nm],
                                  'A_J_per_m_hex': region.A_J_per_m.hex()} for region in self.regions]}
        digest = hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(',', ':'),
                                          allow_nan=False).encode()).hexdigest()
        return dict(physical, physical_field_sha256=digest,
                    minimum_A_J_per_m=min((self.background_A_J_per_m,
                                          *(region.A_J_per_m for region in self.regions))),
                    maximum_A_J_per_m=max((self.background_A_J_per_m,
                                          *(region.A_J_per_m for region in self.regions))),
                    integration='Exact physical-face partition; Gauss4 per constant-A subcell',
                    scalar_only=True, independent_interface_energy=False,
                    moments_or_mass_changed=False, coefficient_averaging=False)
