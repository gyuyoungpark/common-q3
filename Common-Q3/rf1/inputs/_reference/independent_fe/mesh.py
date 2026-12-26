"""Independent dyadic quadrilateral geometry for the prospective Q3 comparator.

This module defines geometry and deterministic refinement only.  It imports no
archived FE, basis, constraint, solver, or physical model implementation and
performs no work on import.  No functions in this module were executed during
the source-only preparation task.

Coordinates ``ix``, ``iy`` and ``size`` are integer multiples of ``quantum_nm``
relative to the lower-left domain bound.  Neighbour-face intervals use these
same integer coordinates.  ``FacePair.a`` is the left/bottom leaf and ``b`` is
the right/top leaf.  The axis is the face-normal axis, not its tangent axis.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType
from typing import Iterable, Mapping, Sequence


def _integer(value: object, label: str) -> int:
    """Accept Python integers only; booleans are not valid cell coordinates."""
    if type(value) is not int:
        raise TypeError(f"{label} must be a Python integer")
    return value


def _power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _scaled_integer(value: float, quantum: float, label: str) -> int:
    ratio = float(value) / float(quantum)
    if not isfinite(ratio):
        raise ValueError(f"{label} is not finite")
    nearest = round(ratio)
    if abs(ratio - nearest) > 1e-10 * max(1.0, abs(ratio)):
        raise ValueError(f"{label} is not aligned to the geometry quantum")
    return int(nearest)


@dataclass(frozen=True)
class Cell:
    ix: int
    iy: int
    size: int

    def __post_init__(self) -> None:
        _integer(self.ix, "ix")
        _integer(self.iy, "iy")
        _integer(self.size, "size")
        if self.ix < 0 or self.iy < 0:
            raise ValueError("Cell coordinates must be nonnegative offsets")
        if not _power_of_two(self.size):
            raise ValueError("Cell size must be a positive power of two")
        if self.ix % self.size or self.iy % self.size:
            raise ValueError("Cell is not aligned to its dyadic level")

    @property
    def key(self) -> tuple[int, int, int]:
        return (self.ix, self.iy, self.size)

    @property
    def bounds_units(self) -> tuple[int, int, int, int]:
        return (self.ix, self.ix + self.size, self.iy, self.iy + self.size)


def cell_from_key(key: Sequence[int] | Cell) -> Cell:
    if isinstance(key, Cell):
        return key
    if len(key) != 3:
        raise ValueError("Cell key must contain ix, iy, size")
    return Cell(_integer(key[0], "key ix"),
                _integer(key[1], "key iy"),
                _integer(key[2], "key size"))


def morton_code(ix: int, iy: int) -> int:
    """Unbounded-integer Z-order: x bits occupy even positions."""
    _integer(ix, "Morton ix")
    _integer(iy, "Morton iy")
    if ix < 0 or iy < 0:
        raise ValueError("Morton coordinates must be nonnegative")
    result = 0
    bit = 0
    while ix or iy:
        result |= (ix & 1) << (2 * bit)
        result |= (iy & 1) << (2 * bit + 1)
        ix >>= 1
        iy >>= 1
        bit += 1
    return result


def morton_key(cell: Cell | Sequence[int]) -> tuple[int, int, int, int]:
    """Canonical tie break used for leaves, marks and equal indicators."""
    c = cell_from_key(cell)
    return (morton_code(c.ix, c.iy), c.size, c.iy, c.ix)


def canonical_morton_key(cell: Cell | Sequence[int]) -> tuple[int, int, int, int]:
    return morton_key(cell)


def children(cell: Cell) -> tuple[Cell, Cell, Cell, Cell]:
    if cell.size <= 1:
        raise ValueError("A quantum-sized leaf cannot be subdivided")
    half = cell.size // 2
    return (
        Cell(cell.ix, cell.iy, half),
        Cell(cell.ix + half, cell.iy, half),
        Cell(cell.ix, cell.iy + half, half),
        Cell(cell.ix + half, cell.iy + half, half),
    )


@dataclass(frozen=True)
class Mesh:
    bounds_nm: tuple[float, float, float, float]
    quantum_nm: float
    cells: tuple[Cell, ...]

    def __post_init__(self) -> None:
        if len(self.bounds_nm) != 4:
            raise ValueError("Bounds must be xmin,xmax,ymin,ymax")
        bounds = tuple(float(v) for v in self.bounds_nm)
        quantum = float(self.quantum_nm)
        if not all(isfinite(v) for v in bounds):
            raise ValueError("Domain bounds must be finite")
        if not isfinite(quantum) or quantum <= 0:
            raise ValueError("Geometry quantum must be positive and finite")
        if bounds[1] <= bounds[0] or bounds[3] <= bounds[2]:
            raise ValueError("Domain must have positive extent")
        nx = _scaled_integer(bounds[1] - bounds[0], quantum, "x extent")
        ny = _scaled_integer(bounds[3] - bounds[2], quantum, "y extent")
        if nx <= 0 or ny <= 0:
            raise ValueError("Domain has no positive quantum extent")
        cells = tuple(self.cells)
        if not cells:
            raise ValueError("A mesh must contain leaves")
        if any(not isinstance(c, Cell) for c in cells):
            raise TypeError("Mesh leaves must be Cell objects")
        if len({c.key for c in cells}) != len(cells):
            raise ValueError("Duplicate leaf key")
        for c in cells:
            if c.ix + c.size > nx or c.iy + c.size > ny:
                raise ValueError("Leaf extends outside the physical domain")
        object.__setattr__(self, "bounds_nm", bounds)
        object.__setattr__(self, "quantum_nm", quantum)
        object.__setattr__(self, "cells", tuple(sorted(cells, key=morton_key)))

    @property
    def extents_units(self) -> tuple[int, int]:
        return (
            _scaled_integer(self.bounds_nm[1] - self.bounds_nm[0], self.quantum_nm, "x extent"),
            _scaled_integer(self.bounds_nm[3] - self.bounds_nm[2], self.quantum_nm, "y extent"),
        )

    def cell_bounds_nm(self, cell: Cell) -> tuple[float, float, float, float]:
        x0 = self.bounds_nm[0] + self.quantum_nm * cell.ix
        y0 = self.bounds_nm[2] + self.quantum_nm * cell.iy
        width = self.quantum_nm * cell.size
        return (x0, x0 + width, y0, y0 + width)

    def by_key(self) -> dict[tuple[int, int, int], Cell]:
        return {c.key: c for c in self.cells}

    def to_mapping(self) -> dict[str, object]:
        return mesh_to_mapping(self)


@dataclass(frozen=True)
class FacePair:
    a: Cell
    b: Cell
    axis: int
    coordinate: int
    start: int
    end: int

    @property
    def key(self) -> tuple[object, ...]:
        return (self.axis, self.coordinate, self.start, self.end, self.a.key, self.b.key)


@dataclass(frozen=True)
class BoundaryFace:
    cell: Cell
    axis: int
    side: int
    coordinate: int
    start: int
    end: int

    @property
    def key(self) -> tuple[object, ...]:
        return (self.axis, self.side, self.coordinate, self.start, self.end, self.cell.key)


def _overlaps(left: list[tuple[int, int, Cell]],
              right: list[tuple[int, int, Cell]],
              axis: int, coordinate: int) -> list[FacePair]:
    """Merge two non-overlapping interval partitions at a single line."""
    left.sort(key=lambda e: (e[0], e[1], morton_key(e[2])))
    right.sort(key=lambda e: (e[0], e[1], morton_key(e[2])))
    i = 0
    j = 0
    answer = []
    while i < len(left) and j < len(right):
        alo, ahi, a = left[i]
        blo, bhi, b = right[j]
        lo = max(alo, blo)
        hi = min(ahi, bhi)
        if lo < hi:
            answer.append(FacePair(a, b, axis, coordinate, lo, hi))
        if ahi <= bhi:
            i += 1
        if bhi <= ahi:
            j += 1
    return answer


def face_neighbors(mesh: Mesh) -> tuple[FacePair, ...]:
    """Find positive-length shared faces using sorted edge intervals.

    Complexity is O(n log n + number of shared segments) on a valid leaf
    partition; no all-pairs rectangle search is used. Corner contacts are not
    returned. Input coverage/non-overlap is checked by ``validate_mesh``.
    """
    vertical_left = {}
    vertical_right = {}
    horizontal_bottom = {}
    horizontal_top = {}
    for c in mesh.cells:
        vertical_left.setdefault(c.ix, []).append((c.iy, c.iy + c.size, c))
        vertical_right.setdefault(c.ix + c.size, []).append((c.iy, c.iy + c.size, c))
        horizontal_bottom.setdefault(c.iy, []).append((c.ix, c.ix + c.size, c))
        horizontal_top.setdefault(c.iy + c.size, []).append((c.ix, c.ix + c.size, c))
    answer = []
    for x in sorted(vertical_right.keys() & vertical_left.keys()):
        answer.extend(_overlaps(vertical_right[x], vertical_left[x], 0, x))
    for y in sorted(horizontal_top.keys() & horizontal_bottom.keys()):
        answer.extend(_overlaps(horizontal_top[y], horizontal_bottom[y], 1, y))
    return tuple(sorted(answer, key=lambda f: f.key))


def boundary_faces(mesh: Mesh) -> tuple[BoundaryFace, ...]:
    """Geometry of the physical natural boundary; no trace is pinned here."""
    nx, ny = mesh.extents_units
    faces = []
    for c in mesh.cells:
        if c.ix == 0:
            faces.append(BoundaryFace(c, 0, -1, 0, c.iy, c.iy + c.size))
        if c.ix + c.size == nx:
            faces.append(BoundaryFace(c, 0, 1, nx, c.iy, c.iy + c.size))
        if c.iy == 0:
            faces.append(BoundaryFace(c, 1, -1, 0, c.ix, c.ix + c.size))
        if c.iy + c.size == ny:
            faces.append(BoundaryFace(c, 1, 1, ny, c.ix, c.ix + c.size))
    return tuple(sorted(faces, key=lambda f: f.key))


class _CoverageTree:
    """Lazy min/max range-add tree on compressed open y intervals."""
    def __init__(self, interval_count: int):
        self.n = interval_count
        self.minimum = [0] * (4 * max(1, interval_count))
        self.maximum = [0] * (4 * max(1, interval_count))
        self.lazy = [0] * (4 * max(1, interval_count))

    def add(self, start: int, end: int, amount: int) -> None:
        if start >= end:
            return
        self._add(1, 0, self.n, start, end, amount)

    def _add(self, node: int, lo: int, hi: int,
             start: int, end: int, amount: int) -> None:
        if start <= lo and hi <= end:
            self.minimum[node] += amount
            self.maximum[node] += amount
            self.lazy[node] += amount
            return
        mid = (lo + hi) // 2
        if start < mid:
            self._add(2 * node, lo, mid, start, end, amount)
        if end > mid:
            self._add(2 * node + 1, mid, hi, start, end, amount)
        self.minimum[node] = self.lazy[node] + min(self.minimum[2 * node], self.minimum[2 * node + 1])
        self.maximum[node] = self.lazy[node] + max(self.maximum[2 * node], self.maximum[2 * node + 1])

    def extrema(self) -> tuple[int, int]:
        return (self.minimum[1], self.maximum[1])


def _validate_cover(mesh: Mesh) -> None:
    """Exact integer sweep: every positive-area domain point has one owner."""
    nx, ny = mesh.extents_units
    ys = sorted({0, ny} | {v for c in mesh.cells for v in (c.iy, c.iy + c.size)})
    index = {y: i for i, y in enumerate(ys)}
    events = {0: [], nx: []}
    for c in mesh.cells:
        event = (index[c.iy], index[c.iy + c.size])
        events.setdefault(c.ix, []).append((event[0], event[1], 1))
        events.setdefault(c.ix + c.size, []).append((event[0], event[1], -1))
    tree = _CoverageTree(len(ys) - 1)
    previous_x = 0
    for x in sorted(events):
        if x > previous_x and tree.extrema() != (1, 1):
            raise ValueError(f"Mesh has a hole/overlap in x strip [{previous_x},{x}): coverage extrema {tree.extrema()}")
        for lo, hi, amount in events[x]:
            tree.add(lo, hi, amount)
        previous_x = x
    if previous_x != nx or tree.extrema() != (0, 0):
        raise ValueError("Coverage sweep did not close at the domain boundary")


def validate_mesh(mesh: Mesh, *, require_balance: bool = True,
                  check_cover: bool = True) -> dict[str, object]:
    """Validate geometry only; not a physical or FE-accuracy certificate."""
    nx, ny = mesh.extents_units
    area = sum(c.size * c.size for c in mesh.cells)
    if area != nx * ny:
        raise ValueError("Leaf areas do not equal the physical domain area")
    if check_cover:
        _validate_cover(mesh)
    pairs = face_neighbors(mesh)
    largest_ratio = 1
    for pair in pairs:
        large = max(pair.a.size, pair.b.size)
        small = min(pair.a.size, pair.b.size)
        largest_ratio = max(largest_ratio, large // small)
        if require_balance and large > 2 * small:
            raise ValueError(f"Face2:1 balance violated at {pair.key}")
    return {
        "scope": "GEOMETRY_ONLY_NO_PHYSICAL_ACCURACY_CLAIM",
        "leaf_count": len(mesh.cells),
        "extents_units": [nx, ny],
        "area_units_squared": area,
        "coverage_sweep_checked": bool(check_cover),
        "face_segments": len(pairs),
        "maximum_face_size_ratio": largest_ratio,
        "face_balance_required": bool(require_balance),
        "boundary_segments": len(boundary_faces(mesh)),
    }


def uniform_mesh(bounds_nm: Sequence[float], macro_nm: float,
                 quantum_nm: float = 1.0, *, max_leaf_cells: int = 20000) -> Mesh:
    _integer(max_leaf_cells, "leaf cap")
    if max_leaf_cells <= 0:
        raise ValueError("Leaf cap must be positive")
    bounds = tuple(float(x) for x in bounds_nm)
    if len(bounds) != 4:
        raise ValueError("Bounds must have four entries")
    quantum = float(quantum_nm)
    if not isfinite(quantum) or quantum <= 0:
        raise ValueError("Geometry quantum must be positive")
    size = _scaled_integer(float(macro_nm), quantum, "uniform macroedge")
    if not _power_of_two(size):
        raise ValueError("Uniform macroedge must be a dyadic quantum multiple")
    nx = _scaled_integer(bounds[1] - bounds[0], quantum, "x extent")
    ny = _scaled_integer(bounds[3] - bounds[2], quantum, "y extent")
    if nx <= 0 or ny <= 0 or nx % size or ny % size:
        raise ValueError("Uniform square leaves do not tile the domain")
    if (nx // size) * (ny // size) > max_leaf_cells:
        raise MemoryError("Uniform geometry exceeds the declared leaf cap")
    cells = tuple(Cell(x, y, size)
                  for y in range(0, ny, size) for x in range(0, nx, size))
    return Mesh(bounds, quantum, cells)


@dataclass(frozen=True)
class RefinementResult:
    mesh: Mesh
    requested_keys: tuple[tuple[int, int, int], ...]
    balance_added_keys: tuple[tuple[int, int, int], ...]
    parent_to_children: Mapping[tuple[int, int, int], tuple[tuple[int, int, int], ...]]

    def __post_init__(self) -> None:
        object.__setattr__(self, "requested_keys", tuple(self.requested_keys))
        object.__setattr__(self, "balance_added_keys", tuple(self.balance_added_keys))
        object.__setattr__(self, "parent_to_children", MappingProxyType(dict(self.parent_to_children)))

    def to_mapping(self) -> dict[str, object]:
        return {
            "mesh": mesh_to_mapping(self.mesh),
            "requested_keys": [list(k) for k in self.requested_keys],
            "balance_added_keys": [list(k) for k in self.balance_added_keys],
            "parent_to_children": [
                {"parent": list(parent), "children": [list(c) for c in descendants]}
                for parent, descendants in sorted(self.parent_to_children.items(), key=lambda item: morton_key(item[0]))
            ],
        }


def refine_marked(mesh: Mesh, marked_keys: Iterable[Sequence[int] | Cell], *,
                  min_macro_nm: float = 1.0, balance: bool = True,
                  max_leaf_cells: int = 20000) -> RefinementResult:
    """Split requested leaves once, then add only necessary2:1 balance splits.

    Marking is supplied by the estimator; this function never reads response,
    reference, frequency, or exact-error data.  Requested and balance-added
    parent keys are retained separately.  No coarsening, pinning, material
    change, or exterior fine-belt policy is applied.
    """
    validate_mesh(mesh, require_balance=False)
    _integer(max_leaf_cells, "leaf cap")
    if max_leaf_cells <= 0 or len(mesh.cells) > max_leaf_cells:
        raise MemoryError("Input geometry exceeds a positive declared leaf cap")
    minimum = _scaled_integer(float(min_macro_nm), mesh.quantum_nm, "minimum macroedge")
    if not _power_of_two(minimum):
        raise ValueError("Minimum macroedge must be a dyadic quantum multiple")
    if any(c.size < minimum for c in mesh.cells):
        raise ValueError("Input geometry already violates the registered minimum macroedge")
    original = mesh.by_key()
    marks = {cell_from_key(k).key for k in marked_keys}
    unknown = marks - original.keys()
    if unknown:
        raise KeyError(f"Marked keys are not current leaves: {sorted(unknown)}")
    requested = tuple(sorted(marks, key=morton_key))
    leaves = dict(original)
    parent_map = {}
    balance_added = set()

    def split(key: tuple[int, int, int]) -> None:
        c = leaves[key]
        if c.size // 2 < minimum:
            raise ValueError(f"Refinement of {key} would violate the registered minimum macroedge")
        descendants = children(c)
        del leaves[key]
        for d in descendants:
            if d.key in leaves:
                raise ValueError("Refinement would duplicate an existing leaf")
            leaves[d.key] = d
        parent_map[key] = tuple(d.key for d in descendants)
        if len(leaves) > max_leaf_cells:
            raise MemoryError("Refinement/balance geometry exceeds the declared leaf cap")

    for key in requested:
        split(key)
    if balance:
        while True:
            current = Mesh(mesh.bounds_nm, mesh.quantum_nm, tuple(leaves.values()))
            needed = set()
            for pair in face_neighbors(current):
                if pair.a.size > 2 * pair.b.size:
                    needed.add(pair.a.key)
                elif pair.b.size > 2 * pair.a.size:
                    needed.add(pair.b.key)
            if not needed:
                break
            for key in sorted(needed, key=morton_key):
                split(key)
                balance_added.add(key)
    result = Mesh(mesh.bounds_nm, mesh.quantum_nm, tuple(leaves.values()))
    validate_mesh(result, require_balance=balance)
    return RefinementResult(result, requested,
                            tuple(sorted(balance_added, key=morton_key)), parent_map)


def mesh_to_mapping(mesh: Mesh) -> dict[str, object]:
    return {
        "schema": "independent-dyadic-mesh-v1",
        "bounds_nm": list(mesh.bounds_nm),
        "quantum_nm": mesh.quantum_nm,
        "cells": [list(c.key) for c in mesh.cells],
        "cell_order": "Morton(ix,iy),size,iy,ix",
        "coordinate_units": "integer quantum_nm offsets from lower-left domain bound",
    }


def mesh_from_mapping(record: Mapping[str, object], *,
                      require_balance: bool = True) -> Mesh:
    if record.get("schema") != "independent-dyadic-mesh-v1":
        raise ValueError("Unsupported independent mesh schema")
    mesh = Mesh(tuple(record["bounds_nm"]), float(record["quantum_nm"]),
                tuple(cell_from_key(row) for row in record["cells"]))
    validate_mesh(mesh, require_balance=require_balance)
    return mesh


# JSON-safe aliases are deliberately plain functions; no files are read/written.
def mesh_to_dict(mesh: Mesh) -> dict[str, object]:
    return mesh_to_mapping(mesh)


def mesh_from_dict(record: Mapping[str, object], *,
                   require_balance: bool = True) -> Mesh:
    return mesh_from_mapping(record, require_balance=require_balance)
