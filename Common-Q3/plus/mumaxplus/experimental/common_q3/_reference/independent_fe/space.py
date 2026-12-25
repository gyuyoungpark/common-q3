"""Independent conforming Q3 trace constraints and represented-field evaluation.

No candidate basis/constraint code is imported. Node identities are exact pairs
of rational coefficients in a+b/sqrt(5), in the mesh's integer quantum frame.
No numerical/model routine is called on import.
"""
from __future__ import annotations
from fractions import Fraction
from numbers import Integral


def _axis_node_keys(origin, size):
    a, half = Fraction(int(origin)), Fraction(int(size), 2)
    return ((a, Fraction(0)), (a+half, -half),
            (a+half, half), (a+2*half, Fraction(0)))


def _axis_value(key):
    import math
    return float(key[0])+float(key[1])/math.sqrt(5.0)


def _key_order(key):
    return (_axis_value(key[1]), _axis_value(key[0]), key)


class Q3Space:
    """Q3/GLL scalar space on an independently generated dyadic mesh.

    C maps independent scalar nodal values to every unconstrained local/global
    value. Dependent values are not normalized. Any inconsistent trace graph,
    recursion cycle or partition failure raises; no coefficient repair occurs.
    """
    degree = 3

    def __init__(self, mesh, *, state_cap=200000,
                 partition_tolerance=1e-12, trace_tolerance=1e-11):
        import numpy as np
        from scipy import sparse
        from .basis import unit_basis
        from .mesh import face_neighbors, validate_mesh
        self.mesh = mesh
        self.mesh_validation = validate_mesh(mesh,require_balance=True,check_cover=True)
        self.cells = tuple(mesh.cells)
        self._cell_by_key = {tuple(c.key): c for c in self.cells}
        if len(self._cell_by_key) != len(self.cells):
            raise ValueError('Duplicate leaf-cell key')
        local_keys = []
        allkeys = set()
        for cell in self.cells:
            x = _axis_node_keys(cell.ix, cell.size)
            y = _axis_node_keys(cell.iy, cell.size)
            row = tuple((xi, yj) for yj in y for xi in x)
            local_keys.append(row)
            allkeys.update(row)
        self.all_node_keys = tuple(sorted(allkeys, key=_key_order))
        lookup = {key: i for i, key in enumerate(self.all_node_keys)}
        self.element_connectivity = np.asarray(
            [[lookup[k] for k in row] for row in local_keys], dtype=np.int64)
        self.elements_all = self.element_connectivity
        self._element_index = {tuple(cell.key): e for e, cell in enumerate(self.cells)}

        def face_local_ids(cell, axis, coordinate):
            if axis == 0:
                if coordinate == cell.ix:
                    return tuple(4*j for j in range(4))
                if coordinate == cell.ix+cell.size:
                    return tuple(4*j+3 for j in range(4))
            elif axis == 1:
                if coordinate == cell.iy:
                    return tuple(range(4))
                if coordinate == cell.iy+cell.size:
                    return tuple(12+i for i in range(4))
            raise ValueError('Neighbor interface is not a cell face')

        proposals = {}
        for face in face_neighbors(mesh):
            left, right = face.a, face.b
            if left.size == right.size:
                continue
            coarse, fine = (left, right) if left.size > right.size else (right, left)
            if coarse.size != 2*fine.size:
                raise ValueError('Independent Q3 trace construction requires face2:1 balance')
            ce, fe = self._element_index[tuple(coarse.key)], self._element_index[tuple(fine.key)]
            masters = tuple(int(self.elements_all[ce, i])
                            for i in face_local_ids(coarse, face.axis, face.coordinate))
            for local in face_local_ids(fine, face.axis, face.coordinate):
                child = int(self.elements_all[fe, local])
                if child in masters:
                    continue
                axis_key = self.all_node_keys[child][1 if face.axis == 0 else 0]
                origin = coarse.iy if face.axis == 0 else coarse.ix
                u = (_axis_value(axis_key)-origin)/coarse.size
                weights = unit_basis([u])[0][0]
                rule = tuple((master, float(weight)) for master, weight in zip(masters, weights)
                             if float(weight) != 0.0)
                proposals.setdefault(child, []).append((coarse.size, tuple(coarse.key), rule))
        raw = {node: sorted(rules, key=lambda t: (-t[0], t[1]))[0][2]
               for node, rules in proposals.items()}
        self.independent_node_indices = np.asarray(
            [i for i in range(len(self.all_node_keys)) if i not in raw], dtype=np.int64)
        if len(self.independent_node_indices) > int(state_cap):
            raise MemoryError('Independent Q3 state cap exceeded before physical assembly')
        self.dependent_node_indices = np.asarray(sorted(raw), dtype=np.int64)
        free_index = {int(node): i for i, node in enumerate(self.independent_node_indices)}
        memo, active = {}, set()

        def expand(node):
            if node in memo:
                return memo[node]
            if node in active:
                raise ValueError('Hanging-trace constraint cycle')
            if node not in raw:
                memo[node] = {free_index[node]: 1.0}
                return memo[node]
            active.add(node)
            row = {}
            for master, weight in raw[node]:
                for column, value in expand(master).items():
                    row[column] = row.get(column, 0.0)+weight*value
            active.remove(node)
            memo[node] = {i: v for i, v in row.items() if v != 0.0}
            return memo[node]

        rr, cc, vv = [], [], []
        for node in range(len(self.all_node_keys)):
            for column, value in sorted(expand(node).items()):
                rr.append(node); cc.append(column); vv.append(value)
        self.C = sparse.coo_matrix((vv, (rr, cc)), shape=(len(self.all_node_keys), len(free_index))).tocsr()
        self.constraint = self.C
        partition_error = float(np.max(np.abs(np.asarray(self.C.sum(axis=1)).ravel()-1.0), initial=0.0))
        if partition_error > float(partition_tolerance):
            raise ValueError('Independent constraints fail partition of unity; no normalization repair')
        competing_error = 0.0
        for node, rules in proposals.items():
            expected = expand(node)
            for _, _, rule in rules:
                other = {}
                for master, weight in rule:
                    for column, value in expand(master).items():
                        other[column] = other.get(column, 0.0)+weight*value
                competing_error = max(competing_error, max(
                    (abs(expected.get(c, 0.0)-other.get(c, 0.0))
                     for c in set(expected)|set(other)), default=0.0))
        if competing_error > float(trace_tolerance):
            raise ValueError('Incompatible coarse-face trace constraints; no master substitution')
        bounds = tuple(float(v) for v in mesh.bounds_nm)
        if len(bounds) != 4:
            raise ValueError('Mesh bounds must be xmin,xmax,ymin,ymax')
        q = float(mesh.quantum_nm)
        self.all_nodes_m = np.asarray([
            [(bounds[0]+q*_axis_value(k[0]))*1e-9,
             (bounds[2]+q*_axis_value(k[1]))*1e-9]
            for k in self.all_node_keys], dtype=np.float64)
        self.allnodes_m = self.all_nodes_m
        self.nodes_m = self.all_nodes_m[self.independent_node_indices].copy()
        self.metadata = {'construction': 'Independent algebraic-node Q3 coarse-trace interpolation',
                         'mesh_validation':dict(self.mesh_validation),
                         'partition_max_absolute': partition_error,
                         'competing_trace_max_absolute': competing_error,
                         'coefficient_or_row_repair': False,
                         'independent_states': len(free_index), 'all_nodes': len(self.all_node_keys)}
        self._sizes = tuple(sorted({c.size for c in self.cells}))

    def element_constraint(self, element):
        e = int(element) if isinstance(element, Integral) else self._element_index[tuple(getattr(element, 'key', element))]
        return self.C[self.elements_all[e], :].tocsr()

    def _containing_cell(self, x, y, tolerance):
        import math
        for size in self._sizes:
            ix, iy = math.floor(x/size)*size, math.floor(y/size)*size
            # Physical coordinates obtained through m/nm conversion may sit
            # just below a lattice boundary, including the lower domain edge.
            # Search the adjacent interval on BOTH sides within the declared
            # geometry tolerance; do not change the coordinate or field row.
            xs, ys = [ix], [iy]
            if abs(x-ix) <= tolerance:
                xs.append(ix-size)
            if abs(x-(ix+size)) <= tolerance:
                xs.append(ix+size)
            if abs(y-iy) <= tolerance:
                ys.append(iy-size)
            if abs(y-(iy+size)) <= tolerance:
                ys.append(iy+size)
            for by in ys:
                for bx in xs:
                    cell = self._cell_by_key.get((bx, by, size))
                    if cell is not None and (bx-tolerance <= x <= bx+size+tolerance
                                             and by-tolerance <= y <= by+size+tolerance):
                        return cell
        raise ValueError('Point outside independent mesh coverage')

    def evaluate_matrix(self, points_m):
        """Sparse represented-field map at common physical points.

        Internal face points may use either adjacent trace because C enforces
        the same polynomial trace. No interpolation result is renormalized.
        This is also the physical coarse-to-enriched prolongation builder.
        """
        import numpy as np
        from scipy import sparse
        from .basis import tensor_values
        points = np.asarray(points_m, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2 or not np.all(np.isfinite(points)):
            raise ValueError('Finite (N,2) physical coordinates required')
        b = self.mesh.bounds_nm
        quantum = float(self.mesh.quantum_nm)
        lattice = (points*1e9-np.asarray([b[0], b[2]]))/quantum
        extent = max((b[1]-b[0])/quantum, (b[3]-b[2])/quantum, 1.0)
        tolerance = 128.0*np.finfo(float).eps*extent
        rows, cols, values = [], [], []
        for k, (x, y) in enumerate(lattice):
            cell = self._containing_cell(float(x), float(y), tolerance)
            e = self._element_index[tuple(cell.key)]
            point = [[(x-cell.ix)/cell.size, (y-cell.iy)/cell.size]]
            weights = tensor_values(point)[0]
            for node, weight in zip(self.elements_all[e], weights):
                if float(weight) != 0.0:
                    rows.append(k); cols.append(int(node)); values.append(float(weight))
        evaluation_all = sparse.coo_matrix((values, (rows, cols)),
            shape=(len(points), len(self.all_node_keys))).tocsr()
        return (evaluation_all@self.C).tocsr()

    evaluation_matrix = evaluate_matrix
