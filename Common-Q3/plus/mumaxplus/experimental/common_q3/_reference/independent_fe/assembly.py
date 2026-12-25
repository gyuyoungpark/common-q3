"""Independent constrained-Q3 exchange, moment, consistent mass and averages.

No archived basis/constraints/FE assembly is imported. Matrix-free demag and
the harmonic solver may be attached by a separately reviewed adapter; they
are not constructed here or on import. Numeric identity remains unexecuted.
"""
from __future__ import annotations
from numbers import Integral


class MomentPositivityError(ValueError):
    def __init__(self, record):
        super().__init__('Actual integrated moments are not positive; no repair')
        self.record = record


def _split_scalar_exchange_matrix(hx, hy, thickness_m, pieces):
    """Integrate A grad(Ni).grad(Nj) on exact constant-A subcells.

    This is the same element's Q3 basis on every subcell, not new spins or
    separately owned interface elements. Gauss4 is polynomial-exact in real
    arithmetic; its positive weights retain the positive exchange form.
    """
    import numpy as np
    from .basis import unit_basis
    points, weights = np.polynomial.legendre.leggauss(4)
    points, weights = (points+1.)/2., weights/2.
    result = np.zeros((16, 16), dtype=np.float64)
    for (ua, ub, va, vb), coefficient in pieces:
        vx, dx = unit_basis(ua+(ub-ua)*points)
        vy, dy = unit_basis(va+(vb-va)*points)
        gradient = np.empty((16, 16, 2), dtype=np.float64)
        volume = np.empty(16, dtype=np.float64)
        index = 0
        for iy in range(4):
            for ix in range(4):
                gradient[index, :, 0] = np.outer(vy[iy], dx[ix]).ravel()/hx
                gradient[index, :, 1] = np.outer(dy[iy], vx[ix]).ravel()/hy
                volume[index] = (weights[ix]*weights[iy]*hx*hy*thickness_m
                                 *(ub-ua)*(vb-va))
                index += 1
        result += coefficient*np.einsum('qid,qjd,q->ij', gradient, gradient, volume)
    return result


class Q3Model:
    degree = 3

    def __init__(self, mesh, material, *, state_cap=200000,
                 max_leaf_cells=20000, max_aux_cells=300000):
        import math
        import numpy as np
        from scipy import sparse
        from .basis import tensor_quadrature
        from .exchange_material_v1 import PositiveScalarExchange
        from .space import Q3Space
        self.mesh = mesh
        self.cells = tuple(mesh.cells)
        if len(self.cells) > int(max_leaf_cells):
            raise MemoryError('Independent FE leaf cap before assembly')
        self.A_J_per_m = float(material['A_J_per_m'])
        self.Ms_A_per_m = float(material['Ms_A_per_m'])
        self.thickness_m = float(material['thickness_m'])
        if not all(math.isfinite(x) and x > 0 for x in
                   [self.A_J_per_m, self.Ms_A_per_m, self.thickness_m]):
            raise ValueError('Positive finite A,Ms,thickness required')
        self.exchange_profile = PositiveScalarExchange.from_material(material, tuple(mesh.bounds_nm))
        self.exchange_material_metadata = self.exchange_profile.metadata()
        self.max_aux_cells = int(max_aux_cells)
        self.space = Q3Space(mesh, state_cap=state_cap)
        self.constraint = self.space.C
        self.C = self.constraint
        self.nodes_m = self.space.nodes_m
        self.all_nodes_m = self.space.all_nodes_m
        self.allnodes_m = self.all_nodes_m
        self.elements_all = self.space.elements_all
        self.element_connectivity = self.elements_all
        self.dependent_node_indices = self.space.dependent_node_indices
        self.element_bounds_nm = np.asarray([mesh.cell_bounds_nm(c) for c in self.cells], dtype=np.float64)
        self.element_bounds_m = self.element_bounds_nm*1e-9
        b = mesh.bounds_nm
        self.bounds_nm = np.asarray([[b[0], b[1]], [b[2], b[3]]], dtype=np.float64)
        self._element_index = {tuple(c.key): i for i, c in enumerate(self.cells)}
        self._local_operator_cache = {}
        self._element_operator_keys = []
        N, D, W, _ = tensor_quadrature(degree=3, order=4)
        nall = len(self.all_nodes_m)
        count = len(self.cells)*16*16
        rr = np.empty(count, dtype=np.int32)
        cc = np.empty(count, dtype=np.int32)
        kval = np.empty(count, dtype=np.float64)
        mval = np.empty(count, dtype=np.float64)
        Jall = np.zeros(nall, dtype=np.float64)
        for e, bounds in enumerate(self.element_bounds_m):
            hx, hy = float(bounds[1]-bounds[0]), float(bounds[3]-bounds[2])
            if self.exchange_profile.is_uniform:
                key = (hx, hy)
                pieces = None
            else:
                pieces = self.exchange_profile.unit_subcells(tuple(self.element_bounds_nm[e]))
                key = (hx, hy, pieces)
            self._element_operator_keys.append(key)
            if key not in self._local_operator_cache:
                dv = W*hx*hy*self.thickness_m
                grad = D/np.asarray([hx, hy])[None, None, :]
                if pieces is None:
                    # Preserve the original uniform-A numerical expression.
                    K = self.A_J_per_m*np.einsum('qid,qjd,q->ij', grad, grad, dv)
                elif len(pieces) == 1:
                    K = pieces[0][1]*np.einsum('qid,qjd,q->ij', grad, grad, dv)
                else:
                    K = _split_scalar_exchange_matrix(hx, hy, self.thickness_m, pieces)
                M = self.Ms_A_per_m*np.einsum('qi,qj,q->ij', N, N, dv)
                J = self.Ms_A_per_m*(N.T@dv)
                self._local_operator_cache[key] = (K, M, J)
            K, M, J = self._local_operator_cache[key]
            ids = self.elements_all[e]
            np.add.at(Jall, ids, J)
            sl = slice(e*256, (e+1)*256)
            rr[sl], cc[sl] = np.repeat(ids, 16), np.tile(ids, 16)
            kval[sl], mval[sl] = K.ravel(), M.ravel()
        self.K_all_J = sparse.coo_matrix((kval, (rr, cc)), shape=(nall, nall)).tocsr()
        self.mass_all_Am2 = sparse.coo_matrix((mval, (rr, cc)), shape=(nall, nall)).tocsr()
        self.J_all_Am2 = Jall
        C = self.constraint
        self.J_Am2 = np.asarray(C.T@Jall).ravel()
        if not np.all(np.isfinite(self.J_Am2)) or np.any(self.J_Am2 <= 0):
            bad = np.flatnonzero(~np.isfinite(self.J_Am2)|(self.J_Am2 <= 0))
            raise MomentPositivityError({'indices':bad[:20].tolist(), 'count':len(bad),
                                        'minimum_Am2':float(np.nanmin(self.J_Am2)), 'repaired':False})
        Kraw = (C.T@self.K_all_J@C).tocsr()
        Mraw = (C.T@self.mass_all_Am2@C).tocsr()
        kscale = max(float(np.max(np.abs(Kraw.data), initial=0.0)), np.finfo(float).tiny)
        mscale = max(float(np.max(np.abs(Mraw.data), initial=0.0)), np.finfo(float).tiny)
        self.condensed_K_asymmetry_relative = float(np.max(np.abs((Kraw-Kraw.T).data), initial=0.0)/kscale)
        self.condensed_M_asymmetry_relative = float(np.max(np.abs((Mraw-Mraw.T).data), initial=0.0)/mscale)
        self.K_J = ((Kraw+Kraw.T)*0.5).tocsr()
        self.mass_consistent_Am2 = ((Mraw+Mraw.T)*0.5).tocsr()
        self.M_m3 = self.mass_consistent_Am2/self.Ms_A_per_m
        self.metadata = {
            'space':'Independent Cartesian constrained Q3/GLL',
            'basis_and_constraint_code_shared_with_candidate':False,
            'leaf_cells':len(self.cells), 'independent_states':len(self.nodes_m),
            'all_nodes':nall, 'source_geometry_quadrature_shared_only_if_adapter_declares_it':True,
            'quadrature_exchange_mass_moment':4,
            'exchange_material':self.exchange_material_metadata,
            'exchange_cache':'Element physical widths plus exact coefficient-distribution subcells; original width-only key for uniform A',
            'exchange_energy':'One sum_components s.T K(A) s; no separate material-face or buffer term',
            'P_integration':'Independent polynomial antiderivative over physical cuboid/element intersections',
            'J_definition':'Ms integral effective basis; independent direct moment quadrature; no mass redistribution',
            'K_floating_evaluation':'(Kraw+Kraw.T)/2 declared before future comparison; no row-sum or eigenvalue repair',
            'condensed_K_raw_asymmetry_relative':self.condensed_K_asymmetry_relative,
            'condensed_M_raw_asymmetry_relative':self.condensed_M_asymmetry_relative,
            'constraint_metadata':dict(self.space.metadata),
            'unit_length_scope':'Independent spins only; reconstructed/auxiliary fields not normalized'}

    def local_element_operators(self, element):
        e = int(element) if isinstance(element, Integral) else self._element_index[tuple(getattr(element, 'key', element))]
        return self._local_operator_cache[self._element_operator_keys[e]]

    def iter_quadrature_geometry(self, order=4, chunk_cells=64):
        import numpy as np
        from .basis import tensor_quadrature
        if int(chunk_cells) != chunk_cells or int(chunk_cells) < 1:
            raise ValueError('Positive integer chunk size required')
        N, D, W, uv = tensor_quadrature(degree=3, order=order)
        for first in range(0, len(self.cells), int(chunk_cells)):
            last = min(first+int(chunk_cells), len(self.cells))
            bounds = self.element_bounds_m[first:last]
            widths = np.column_stack((bounds[:,1]-bounds[:,0], bounds[:,3]-bounds[:,2]))
            origins = np.column_stack((bounds[:,0], bounds[:,2]))
            points = origins[:,None,:]+widths[:,None,:]*uv[None,:,:]
            gradient = D[None,:,:,:]/widths[:,None,None,:]
            volume = widths.prod(axis=1)[:,None]*self.thickness_m*W[None,:]
            yield first, last, N, gradient, volume, points

    def field_load_J(self, field_T, order=16):
        import numpy as np
        if not callable(field_T):
            v = np.asarray(field_T, dtype=np.float64)
            if v.shape == (3,) and np.all(np.isfinite(v)):
                return self.J_Am2[:,None]*v[None,:]
        load = np.zeros((len(self.all_nodes_m),3), dtype=np.float64)
        for first,last,N,_,volume,points in self.iter_quadrature_geometry(order):
            value = field_T(points) if callable(field_T) else field_T
            value = np.broadcast_to(np.asarray(value,dtype=np.float64), (*volume.shape,3))
            if not np.all(np.isfinite(value)):
                raise ValueError('Nonfinite applied field')
            local = self.Ms_A_per_m*np.einsum('qi,eq,eqc->eic',N,volume,value)
            np.add.at(load,self.elements_all[first:last].ravel(),local.reshape(-1,3))
        return np.asarray(self.constraint.T@load)

    def external_Bz_load_J(self, Bz_T, order=16):
        import math
        import numpy as np
        if not callable(Bz_T) and np.asarray(Bz_T).ndim == 0:
            if not math.isfinite(float(Bz_T)):
                raise ValueError('Nonfinite constant Bz')
            return self.J_Am2*float(Bz_T)
        def field(points):
            bz = Bz_T(points) if callable(Bz_T) else Bz_T
            value = np.zeros((*points.shape[:-1],3),dtype=np.float64)
            value[...,2] = bz
            return value
        return self.field_load_J(field,order)[:,2]

    def cell_average_matrix(self, auxcell_nm, *, return_metadata=False):
        """Exact polynomial cuboid averages in y-outer/x-fast physical order.

        Element/auxiliary intersections are integrated independently. Aux cells
        may cross leaf boundaries; contributions add before trace condensation.
        No averages are renormalized, and no auxiliary spin/moment is introduced.
        """
        import math
        import numpy as np
        from scipy import sparse
        from .basis import unit_interval_integrals
        size = np.asarray(auxcell_nm,dtype=np.float64)
        if size.ndim == 0:
            size = np.repeat(size,2)
        if size.shape != (2,) or not np.all(np.isfinite(size)) or np.any(size <= 0):
            raise ValueError('Finite positive scalar/pair auxiliary spacing required')
        lengths = self.bounds_nm[:,1]-self.bounds_nm[:,0]
        counts = np.rint(lengths/size).astype(np.int64)
        if np.any(counts < 1) or np.max(np.abs(lengths/size-counts)) > 1e-10:
            raise ValueError('Auxiliary grid must partition complete physical body')
        nx,ny = map(int,counts)
        if nx*ny > self.max_aux_cells:
            raise MemoryError('Auxiliary cap exceeded before P allocation')
        xmin,ymin = self.bounds_nm[:,0]
        ranges = []
        for e,b in enumerate(self.element_bounds_nm):
            ix0 = max(0,int(math.floor((b[0]-xmin)/size[0])))
            ix1 = min(nx,int(math.ceil((b[1]-xmin)/size[0])))
            iy0 = max(0,int(math.floor((b[2]-ymin)/size[1])))
            iy1 = min(ny,int(math.ceil((b[3]-ymin)/size[1])))
            ranges.append((e,ix0,ix1,iy0,iy1))
        # Allocate bounded numeric COO buffers, not millions of Python scalar
        # objects. Empty floating-boundary intersections are skipped below;
        # this is an upper allocation bound rather than row-weight repair.
        upper = 16*sum((ix1-ix0)*(iy1-iy0) for _,ix0,ix1,iy0,iy1 in ranges)
        rows = np.empty(upper,dtype=np.int32)
        columns = np.empty(upper,dtype=np.int32)
        values = np.empty(upper,dtype=np.float64)
        offset = 0
        for e,ix0,ix1,iy0,iy1 in ranges:
            b = self.element_bounds_nm[e]
            hx,hy = b[1]-b[0],b[3]-b[2]
            for iy in range(iy0,iy1):
                ya,yz = max(b[2],ymin+iy*size[1]),min(b[3],ymin+(iy+1)*size[1])
                if yz <= ya:
                    continue
                ay = unit_interval_integrals((ya-b[2])/hy,(yz-b[2])/hy)
                for ix in range(ix0,ix1):
                    xa,xz = max(b[0],xmin+ix*size[0]),min(b[1],xmin+(ix+1)*size[0])
                    if xz <= xa or yz <= ya:
                        continue
                    ax = unit_interval_integrals((xa-b[0])/hx,(xz-b[0])/hx)
                    average = np.outer(ay,ax).ravel()*hx*hy/(size[0]*size[1])
                    row = iy*nx+ix
                    sl = slice(offset,offset+16)
                    rows[sl] = row
                    columns[sl] = self.elements_all[e]
                    values[sl] = average
                    offset += 16
        Pall = sparse.coo_matrix((values[:offset],(rows[:offset],columns[:offset])),
            shape=(nx*ny,len(self.all_nodes_m))).tocsr()
        P = (Pall@self.constraint).tocsr()
        xx = (xmin+(np.arange(nx)+0.5)*size[0])*1e-9
        yy = (ymin+(np.arange(ny)+0.5)*size[1])*1e-9
        centers = np.column_stack((np.tile(xx,ny),np.repeat(yy,nx),np.zeros(nx*ny)))
        geometry = {'bounds_nm':[float(v) for v in self.mesh.bounds_nm],
                    'cell_size_m':[float(size[0]*1e-9),float(size[1]*1e-9),self.thickness_m],
                    'shape_yx':[ny,nx], 'centers_m':centers,
                    'row_order':'y-outer,x-fast',
                    'cuboid_volume_m3':float(size[0]*size[1]*1e-18*self.thickness_m),
                    'independent_auxiliary_spins_or_moments':False}
        self.last_auxiliary_average_all = Pall
        self.last_auxiliary_grid = geometry
        return (P,geometry) if return_metadata else P


def assemble_model(mesh, material, **limits):
    return Q3Model(mesh,material,**limits)
