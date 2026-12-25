"""Dense and analytic regression tests for the opt-in Q3 midpoint method."""
from types import SimpleNamespace
import unittest

import numpy as np
from scipy import sparse
from scipy.optimize import root

from mumaxplus.experimental.common_q3 import Q3Film, Q3Midpoint


def example(no_interactions=False):
    # A 3-spin algebra fixture, not a finite-strip accuracy reference.
    f = object.__new__(Q3Film)
    j = np.array([1., .7, 1.2])
    f._model = SimpleNamespace(J_Am2=j)
    f._shape = (3, 3)
    a = 0. if no_interactions else .2
    f._exchange = sparse.csr_matrix(a*np.array([[1.,-1.,0.], [-1.,2.,-1.], [0.,-1.,1.]]))
    dx = sparse.csr_matrix(a*np.array([[0.,1.,0.],[-1.,0.,1.],[0.,-1.,0.]]))
    f._dmi = (dx, -.5*dx)
    f._dipole = SimpleNamespace(full_static_action=lambda s: a*(s + .3*np.sum(s,axis=0)))
    f._bias = j[:, None]*np.array([0.,0.,.8])
    return f


class MidpointTests(unittest.TestCase):
    def setUp(self):
        self.q = np.tile(np.array([0.,0.,1.]),(3,1))
        self.s = np.array([[1.,2.,3.],[2.,3.,0.],[-4.,2.,1.]])
        self.s /= np.linalg.norm(self.s, axis=1)[:,None]

    def test_exact_cayley_rotation(self):
        method = Q3Midpoint(example(True),self.q,gamma_rad_s_T=1.e12,alpha=0.,dt_ps=.1)
        x = self.s.copy()
        for _ in range(5):
            x, *_ = method.advance(x)
        theta = 10*np.arctan(.04)
        exact = (self.s[:,0]+1j*self.s[:,1])*np.exp(1j*theta)
        np.testing.assert_allclose(x[:,0]+1j*x[:,1],exact,atol=2e-14,rtol=0.)
        np.testing.assert_allclose(x[:,2],self.s[:,2],atol=1e-15,rtol=0.)

    def test_damped_dense_root_and_work(self):
        f = example()
        method = Q3Midpoint(f,self.q,gamma_rad_s_T=1.e12,alpha=.05,dt_ps=.1)
        def residual(v):
            m = (v.reshape(3,3)+self.s)/2
            return v-self.s.ravel()-1e-13*f.llg_rhs(m,gamma_rad_s_T=1.e12,alpha=.05).ravel()
        expected = root(residual,self.s.ravel(),tol=1e-12)
        self.assertLess(np.linalg.norm(expected.fun),1e-12)
        y,b,r,_ = method.advance(self.s)
        np.testing.assert_allclose(y.ravel(),expected.x,atol=1e-12,rtol=0.)
        self.assertLess(np.max(abs(r)),1e-13)
        energy_drop = f.energy_and_field(self.s)[0]-f.energy_and_field(y)[0]
        loss = -method.scale*.05*(method.J@np.sum(np.cross(.5*(y+self.s),b)**2,axis=1))
        self.assertGreater(loss,0.)
        self.assertAlmostEqual(energy_drop,loss,places=13)
        self.assertAlmostEqual(method.excess_J(y-self.q),f.energy_and_field(y)[0]
                               - f.energy_and_field(self.q)[0],places=13)

    def test_parameters_and_unit_endpoints(self):
        f = example()
        for alpha,dt in ((-.1,.2),(0.,0.),(0.,np.inf),(np.nan,.1)):
            with self.assertRaises(ValueError):
                Q3Midpoint(f,self.q,gamma_rad_s_T=1.e12,alpha=alpha,dt_ps=dt)
        m = Q3Midpoint(f,self.q,gamma_rad_s_T=1.e12,alpha=.02,dt_ps=.01)
        for a in (self.q,self.q[:-1],np.zeros_like(self.q,dtype=complex)):
            with self.assertRaises(ValueError):
                m.advance_offset(a)
        with self.assertRaises(ValueError):
            m.advance(np.zeros_like(self.q))


if __name__=="__main__":
    unittest.main()
