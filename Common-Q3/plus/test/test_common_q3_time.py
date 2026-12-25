"""Regression tests for complex shifted Q3 solves, with no GPU field evaluations."""

from types import SimpleNamespace
import unittest

import numpy as np
from scipy import sparse

from mumaxplus.experimental.common_q3.gauss8_linear import HighGauss, tableau
from mumaxplus.experimental.common_q3.native import MuMaxAuxiliaryDemag


class Q3TimeTests(unittest.TestCase):
    def test_complex_action_preserves_quadrature(self):
        operator = object.__new__(MuMaxAuxiliaryDemag)
        operator._projection = sparse.csr_matrix([[1., 0.], [0.2, 0.8], [0., 1.]])
        operator._ms = 2.
        operator._volume = .125
        operator.real_calls = operator.complex_calls = 0
        kernel = np.array([[1., .2, .3], [.2, 1., .1], [.3, .1, 1.]])

        def field(real_averages):
            self.assertFalse(np.iscomplexobj(real_averages))
            return -(kernel @ real_averages)

        operator._auxiliary_field = field
        z = np.array([[.3 + .1j, 0., .8j], [-.5, -.7j, .9]])
        expected = .25 * operator._projection.T @ kernel @ operator._projection @ z
        np.testing.assert_allclose(operator.full_static_action(z), expected, atol=1e-15)
        self.assertEqual((operator.real_calls, operator.complex_calls), (2, 1))

    def test_shifted_update_agrees_with_dense_tableau(self):
        rng = np.random.default_rng(1625)
        factor = rng.normal(size=(6, 6))
        H = factor.T @ factor + np.eye(6)
        identity = sparse.eye(3, format="csr")
        R = sparse.bmat([[None, -identity], [identity, None]], format="csr")
        wave = SimpleNamespace(n=3, R=R, hess=lambda z: H @ z,
                               gamma_ps=.176, alpha=lambda _: np.zeros(3),
                               film=SimpleNamespace(exchange_white=identity),
                               normal=np.ones(3),
                               plan={"gate":{"relative_linear_solve_residual":1e-10}})
        dt = .05
        stepper = HighGauss(wave, dt, False)
        A, weights, *_ = tableau()
        generator = wave.gamma_ps * (R @ H)
        reference = rng.normal(size=6)
        state = reference.copy()
        for _ in range(3):
            rhs = np.tile(reference, 4)
            stages = np.linalg.solve(np.eye(24) - dt*np.kron(A, generator), rhs)
            reference += dt * generator @ (weights @ stages.reshape(4, 6))
            state, loss = stepper.update(state)
            self.assertIsNone(loss)
            np.testing.assert_allclose(state, reference, atol=2e-11, rtol=2e-11)
