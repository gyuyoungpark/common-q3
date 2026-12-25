"""Additional algebra-only checks for the short-step and reuse options."""
import unittest
from types import SimpleNamespace

import numpy as np
from scipy import sparse

from mumaxplus.experimental.common_q3.midpoint import Q3Midpoint
from mumaxplus.experimental.common_q3.repeated import LastActionFilm
from mumaxplus.experimental.common_q3.short_step import ShortStepMidpoint


def fixture():
    film = object.__new__(LastActionFilm)
    film._previous = film._result = None
    film.reused = 0
    j = np.array([1., 2.])
    film._model = SimpleNamespace(J_Am2=j)
    film._shape = (2, 3)
    film._exchange = sparse.csr_matrix([[.3, -.3], [-.3, .3]])
    d = sparse.csr_matrix([[0., .06], [-.06, 0.]])
    film._dmi = (d, -.7*d)
    film._dipole = SimpleNamespace(full_static_action=lambda x: .25*x + .01*x[::-1])
    film._bias = j[:, None]*np.array([0., .8, 0.])
    return film


class ShortStepTests(unittest.TestCase):
    def test_cache_owns_arguments_and_output(self):
        film = fixture()
        x = np.zeros((2,3))
        x[1,2] = 1.
        value = film._gradient(x)
        expected = value.copy()
        value.fill(99.)
        np.testing.assert_array_equal(film._gradient(x.copy()), expected)
        self.assertEqual(film.reused, 1)
        x[0,1] = -0.
        film._gradient(x)
        self.assertEqual(film.reused, 1)
        x[0,1] = 1.
        self.assertFalse(np.array_equal(film._gradient(x), expected))
        self.assertEqual(film.reused, 1)

    def test_short_steps_agree_with_gmres(self):
        q = np.tile([0., 1., 0.], (2, 1))
        for damping in (0., .02):
            options = dict(gamma_rad_s_T=1.76e11, alpha=damping, dt_ps=.005)
            original = Q3Midpoint(fixture(), q, **options)
            alternate = ShortStepMidpoint(fixture(), q, **options)
            u = v = np.zeros_like(q)
            for _ in range(8):
                u = original.advance_offset(u)[0]
                v = alternate.advance_offset(v)[0]
                np.testing.assert_allclose(v,u,atol=1e-15,rtol=0.)
            self.assertGreater(alternate.linear_iterations, 0)
            self.assertLessEqual(alternate.linear_max, 1e-11)

    def test_bad_preconditioner_stops_without_fallback(self):
        q = np.tile([0., 1., 0.], (2, 1))
        method = ShortStepMidpoint(fixture(), q, gamma_rad_s_T=1.76e11,
                                   alpha=0., dt_ps=.005)
        method.factor = sparse.csr_matrix((6, 6))
        with self.assertRaises(FloatingPointError):
            method.advance_offset(np.zeros_like(q))


if __name__ == "__main__":
    unittest.main()
