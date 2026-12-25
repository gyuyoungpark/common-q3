"""Single-entry exact reuse for a fixed Q3Film. One owner per film."""
import numpy as np
from .film import Q3Film


class LastActionFilm(Q3Film):
    """Reuse only an identical immediately repeated linear field argument.

    For a static model the endpoint in an energy evaluation is frequently
    the initial state in the next predictor. A Krylov residual check can
    also repeat the final matrix application. Save both arguments and
    results by value. No field or derivative is interpolated. This object
    has one owner and fixed model data throughout its lifetime.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._previous = None
        self._result = None
        self.reused = 0

    def _gradient(self, spins):
        a = np.ascontiguousarray(spins)
        if (self._previous is not None and a.shape == self._previous.shape
                and a.dtype == self._previous.dtype
                and np.array_equal(a.view(np.uint8), self._previous.view(np.uint8))):
            self.reused += 1
            return self._result.copy()
        value = super()._gradient(spins)
        self._previous = a.copy()
        self._result = value.copy()
        return value
