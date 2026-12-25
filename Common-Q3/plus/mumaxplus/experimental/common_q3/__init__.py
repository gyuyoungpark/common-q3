"""Constrained-Q3 micromagnetics on a one-layer rectangular film."""

from .film import Q3Film
from .midpoint import Q3Midpoint
from .strip import Q3Strip

__all__ = ["Q3Film", "Q3Midpoint", "Q3Strip"]
