"""多解发现 / Generate and verify candidate roots at a section."""

from .deflation import DeflationPole, deflate
from .homotopy import homotopy
from .multistart import multistart, stratified_starts
from .polynomial import CubicSearch

__all__ = ["CubicSearch", "multistart", "stratified_starts", "deflate", "DeflationPole", "homotopy"]
