"""延拓与折点 / Connected branches, isolated loops and folds."""

from .amplitude import AmplitudeTangent, correct_amplitude
from .arclength import ArcLengthSolver
from .branch import Sweep, SweepLimit
from .fold import correct_fold, refine_turn, turn_gradient, turn_sections
from .frequency import FrequencySweep
from .parameter import ParameterGrid, ParameterSweep

__all__ = [
    "AmplitudeTangent",
    "ArcLengthSolver",
    "FrequencySweep",
    "ParameterSweep",
    "ParameterGrid",
    "Sweep",
    "SweepLimit",
    "correct_amplitude",
    "correct_fold",
    "refine_turn",
    "turn_gradient",
    "turn_sections",
]
