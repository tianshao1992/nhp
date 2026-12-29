"""线性多自由度系统的实 Fourier 坐标 / Linear dynamics in real Fourier coordinates.

θ = ωt,  x(θ) = a₀ + Σₕ [aₕ cos(hθ) + bₕ sin(hθ)].
每阶按 [aₕ, bₕ] 排列，保留直流正弦占位。The DC sine slot is a placeholder.
"""

from .adaptive import AdaptiveHB, AdaptiveResult, OrderCheck
from .balance import HarmonicBalance, HBConfig
from .collocation import TimeCollocation
from .linear import DynamicStiffness, is_finite, same_state, solve_linear
from .model import Model
from .receptance import (
    PortPrediction,
    newton_seed,
    predict_receptance,
    refine_reaction,
    solve_receptance,
)

__all__ = [
    "Model",
    "DynamicStiffness",
    "HBConfig",
    "HarmonicBalance",
    "TimeCollocation",
    "AdaptiveHB",
    "AdaptiveResult",
    "OrderCheck",
    "PortPrediction",
    "newton_seed",
    "predict_receptance",
    "refine_reaction",
    "solve_linear",
    "solve_receptance",
    "is_finite",
    "same_state",
]
