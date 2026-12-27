"""按实测选择同一切线方程的求解器 / Optional, per-balance CPU or Warp GMRES."""

from dataclasses import dataclass
from numbers import Real
from statistics import median
from time import perf_counter_ns
from types import MappingProxyType
from weakref import ref

import numpy as np
from scipy.linalg import norm


@dataclass(frozen=True)
class JenkinsChoice:
    """Wall-clock medians including independent verification, excluding warm-up."""

    backend: str
    cpu_ms: float | None
    warp_ms: float | None
    rtol: float
    failures: tuple[str, ...]


class JenkinsPolicy:
    """Choose a solver on the first nonzero RHS in each direction.

    Pass a fresh policy to each WarpJenkinsBalance. The first call pays for one
    warm-up and repeat timed solves per backend. Keep Warp unless the CPU saves
    more than margin of the Warp time. Reset after changes in load or contact
    regime. Forward and transpose choices are independent. Only solver choice
    is reused, never the tangent or solution. Use serially within one balance.
    """

    def __init__(self, *, repeat=3, margin=0.1):
        if type(repeat) is not int or repeat < 1:
            raise ValueError("Require a positive integer repeat count")
        if isinstance(margin, bool) or not isinstance(margin, Real) or not 0 <= margin < 1:
            raise ValueError("Require 0 <= margin < 1")
        self.repeat = repeat
        self.margin = float(margin)
        self._choices = {}
        self._owner = None

    def bind(self, balance):
        """Prevent timings from migrating between frequencies, models or devices."""
        if self._owner is not None and self._owner() is not balance:
            raise ValueError("Use a separate JenkinsPolicy for each balance")
        self._owner = ref(balance)

    @property
    def choices(self):
        """Current decisions indexed by transpose (False for Newton, True for adjoint)."""
        return MappingProxyType(self._choices)

    def reset(self):
        """Forget both directions without detaching the policy from its balance."""
        self._choices.clear()

    def solve(self, host, warp_solve, rhs, *, transpose=False, rtol=1e-10):
        """Dispatch on the same linearization and verify every physical-scale solution."""
        b = np.asarray(rhs)
        if (
            b.shape != host.residual.shape
            or b.dtype.kind not in "iuf"
            or not np.isfinite(b).all()
            or not isinstance(transpose, (bool, np.bool_))
            or not isinstance(rtol, Real)
            or not 0 < rtol < 1
        ):
            raise ValueError(
                "Use a finite real RHS shaped like q, a boolean transpose and 0 < rtol < 1"
            )
        b = np.asarray(b, dtype=float)
        scale = norm(b.ravel())
        if scale == 0:
            return np.zeros_like(b)
        if not np.isfinite(scale) or scale < np.finfo(float).tiny:
            raise ValueError("Rescale the right-hand side")
        op = host.jacobian.T if transpose else host.jacobian
        solvers = {"cpu": host.solve, "warp": warp_solve}

        def checked(name):
            # Both callbacks normalize internally and return synchronous host arrays.
            x = np.asarray(solvers[name](b.copy(), transpose=transpose, rtol=rtol))
            if x.shape != b.shape or x.dtype.kind not in "iuf":
                raise ArithmeticError("Invalid tangent solution")
            with np.errstate(over="ignore", invalid="ignore"):
                result = x.astype(float, copy=False)
                if not np.isfinite(result).all():
                    raise ArithmeticError("Nonfinite tangent solution")
                defect = op @ result.ravel() - b.ravel()
            if not norm(defect, check_finite=False) / scale <= 2 * rtol:
                raise ArithmeticError("Failed independent tangent residual")
            return result

        failures = {}
        choice = self._choices.get(transpose)
        if choice is not None and choice.rtol == rtol:
            try:
                return checked(choice.backend)
            except ArithmeticError as exc:
                failures[choice.backend] = str(exc)
        self._choices.pop(transpose, None)

        samples = {"cpu": [], "warp": []}
        answers = {}
        for trial in range(self.repeat + 1):
            for name in reversed(solvers) if trial % 2 else solvers:
                if name in failures:
                    continue
                try:
                    start = perf_counter_ns()
                    answers[name] = checked(name)
                    elapsed = (perf_counter_ns() - start) * 1e-6
                    if not 0 < elapsed < np.inf:
                        raise ArithmeticError("Invalid timing")
                    if trial:
                        samples[name].append(elapsed)
                except ArithmeticError as exc:
                    failures[name] = str(exc)
            if len(failures) == 2:
                raise ArithmeticError(f"No verified tangent solver: {failures}")

        cpu, warp = (None if key in failures else median(samples[key]) for key in solvers)
        use_cpu = warp is None or (cpu is not None and cpu < (1 - self.margin) * warp)
        backend = "cpu" if use_cpu else "warp"
        self._choices[transpose] = JenkinsChoice(
            backend, cpu, warp, float(rtol), tuple(f"{k}: {v}" for k, v in failures.items())
        )
        return answers[backend]
