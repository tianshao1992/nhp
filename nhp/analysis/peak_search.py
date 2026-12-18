"""分段光滑频响上的局部峰 / Local maxima on piecewise smooth frequency responses."""

from dataclasses import dataclass
from math import isfinite
from numbers import Integral

import torch
from scipy.optimize import brentq

from ..continuation import FrequencySweep, SweepLimit
from ..local import NewtonSolver, SolverError
from .sensitivity import SensitivitySolver


class PeakNotFound(RuntimeError):
    """窗口内未确认局部峰 / A local maximum could not be verified in this window."""


_NUMERICAL_FAILURE = (PeakNotFound, SolverError, torch.linalg.LinAlgError)


@dataclass(frozen=True)
class ResponseSample:
    frequency: float
    amplitude: float
    slope: float
    residual: float
    coefficients: torch.Tensor


@dataclass(frozen=True)
class LocalPeak(ResponseSample):
    """两侧在相同参数下重新求解 / Slopes refer to frequency or local arc coordinate."""

    kind: str
    left: ResponseSample
    right: ResponseSample
    coordinate: str = "omega"


@dataclass(frozen=True)
class PeakStep:
    """每个输入工况都保留 / One row per case, including no_peak and sweep_failed.

    Connect only equal, nonempty segment IDs. A refined edge passed midpoint
    checks, a jump or resumed peak begins a new segment.
    """

    parameter: float
    peak: LocalPeak | None
    segment: int | None
    status: str
    restarted: bool


@dataclass(frozen=True)
class PeakSearch:
    """给定频窗追踪局部峰 / Correct one local peak per parameter in a frequency window.

    harmonic=h: z=A_h, slope=d(A_h²/2)/dω.  harmonic=None: z=max x, slope=dz/dω.
    step 为初始括区步长，check_step 为双侧验证间距，单位均为 rad/s。
    A sweep supplies restart seeds only. Frequency must be a regular local coordinate.
    """

    sweep: FrequencySweep
    harmonic: int | None = 1
    dof: int = 0
    step: float = 0.01
    check_step: float = 1e-4
    slope_tol: float = 1e-7
    max_iter: int = 40
    max_err: float = 1e-12

    def __post_init__(self):
        lo, hi = self.sweep.start, self.sweep.stop
        if not 0 < lo < hi < float("inf"):
            raise ValueError("require a positive increasing frequency window")
        if not all(0 < x < float("inf") for x in (self.step, self.check_step, self.slope_tol)):
            raise ValueError("require positive finite steps and slope tolerance")
        if 2 * self.check_step >= hi - lo:
            raise ValueError("the frequency window must contain both verification points")
        if not isinstance(self.dof, Integral) or isinstance(self.dof, bool) or self.dof < 0:
            raise ValueError("select a nonnegative integer DOF")
        if self.harmonic is not None and (
            not isinstance(self.harmonic, Integral)
            or isinstance(self.harmonic, bool)
            or self.harmonic < 1
        ):
            raise ValueError("select a positive integer harmonic or None")

    def _amplitude(self, problem, q):
        if self.harmonic is None:
            solver = SensitivitySolver(problem)
            return float(solver.sen1_cal(q, q, (self.dof,), absolute=False)[0])
        pair = problem.harmonic_slice(self.dof, self.harmonic)
        return float(q[0, pair].norm())

    def sample(self, problem, frequency, *, coefficients=None):
        """解 R=0 和 J Qω=−Rω / Balance and frequency sensitivity at one frequency."""
        if self.dof >= problem.Nf or (self.harmonic is not None and self.harmonic >= problem.Nh):
            raise ValueError("select a valid global DOF and retained harmonic")
        newton = NewtonSolver(problem, max_iter=self.max_iter, max_err=self.max_err)
        q = newton.solve_w_X(frequency, X0=coefficients)
        sensitivity = SensitivitySolver(problem)
        dq = sensitivity.solve1(problem.scalar(frequency), q, "w")
        if self.harmonic is None:
            slope = float(sensitivity.sen1_cal(q, dq, (self.dof,), absolute=False)[0])
        else:
            pair = problem.harmonic_slice(self.dof, self.harmonic)
            slope = float(q[0, pair] @ dq[0, pair])
        value = self._amplitude(problem, q)
        if not isfinite(slope) or not isfinite(value):
            raise PeakNotFound("non-finite response or slope")
        return ResponseSample(float(frequency), value, slope, newton.last_info.residual_norm, q)

    def solve(self, problem, frequency, *, coefficients=None):
        """从预测值向上坡方向括区 / Bracket a + to − transition, then verify it."""
        if not isfinite(frequency):
            raise ValueError("require a finite frequency prediction")
        lo, hi = self.sweep.start, self.sweep.stop
        cache = {}

        def evaluate(w):
            if w not in cache:
                seed = coefficients
                if cache:
                    seed = cache[min(cache, key=lambda t: abs(t - w))].coefficients
                cache[w] = self.sample(problem, w, coefficients=seed)
            return cache[w]

        w = min(max(float(frequency), lo), hi)
        slope = evaluate(w).slope
        if slope:
            direction = 1 if slope > 0 else -1
            step = self.step
            while True:
                edge = min(max(w + direction * step, lo), hi)
                if direction * evaluate(edge).slope <= 0:
                    break
                if edge in (lo, hi):
                    raise PeakNotFound("no slope reversal before the window boundary")
                step *= 1.8
            # 变号点可能是跳变 / A narrow bracket alone does not imply a root.
            w = brentq(lambda t: evaluate(t).slope, min(w, edge), max(w, edge), xtol=2e-12)
        if not lo <= w - self.check_step < w + self.check_step <= hi:
            raise PeakNotFound("two-sided check would leave the window")
        center = evaluate(w)
        return self._verify(
            center, lambda h: self.sample(problem, w + h, coefficients=center.coefficients)
        )

    def solve_arc(self, problem, neighbours):
        """折点附近用割线投影 s 作局部坐标 / Correct a harmonic peak along a folded FRF.

        Pass three consecutive (ω, q) pairs in continuation order. For z=(q,ω),
        solve [R; t·(z−z₀)−s]=0, then [R_z; tᵀ] z_s = [0; 1].
        Left and right refer to increasing s, which need not increase ω.
        """
        if self.harmonic is None:
            raise ValueError("arc correction requires a single harmonic")
        pair = problem.harmonic_slice(self.dof, self.harmonic)
        a, base, b = [
            torch.cat((problem.coefficients(q), problem.scalar(w).reshape(1, 1)), dim=1)
            for w, q in neighbours
        ]
        chord = b - a
        if not chord.norm() > 0:
            raise PeakNotFound("degenerate local chord")
        t = chord / chord.norm()
        lo, hi = (float(((z - base) * t).sum()) for z in (a, b))
        if not lo < 0 < hi:
            raise PeakNotFound("local projection does not bracket the seed")

        def sample(s):
            z = base + s * t
            for _ in range(self.max_iter):
                q, w = z[:, :-1], z[:, -1]
                r, jac = problem.equilibrium(q, w, True, frequency=True)
                matrix = torch.cat((jac[0], t))
                error = torch.cat((r[0], ((z - base) * t).sum(dim=1) - s))
                if error.abs().max() <= self.max_err:
                    break
                z = z - torch.linalg.solve(matrix, error)
            else:
                raise PeakNotFound("local arc correction did not converge")
            if not self.sweep.start <= float(w) <= self.sweep.stop:
                raise PeakNotFound("arc correction left the frequency window")
            rhs = torch.zeros_like(error)
            rhs[-1] = 1
            dz = torch.linalg.solve(matrix, rhs)
            slope = float(q[0, pair] @ dz[pair])
            return ResponseSample(
                float(w), self._amplitude(problem, q), slope, float(r.abs().max()), q
            )

        if not sample(lo).slope > 0 > sample(hi).slope:
            raise PeakNotFound("no arc maximum between adjacent points")
        s = brentq(lambda u: sample(u).slope, lo, hi, xtol=2e-12)
        if not lo <= s - self.check_step < s + self.check_step <= hi:
            raise PeakNotFound("two-sided check would leave the local arc")
        return self._verify(sample(s), lambda h: sample(s + h), coordinate="arc")

    def _verify(self, center, offset, *, coordinate="omega"):
        q = center.coefficients

        def sides(dw):
            left, right = (offset(h) for h in (-dw, dw))
            if not (
                left.slope > 0 > right.slope
                and center.amplitude > max(left.amplitude, right.amplitude)
            ):
                raise PeakNotFound("two-sided check failed")
            return left, right

        left, right = sides(self.check_step)
        near_left, near_right = sides(self.check_step / 10)
        # 缩步后系数须靠近峰点 / Reject a jump to a distant equilibrium on either side.
        floor = self.max_err * max(1.0, float(q.norm()))
        for far, near in ((left, near_left), (right, near_right)):
            if (near.coefficients - q).norm() > 0.5 * (far.coefficients - q).norm() + floor:
                raise PeakNotFound("neighbouring Fourier coefficients do not approach the peak")

        # 光滑峰的斜率差约随步长缩小；尖峰的单侧斜率差持续存在。
        # A persistent slope jump suggests a corner, not a differentiable stationary point.
        persistent = near_left.slope - near_right.slope > 0.5 * (left.slope - right.slope)
        if persistent:
            kind = "corner"
        elif abs(center.slope) <= self.slope_tol * max(1.0, abs(center.amplitude)):
            kind = "stationary"
        else:
            raise PeakNotFound("unresolved slope reversal")
        return LocalPeak(**vars(center), kind=kind, left=left, right=right, coordinate=coordinate)

    def _restart(self, problem):
        """弧长扫频只给候选初值 / Re-correct discrete maxima in decreasing height order."""
        path = [(float(w), q, self._amplitude(problem, q)) for w, q, _ in self.sweep.steps(problem)]
        candidates = [
            mid
            for a, mid, b in zip(path, path[1:], path[2:])
            if a[2] <= mid[2] > b[2] and self.sweep.start < mid[0] < self.sweep.stop
        ]
        for w, q, _ in sorted(candidates, key=lambda row: -row[2]):
            try:
                return self.solve(problem, w, coefficients=q)
            except _NUMERICAL_FAILURE:
                continue
        return None

    def _connected(self, factory, a, left, b, right, max_jump, depth):
        """大频差先二分参数 / Test a large frequency step by solving interior cases."""
        if abs(right.frequency - left.frequency) <= max_jump:
            return True
        if not depth:
            return False
        mid = (float(a) + float(b)) / 2
        try:
            peak = self.solve(
                factory(mid),
                (left.frequency + right.frequency) / 2,
                coefficients=(left.coefficients + right.coefficients) / 2,
            )
        except _NUMERICAL_FAILURE:
            return False
        return self._connected(
            factory, a, left, mid, peak, max_jump, depth - 1
        ) and self._connected(factory, mid, peak, b, right, max_jump, depth - 1)

    def trace(self, factory, parameters, frequency, *, max_jump, refinements=3):
        """割线预测与分段校正 / Yield every requested case, including unverified gaps.

        factory(p) builds an independent HB problem. Extra midpoint solves are only
        continuity checks. Never use a secant across a missing peak or a segment break.
        """
        grid = tuple(parameters)
        if not grid or not all(isfinite(x) for x in grid):
            raise ValueError("require finite parameter values")
        direction = 1 if grid[-1] > grid[0] else -1
        if any(direction * (float(b) - float(a)) <= 0 for a, b in zip(grid, grid[1:])):
            raise ValueError("parameters must be strictly monotone")
        if not 0 < max_jump < float("inf") or not isinstance(refinements, int) or refinements < 0:
            raise ValueError("require a positive finite max_jump and nonnegative refinement count")

        segment = 0
        prev = last = None
        for value in grid:
            problem = factory(value)
            prediction = frequency
            if prev is not None:
                ratio = (float(value) - float(last.parameter)) / (
                    float(last.parameter) - float(prev.parameter)
                )
                prediction += ratio * (frequency - prev.peak.frequency)
            restarted = False
            try:
                peak = self.solve(
                    problem, prediction, coefficients=last.peak.coefficients if last else None
                )
            except _NUMERICAL_FAILURE:
                restarted = True
                try:
                    peak = self._restart(problem)
                    failure = "no_peak"
                except (SolverError, SweepLimit, torch.linalg.LinAlgError):
                    peak, failure = None, "sweep_failed"
                if peak is None:
                    prev = last = None
                    yield PeakStep(value, None, None, failure, True)
                    continue

            status = "tracked"
            if last is None:
                status = "start" if not segment else "resumed"
            elif abs(peak.frequency - frequency) > max_jump:
                connected = self._connected(
                    factory, last.parameter, last.peak, value, peak, max_jump, refinements
                )
                status = "refined" if connected else "jump"
            if status in ("start", "resumed", "jump"):
                segment += 1
                last = None
            frequency = peak.frequency
            prev, last = last, PeakStep(value, peak, segment, status, restarted)
            yield last
