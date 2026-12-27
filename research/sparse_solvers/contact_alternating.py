"""Follow a local 2T orbit from the single-period flip, independently of 2T harmonics."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import brentq, root

from research.sparse_solvers.contact_branch import Case
from research.sparse_solvers.contact_replay import _fit, _remaining_step, _verify
from research.sparse_solvers.contact_shooting import SIZE, _audit, _Cycle, _seed


def pair(cycle, state, w, direction):
    """Two T legs, u± = m ± √w v. Differentiate in m, v and w at fixed k.

    周期匹配方程的前 SIZE 行是终态减初态。两段首尾互换后，奇部多出 2Pv。
    状态和各自的切换相位都参加分解，不能强制两段的事件时刻相同。
    """
    if not 0 < w < np.inf:
        raise ArithmeticError("A repeated period has no positive alternating section")
    m, v = np.split(state, 2)
    a = np.sqrt(w)
    rp, jp = cycle.match(m + a * v)
    rm, jm = cycle.match(m - a * v)
    mean, diff = (jp + jm) / 2, (jp - jm) / (2 * a)
    odd = (rp - rm) / (2 * a)
    r = np.r_[(rp + rm) / 2, odd, direction @ v - 1]
    n = len(v)
    r[n : n + SIZE] += 2 * v[:SIZE]
    jac = np.zeros((2 * n + 1, 2 * n + 1))
    jac[:n, :n], jac[:n, n:-1] = mean, w * diff
    jac[n:-1, :n], jac[n:-1, n:-1] = diff, mean
    jac[n : n + SIZE, n : n + SIZE] += 2 * np.eye(SIZE)
    jac[-1, n:-1] = direction
    jac[:n, -1] = diff @ v / 2
    jac[n:-1, -1] = (mean @ v - odd) / (2 * w)
    return r, jac


def _correct(fun, initial, tol):
    result = root(fun, initial, method="hybr", jac=True, tol=tol, options={"maxfev": 40})
    r, jac = fun(result.x)
    if not (np.max(abs(r)) < 1e-9 and np.max(abs(np.linalg.solve(jac, r))) <= 1e-8):
        raise ArithmeticError("Unresolved alternating equations")
    return result.x


@dataclass(frozen=True)
class Flip:
    case: Case
    start: float
    modes: list
    k: float
    center: np.ndarray
    direction: np.ndarray

    def cycle(self, k):
        return _Cycle(self.case.law(k), self.case.omega, self.start, self.modes)

    def section(self, amplitude, *, dk=1e-3, tol=1e-10):
        """Fix a > 0, solve for k. The projection includes states and phases."""
        if not 0 < amplitude < np.inf or not 0 < dk < self.k:
            raise ValueError("Require positive section amplitude and a local stiffness step")
        w = amplitude**2

        def equations(z):
            def at(k):
                return pair(self.cycle(k), z[:-1], w, self.direction)

            k = z[-1]
            r, jac = at(k)
            jac[:, -1] = (at(k + dk)[0] - at(k - dk)[0]) / (2 * dk)
            return r, jac

        sol = _correct(equations, np.r_[self.center, self.direction, self.k], tol)
        return sol[-1], np.r_[sol[:-1], w]

    def fixed(self, k, left, right, *, tol=1e-10):
        """Use two sections only for interpolation. Rebalance at the requested k."""
        lo, u = left
        hi, v = right
        if hi == lo or not min(lo, hi) <= k <= max(lo, hi):
            raise ValueError("Target outside the alternating section bracket")
        cycle = self.cycle(k)

        def equations(z):
            return pair(cycle, z[:-1], z[-1], self.direction)

        z = _correct(equations, u + (k - lo) / (hi - lo) * (v - u), tol)
        if not min(u[-1], v[-1]) <= z[-1] <= max(u[-1], v[-1]):
            raise ArithmeticError("Correction left the alternating amplitude bracket")
        return z

    def join(self, k, z):
        """Merge adjacent open panels. Convert both sets of absolute phases to ω/2."""
        if not z[-1] > 0:
            raise ArithmeticError("Need distinct legs")
        m, v = np.split(z[:-1], 2)
        a = np.sqrt(z[-1])
        plus, minus = m + a * v, m - a * v
        n = SIZE * len(self.modes)
        single = self.cycle(k)
        for leg in (plus, minus):
            phases = np.r_[self.start, leg[n:], self.start + 2 * np.pi]
            if not np.min(np.diff(phases)) > 1e-9:
                raise ArithmeticError("A leg crossed the open section")
            if not single.normal[:8] @ leg[:8] + single.normal[-2] < 0:
                raise ArithmeticError("Leg does not start in an open gap")
        # 第二段初始截面不是事件，不能把它作为新切换点加入。
        state = np.r_[plus[:n], minus[SIZE:n], plus[n:] / 2, np.pi + minus[n:] / 2]
        modes = self.modes + self.modes[1:]
        cycle = _Cycle(self.case.law(k), self.case.omega / 2, self.start / 2, modes, drive=2)
        return cycle, state

    def reference(self, k, z, order, *, step_scale=0.5):
        cycle, state = self.join(k, z)
        step = _remaining_step(cycle, state)
        if not step <= 1e-8:
            raise ArithmeticError(f"Unresolved full 2T correction {step:.3g}")
        half = replace(self.case, target=k, omega=cycle.omega, order=order)
        ref = _verify(half, cycle, state, True, step_scale)
        if not np.linalg.norm(ref.displacement[1::2]) > 1e-6:
            raise ArithmeticError("Time integration did not resolve a nonzero 2T response")
        return replace(ref, fit_method="alternating", fit_step=step)


def flip(case, orbit, k, *, width=0.001):
    """Locate a one-dimensional alternating direction using a single-period HB seed."""
    start, modes, guess = _seed(case.law(k), case.omega, orbit.x, orbit.displacement)

    def single(kn):
        cycle = _Cycle(case.law(kn), case.omega, start, modes)
        state = _fit(cycle, guess)
        if not _audit(case, cycle, state, samples=128)["passed"]:
            raise ArithmeticError("Invalid single period in flip bracket")
        values = np.linalg.eigvals(cycle.flow(state))
        lead = values[np.argmax(abs(values))]
        if not (abs(lead.imag) < 1e-8 and lead.real < 0):
            raise ArithmeticError("Dominant multiplier is not negative real")
        return cycle, state, lead.real + 1

    critical = brentq(lambda kn: single(kn)[2], k - width, k + width, xtol=1e-11)
    if not single(critical - width / 10)[2] * single(critical + width / 10)[2] < 0:
        raise ArithmeticError("No local change of sign across −1")
    cycle, center, margin = single(critical)
    # At w = 0, (J + 2P)v = 0. 仅允许单一交替方向。
    _, jac = cycle.match(center)
    jac[:SIZE, :SIZE] += 2 * np.eye(SIZE)
    _, singular, vh = np.linalg.svd(jac)
    if not (abs(margin) < 1e-9 and singular[-1] < 1e-9 < singular[-2]):
        raise ArithmeticError("Unresolved or multiple alternating direction")
    return Flip(case, start, modes, critical, center, vh[-1])
