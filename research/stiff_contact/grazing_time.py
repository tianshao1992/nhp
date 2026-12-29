"""Independent piecewise-linear shooting reference for the B05 lower contact window."""

from dataclasses import dataclass
from math import atan2, cos, exp, pi, sin, sqrt

import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq

GRAZE = sqrt(40 - 0.08 - sqrt(100 - 0.16 * 40 + 0.0064))
STOP = 1.0e8
LIMIT = 2.0e-4


@dataclass(frozen=True)
class Orbit:
    half_width: float
    center: float
    velocity: float
    mean_force: float
    closure: float
    radius: float
    minus_one: float


def _map(w, length, k):
    # State: x - 10, dx/dt, F, dF/dtheta, 1, time integral of the contact force.
    a = np.zeros((6, 6))
    a[0, 1] = 1.0
    a[1, :5] = [-(40.0 + k), -0.4, 1.0, 0.0, -400.0]
    a[2, 3] = w
    a[3, 2] = -w
    a[5, 0] = k
    return expm(a * (length / w))


def _period(w, p):
    # Unknown: entering velocity, load cos coefficient, load sin coefficient.
    start = np.zeros((6, 4))
    start[1, 0] = 1.0
    start[2, 1:3] = [cos(p), -sin(p)]
    start[3, 1:3] = [sin(p), cos(p)]
    start[4, -1] = 1.0
    contact = _map(w, 2 * p, STOP)
    free = _map(w, 2 * pi - 2 * p, 0.0)
    out = contact @ start
    end = free @ out
    # Use the velocity at p=0 as the limit of the first equation.
    slope = out[0] / (2 * p / w) if p else start[1]
    equations = np.vstack([slope, end[0], end[1] - start[1]])
    u = np.linalg.solve(equations[:, :3], -equations[:, 3])
    state = np.r_[u, 1.0]
    monodromy = free[:2, :2] @ contact[:2, :2]
    return np.hypot(u[1], u[2]) - 100.0, start @ state, out @ state, end @ state, monodromy


def _components(w, state, k):
    # y=x-10=-400/K + Re(a exp(iwt) + b exp(zt)), relative to the input state.
    stiffness = 40.0 + k
    z = complex(-0.2, sqrt(stiffness - 0.04))
    a = complex(state[2], -state[3]) / (stiffness - w * w + 0.4j * w)
    re = state[0] + 400.0 / stiffness - a.real
    b = complex(re, (z.real * re - w * a.imag - state[1]) / z.imag)
    return a, b, z


def _verify_signs(w, p, entry, exit_state):
    """Bound the acceleration near contact and the free displacement farther away."""
    if not entry[1] > 0 > exit_state[1]:
        raise ArithmeticError("Incorrect direction of entry or separation")
    middle = _map(w, p, STOP) @ entry
    a, b, z = _components(w, middle, STOP)
    alpha = z.imag * p / w
    d = z * z * b
    bound = d.real * cos(alpha) + abs(d.imag) * sin(alpha)
    if not (alpha < pi / 2 and d.real < 0 and bound * exp(-0.2 * p / w) + w * w * abs(a) < 0):
        raise ArithmeticError("Contact interval could contain another switch")

    # On the free arc use the particular sinusoid relative to the contact center.
    a, b, z = _components(w, exit_state, 0.0)
    phase = abs(np.angle(a * np.exp(-1j * p)))
    peak = abs(a) * cos(pi / 3 - phase) + abs(b)
    curvature = w * w * abs(a) * cos(pi / 3 + phase) - abs(z * z * b)
    if not (phase < pi / 6 and peak < 10 and curvature > 0):
        raise ArithmeticError("Open interval could contain another switch")


def orbit(omega):
    """Transversal one-window orbit at the same frequency as the HB calculation."""
    if not (1.0e-10 <= omega - GRAZE and omega <= GRAZE + LIMIT):
        raise ValueError("Require a resolved positive detuning in the lower window")
    w = omega
    p = brentq(lambda phi: _period(w, phi)[0], 0.0, 5.0e-4, xtol=1.0e-16)
    err, entry, out, end, m = _period(w, p)
    closure = max(abs(out[0]), np.max(abs(end[:2] - entry[:2])))
    if not (p > 0 and abs(err) < 1.0e-9 and closure < 1.0e-10 and out[5] > 0):
        raise ArithmeticError("Independent time-domain closure failed")
    _verify_signs(w, p, entry, out)
    # Continuous vector field at both crossings: each saltation matrix is identity.
    if not abs(np.linalg.det(m) - exp(-0.4 * 2 * pi / w)) <= 1.0e-6:
        raise ArithmeticError("Monodromy determinant disagrees with viscous damping")
    center = atan2(entry[2], entry[3]) + p
    return Orbit(
        p,
        center,
        entry[1],
        out[5] * w / (2 * pi),
        closure,
        float(max(abs(np.linalg.eigvals(m)))),
        float(np.linalg.det(np.eye(2) + m)),
    )
