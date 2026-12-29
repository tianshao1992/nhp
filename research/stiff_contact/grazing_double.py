"""B05 lower grazing: compare a one-turn orbit and a distinct two-turn orbit.

The frequency is an output. Prescribe the relative difference of consecutive
contact half-widths. All small quantities are constructed from decimal strings.
"""

import argparse
from dataclasses import dataclass

from mpmath import mp


@dataclass(frozen=True)
class Passage:
    """Model coordinates are x - 10 and physical velocity dx/dt."""

    omega: object
    load: object  # complex coefficient for Re(load * exp(i theta))
    widths: tuple
    centers: tuple
    velocities: tuple


@dataclass(frozen=True)
class Check:
    position_defect: object
    velocity_defect: object
    first_turn_position: object
    first_turn_velocity: object
    radius: object
    minus_one: object


@dataclass(frozen=True)
class Pair:
    grazing: object
    single: Passage
    double: Passage
    reference: Check
    alternate: Check


def _constants(m):
    w0 = m.sqrt(m.mpf("39.92") - m.sqrt(m.mpf("93.6064")))
    return w0, 10 * (40 - w0**2) + m.j * 4 * w0


def _transition(m, omega, arc, stop):
    """Damped homogeneous motion over an angle, with time in seconds."""
    k = 40 + stop
    nu = m.sqrt(k - m.mpf("0.04"))
    t = arc / omega
    c, s = m.cos(nu * t), m.sin(nu * t) / nu
    return m.exp(-t / 5) * m.matrix([[c + s / 5, s], [-k * s, c - s / 5]])


def _particular(m, w, load, theta, stop):
    z = load * m.exp(m.j * theta) / (40 + stop - w**2 + m.mpf("0.4") * m.j * w)
    return m.matrix([z.real - m.mpf(400) / (40 + stop), -w * z.imag])


def _contact(m, w, load, center, p):
    """Eliminate the unknown entry speed by requiring separation at center+p."""
    k = 10**8
    a = _transition(m, w, 2 * p, k)
    b = _particular(m, w, load, center + p, k) - a * _particular(m, w, load, center - p, k)
    entry = m.matrix([0, -b[0] / a[0, 1]])
    return entry, a * entry + b


def _join(m, w, load, widths, centers):
    pairs = [_contact(m, w, load, c, p) for c, p in zip(centers, widths, strict=True)]
    residual = []
    for n, (c, p) in enumerate(zip(centers, widths, strict=True)):
        j = (n + 1) % len(pairs)
        left, right = c + p, centers[j] - widths[j]
        drift = _transition(m, w, 2 * m.pi + right - left, 0)
        arrive = drift * (pairs[n][1] - _particular(m, w, load, left, 0))
        arrive += _particular(m, w, load, right, 0)
        residual.extend((arrive - pairs[j][0]) * 10**12)
    speeds = tuple(entry[1] for entry, _ in pairs)
    return Passage(w, load, widths, centers, speeds), tuple(residual)


def _solve(m, asymmetry):
    """Four join equations for width scale, phase drift, load phase and frequency."""
    w0, c0 = _constants(m)
    unit = m.mpf("1e-12")

    def pair(a, b, e, r):
        widths = (a * (1 + asymmetry) / 10**6, a * (1 - asymmetry) / 10**6)
        load = c0 * m.exp(m.j * e * unit)
        return _join(m, w0 + r * unit, load, widths, (0, b * unit))

    tol = m.power(10, 12 - m.dps)
    a, b, e, r = m.findroot(lambda *x: pair(*x)[1], (m.mpf("0.69"), 0, 0, m.mpf("0.8")), tol=tol)
    double = pair(a, b, e, r)[0]

    def single(u, v):
        load = c0 * m.exp(m.j * v * unit)
        return _join(m, double.omega, load, (u / 10**6,), (0,))

    single_root = m.findroot(lambda *x: single(*x)[1], (m.mpf("0.7"), 0), tol=tol)
    return single(*single_root)[0], double


def _map(m, w, angle, k):
    # Independent augmented state [y, velocity, F, dF/dtheta, 1]. No event reset.
    a = m.matrix(5)
    a[0, 1] = 1
    a[1, 0], a[1, 1], a[1, 2], a[1, 4] = -40 - k, -m.mpf("0.4"), 1, -400
    a[2, 3], a[3, 2] = w, -w
    return m.expm(a * (angle / w))


def _check_free(m, w, state, start, end):
    """Exclude extra crossings on the free arc, including either end region."""
    z = m.mpc("-0.2", m.sqrt(m.mpf("39.96")))
    a = (state[2] - m.j * state[3]) / (40 - w * w + m.j * w * m.mpf(".4"))
    x = state[0] + 10 - a.real
    b = m.mpc(x, (z.real * x - w * a.imag - state[1]) / z.imag)
    phase = abs(m.arg(a * m.exp(-m.j * start)))
    # Compare to cos(theta) with theta measured from the first center.
    # Interior has negative displacement. Both end zones are strictly concave.
    interior = abs(a) * m.cos(m.pi / 3 - phase) + abs(b)
    curvature = w * w * abs(a) * m.cos(m.pi / 3 + phase) - abs(z * z * b)
    if not (
        max(abs(start), abs(end)) < m.pi / 3
        and phase < m.pi / 6
        and interior < 10
        and curvature > 0
    ):
        raise ArithmeticError("Unable to exclude another contact on the free arc")


def _check_contact(m, entry, duration):
    # Bound sup |y''| by using |y'| <= |v0| + t sup |y''| and integrating once more.
    k = 40 + 10**8
    damping = m.mpf(".4")
    v = abs(entry[1])
    gain = damping * duration + k * duration**2 / 2
    initial = damping * v + k * (abs(entry[0]) + duration * v)
    if gain >= 1 or initial + gain * (500 + initial) / (1 - gain) >= 300:
        raise ArithmeticError("Contact concavity could not be certified")


def _check(m, path):
    """Propagate once from the first entry without resetting at any switch."""
    w, p, c = path.omega, path.widths, path.centers
    n = len(p)
    tol = m.power(10, 14 - m.dps)
    w0, _ = _constants(m)
    if not (w0 < w < w0 + m.mpf("2e-12") and abs(abs(path.load) - 100) < tol):
        raise ArithmeticError("Unexpected drive or detuning")
    if n not in (1, 2) or c[0] != 0 or not all(0 < width < m.mpf("2e-6") for width in p):
        raise ArithmeticError("Unsupported contact geometry")
    if n == 2 and not p[0] - p[1] > abs(c[1]):
        raise ArithmeticError("Require a longer first contact and an open one-turn section")
    z = path.load * m.exp(-m.j * p[0])
    entry = m.matrix([0, path.velocities[0], z.real, -z.imag, 1])
    x = entry.copy()
    position = speed = m.zero
    monodromy = m.eye(2)
    for i in range(n):
        j = (i + 1) % n
        a = _map(m, w, 2 * p[i], 10**8)
        _check_contact(m, x, 2 * p[i] / w)
        out = a * x
        if not x[1] > 0 > out[1]:
            raise ArithmeticError("Crossing direction mismatch")
        left, right = c[i] + p[i], c[j] - p[j]
        _check_free(m, w, out, left, right)
        if i == 0:
            once = _map(m, w, 2 * m.pi - 2 * p[0], 0) * out
        b = _map(m, w, 2 * m.pi + right - left, 0)
        x = b * out
        # At y=0 the vector field is continuous, so the saltation matrix is identity.
        monodromy = b[:2, :2] * a[:2, :2] * monodromy
        position = max(position, abs(out[0]), abs(x[0]))
        speed = max(speed, abs(x[1] - path.velocities[j]))
    if max(position, speed, m.norm(x - entry)) > tol:
        raise ArithmeticError("Cycle or switch failed to close")
    if abs(m.det(monodromy) - m.exp(-m.mpf(".4") * 2 * n * m.pi / w)) > tol:
        raise ArithmeticError("Determinant disagrees with viscous contraction")
    dx, dv = abs(once[0]), abs(once[1] - entry[1])
    if n == 2 and not (dx > 1000 * tol or dv > 1000 * tol):
        raise ArithmeticError("One-turn repetition has not been excluded")
    multipliers = m.eig(monodromy, left=False, right=False)
    return Check(position, speed, dx, dv, max(map(abs, multipliers)), m.det(m.eye(2) + monodromy))


def compare(asymmetry, *, digits=45):
    """Lower-grazing example. Supply decimals as strings to retain all digits."""
    if type(digits) is not int or not 40 <= digits <= 120:
        raise ValueError("Require 40 to 120 decimal digits")
    m = mp.clone()
    m.dps = digits
    eps = m.mpf(str(asymmetry))
    if not m.mpf("0.001") <= eps <= m.mpf("0.99"):
        raise ValueError("Require a contact asymmetry between 0.001 and 0.99")
    single, double = _solve(m, eps)
    return Pair(_constants(m)[0], single, double, _check(m, single), _check(m, double))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asymmetry", nargs="+", default=["0.01", "0.5", "0.7"])
    parser.add_argument("--digits", type=int, default=45)
    args = parser.parse_args()
    print("eps  omega-omega_g  p_long  p_short  rho_1T  rho_2T  dv_after_T  dv_after_2T")
    for eps in args.asymmetry:
        pair = compare(eps, digits=args.digits)
        a, b = pair.reference, pair.alternate
        values = (
            pair.double.omega - pair.grazing,
            *pair.double.widths,
            a.radius,
            b.radius,
            b.first_turn_velocity,
            b.velocity_defect,
        )
        print(eps, *(mp.nstr(v, 14) for v in values))


if __name__ == "__main__":
    main()
