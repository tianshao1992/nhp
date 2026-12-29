"""B05: a four-period response before, at and after loss of one contact.

Angles are in radians and free clearances in B05 model displacement units.
Only the second maximum can miss the stop in this local parameterization.
"""

import argparse
from dataclasses import dataclass

from mpmath import mp

from research.stiff_contact import grazing_double as gd


@dataclass(frozen=True)
class FourCycle:
    single: gd.Passage
    double: gd.Passage
    four: gd.Passage
    grazing: mp.mpf
    clearance: mp.mpf
    single_check: gd.Check
    double_check: gd.Check
    check: "Replay"


@dataclass(frozen=True)
class Replay:
    contacts: int
    position_defect: mp.mpf
    velocity_defect: mp.mpf
    half_cycle_position: mp.mpf
    half_cycle_velocity: mp.mpf
    radius: mp.mpf | None
    minus_one: mp.mpf | None


def _windows(m, w, load, widths, centers, clearance):
    """Match four free arcs. A missed contact splits one long free arc at its maximum."""
    pairs = []
    for i, (p, c) in enumerate(zip(widths, centers, strict=True)):
        if i == 1 and not p:
            maximum = m.matrix([-clearance, 0])
            pairs.append((maximum, maximum))
        else:
            pairs.append(gd._contact(m, w, load, c, p))
    residual = []
    for i in range(4):
        j = (i + 1) % 4
        a, b = centers[i] + widths[i], centers[j] - widths[j]
        drift = gd._transition(m, w, 2 * m.pi + b - a, 0)
        end = drift * (pairs[i][1] - gd._particular(m, w, load, a, 0))
        end += gd._particular(m, w, load, b, 0)
        residual.extend((end - pairs[j][0]) * 10**12)
    path = gd.Passage(w, load, widths, centers, tuple(entry[1] for entry, _ in pairs))
    return path, tuple(residual)


def _solve(m, width, clearance):
    w0, c0 = gd._constants(m)
    u = m.mpf("1e-6")
    t = u * u

    def evaluate(a, b, d, h, j, k, e, r):
        return _windows(
            m,
            w0 + r * t,
            c0 * m.exp(m.j * e * t),
            (a * u, width, b * u, d * u),
            (m.zero, h * t, j * t, k * t),
            clearance,
        )

    # Rounded predictor only. y is a dimensionless distance from the grazing section.
    y = (width / u) ** 2 - 2 * clearance / t
    guess = (
        1 + u,
        1,
        m.mpf(".36") - 2 * y,
        m.mpf(".213") - m.mpf(".72") * y,
        m.mpf(".096") - m.mpf("1.64") * y,
        m.mpf(".224") - m.mpf(".90") * y,
        -m.mpf(".088") + m.mpf(".79") * y,
        m.mpf("1.105") - m.mpf(".28") * y,
    )
    tol = m.power(10, 12 - m.dps)
    root = m.findroot(lambda *x: evaluate(*x)[1], guess, tol=tol, maxsteps=25)
    return evaluate(*root)[0]


def _references(m, omega):
    """Fit the shorter periods to exactly the same frequency. Time origins may differ."""
    _, c0 = gd._constants(m)
    u = m.mpf("1e-6")
    t = u * u

    def one(x, e):
        return gd._join(m, omega, c0 * m.exp(m.j * e * t), (x * u,), (m.zero,))

    def two(x, y, b, e):
        return gd._join(m, omega, c0 * m.exp(m.j * e * t), (x * u, y * u), (m.zero, b * t))

    tol = m.power(10, 12 - m.dps)
    a = m.findroot(lambda *z: one(*z)[1], (m.mpf(".75"), 0), tol=tol)
    b = m.findroot(lambda *z: two(*z)[1], (1, m.mpf(".23"), m.mpf(".17"), 0), tol=tol)
    return one(*a)[0], two(*b)[0]


def _replay(m, path, clearance):
    """Propagate the augmented state through 4T, with no matching resets."""
    w, p, c = path.omega, path.widths, path.centers
    tol = m.power(10, 14 - m.dps)
    w0, _ = gd._constants(m)
    if not w0 < w < w0 + m.mpf("2e-12") or abs(abs(path.load) - 100) > tol:
        raise ArithmeticError("Drive mismatch")
    if (
        len(p) != 4
        or c[0] != 0
        or not all(0 < p[i] < m.mpf("2e-6") for i in (0, 2, 3))
        or not 0 <= p[1] < p[3]
        or not p[0] - p[2] > abs(c[2])
    ):
        raise ArithmeticError("Expected distinct long windows with an open two-turn section")
    if not clearance >= 0 or (p[1] and clearance):
        raise ArithmeticError("Incompatible contact and clearance")
    z = path.load * m.exp(-m.j * p[0])
    entry = m.matrix([0, path.velocities[0], z.real, -z.imag, 1])
    state = entry.copy()
    dx = dv = m.zero
    mon = m.eye(2)
    for i in range(4):
        j = (i + 1) % 4
        left, right = c[i] + p[i], c[j] - p[j]
        if p[i]:
            gd._check_contact(m, state, 2 * p[i] / w)
            a = gd._map(m, w, 2 * p[i], 10**8)
            out = a * state
            dx = max(dx, abs(state[0]), abs(out[0]))
            if not state[1] > 0 > out[1]:
                raise ArithmeticError("Crossing direction mismatch")
            mon = a[:2, :2] * mon
        else:
            # At the free maximum v=0. The two adjacent free intervals are concave near it.
            dx = max(dx, abs(state[0] + clearance))
            dv = max(dv, abs(state[1]))
            if -40 * state[0] - state[1] * m.mpf(".4") + state[2] - 400 >= 0:
                raise ArithmeticError("The missing contact does not have a free maximum")
            out = state
        dv = max(dv, abs(state[1] - path.velocities[i]))
        gd._check_free(m, w, out, left, right)
        if i == 1:
            half = gd._map(m, w, 2 * m.pi - left - p[0], 0) * out
        b = gd._map(m, w, 2 * m.pi + right - left, 0)
        state = b * out
        mon = b[:2, :2] * mon
    dx = max(dx, abs(state[0]))
    dv = max(dv, abs(state[1] - entry[1]))
    if max(dx, dv, m.norm(state - entry)) > tol:
        raise ArithmeticError("Four-turn closure or an intermediate section failed")
    if abs(m.det(mon) - m.exp(-m.mpf(".4") * 8 * m.pi / w)) > tol:
        raise ArithmeticError("Viscous contraction mismatch")
    if not abs(half[0]) > 1000 * tol and not abs(half[1] - entry[1]) > 1000 * tol:
        raise ArithmeticError("A two-turn repetition was not excluded")
    radius = det = None
    if p[1] or clearance:
        radius = max(map(abs, m.eig(mon, left=False, right=False)))
        det = m.det(m.eye(2) + mon)
    return Replay(4 if p[1] else 3, dx, dv, abs(half[0]), abs(half[1] - entry[1]), radius, det)


def compare(*, half_width=None, clearance=None, digits=45):
    """Supply the second contact half-width or the free peak clearance, never both."""
    if type(digits) is not int or not 40 <= digits <= 120:
        raise ValueError("Require 40 to 120 decimal digits")
    if (half_width is None) == (clearance is None):
        raise ValueError("Supply exactly one section coordinate")
    m = mp.clone()
    m.dps = digits
    p = m.zero if half_width is None else m.mpf(str(half_width))
    g = m.zero if clearance is None else m.mpf(str(clearance))
    if not 0 <= p <= m.mpf("2.4e-7") or not 0 <= g <= m.mpf("1e-13"):
        raise ValueError("Section outside the local four-turn chart")
    if (p and p < m.mpf("1e-12")) or (g and g < m.mpf("1e-20")):
        raise ValueError("Unresolved positive width or clearance")
    path = _solve(m, p, g)
    replay = _replay(m, path, g)
    one, two = _references(m, path.omega)
    return FourCycle(
        one, two, path, gd._constants(m)[0], g, gd._check(m, one), gd._check(m, two), replay
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--digits", type=int, default=45)
    parser.add_argument("--half-width", nargs="+", help="radians")
    parser.add_argument("--clearance", nargs="+", help="model displacement units")
    args = parser.parse_args()
    widths, gaps = args.half_width or [], args.clearance or []
    if not widths and not gaps:
        widths, gaps = ["2.3e-7", "5e-8", "0"], ["4e-14", "6e-14"]
    print("p2_rad gap offset contacts rho_T rho_2T rho_4T dv_2T dv_4T")
    for case in [dict(half_width=p) for p in widths] + [dict(clearance=g) for g in gaps]:
        v = compare(**case, digits=args.digits)
        result = v.check
        values = (
            v.four.widths[1],
            v.clearance,
            v.four.omega - v.grazing,
            result.contacts,
            v.single_check.radius,
            v.double_check.radius,
            result.radius,
            result.half_cycle_velocity,
            result.velocity_defect,
        )
        print(*("unclassified" if z is None else mp.nstr(z, 13) for z in values), flush=True)


if __name__ == "__main__":
    main()
