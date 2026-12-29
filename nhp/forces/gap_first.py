"""One-harmonic contact geometry for both gap projection backends."""

import math
from fractions import Fraction


def geometry(dc, a, b, gap, sign):
    """Return radius, complement flag and height of the smaller circular cap.

    Compute the active arc for sign*(dc - gap + a*cos(t) + b*sin(t)) > 0.
    With a positive signed mean we subtract the *inactive* cap instead.
    A zero height means constant activity, including exact tangency.
    """
    dc, a, b, gap = map(float, (dc, a, b, gap))
    radius = math.hypot(a, b)
    mean = dc - gap
    complement = sign * mean > 0
    if not sign or not radius:
        return radius, complement, 0.0
    height = radius - abs(mean)
    if abs(height) <= 1e-4 * radius:
        # R and |dc - gap| can round to the same float on either side of
        # grazing. Take the difference of squares on the original dyadics.
        x, y, z, g = map(Fraction.from_float, (a, b, dc, gap))
        difference = x * x + y * y - (z - g) ** 2
        height = float(difference / Fraction.from_float(radius)) / (1 + abs(mean) / radius)
    return radius, complement, max(0.0, height)


def cap_factors(angle, sine, cosine, *, small):
    """Return sin(t)-t cos(t) and t-sin(t)cos(t), both O(t^3)."""
    if not small:
        return sine - angle * cosine, angle - sine * cosine
    # Horner in t². Works on floats and differentiable scalar tensors.
    square = angle * angle
    mean = fundamental = 0.0
    for n in range(7, 0, -1):
        coefficient = (-1) ** (n + 1) / math.factorial(2 * n + 1)
        mean = (2 * n) * coefficient + square * mean
        fundamental = 4**n * coefficient + square * fundamental
    cube = angle * square
    return cube * mean, cube * fundamental


def intervals(dc, a, b, gap):
    """Detached diagnostic intervals on [0, 2π], split at phase zero."""
    radius, complement, height = geometry(dc, a, b, gap, 1)
    if not height:
        return [(0.0, math.tau)] if complement else []
    # At a crossing exactly on the periodic cut, do not subtract two
    # independently rounded angles or introduce a spurious second window.
    if math.fsum((dc, a, -gap)) == 0.0:
        if b > 0:
            return [(0.0, 2 * math.atan2(b, a))]
        start = 2 * math.atan2(-b, -a) if a < 0 else math.tau - 2 * math.atan2(-b, a)
        return [(start, math.tau)] if start < math.tau else []
    half = 2 * math.asin(math.sqrt(0.5 * (height / radius)))
    if complement:
        half = math.pi - half
    center = math.atan2(b, a) % math.tau
    left, right = center - half, center + half
    if left < 0:
        return [(0.0, right), (left + math.tau, math.tau)]
    if right > math.tau:
        return [(0.0, right - math.tau), (left, math.tau)]
    return [(left, right)]
