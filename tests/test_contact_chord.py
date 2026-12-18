"""Independent checks for the vector Jenkins law on affine chords."""

import unittest

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from research.blade_contact.chord import cycle


def reference(start, delta, r0, r1):
    """Cartesian flow on the sliding boundary, independent of the half-angle formula."""
    dr = r1 - r0
    exit_at = brentq(lambda s: np.linalg.norm(start + s * delta) - r0 - s * dr, 0, 1)

    def rate(s, force):
        normal = force / (r0 + dr * s)
        return delta - (normal @ delta - dr) * normal

    sol = solve_ivp(
        rate, (exit_at, 1), start + exit_at * delta, method="DOP853", rtol=1e-12, atol=1e-14
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y[:, -1]


class ChordTests(unittest.TestCase):
    def test_affine_radius_against_cartesian_flow(self):
        start = np.array([[0.1, 0.35], [-0.45, 0.63], [0.1, -0.7], [0.2, 0.6]])
        delta = np.array([[1.5, -0.3], [1.6, 0.4], [-2.0, 1.1], [2.0, 1.0]])
        radii = np.array([[0.65, 1.25], [1.3, 0.25], [1.0, 1.0], [1.0, 1.0 + 1e-10]])
        # Last sample is the start of the wraparound chord ending at sample zero.
        path = np.stack((delta, np.zeros_like(delta)), axis=-1)
        force, _, slip = cycle(path, radii[:, ::-1], start)
        expected = [reference(a, b, *r) for a, b, r in zip(start, delta, radii)]
        np.testing.assert_allclose(force[:, :, 0], expected, atol=2e-11, rtol=2e-11)
        self.assertTrue(slip.all())

    def test_circular_path_converges_quadratically(self):
        # Continuous slip at constant radius R=1 leads displacement by acos(1/a).
        amplitude = 1.2
        exact_work = 2 * np.pi * np.sqrt(amplitude**2 - 1)
        errors = []
        for n in (32, 64, 128):
            phase = 2 * np.pi * np.arange(n) / n
            e = amplitude * np.array([np.cos(phase), np.sin(phase)])[None]
            offset = np.zeros((1, 2))
            for _ in range(15):
                f, end, slip = cycle(e, np.ones((1, n)), offset)
                if np.linalg.norm(end - offset) < 1e-12:
                    break
                offset = end
            else:
                self.fail("Circular sliding orbit did not close")
            self.assertTrue(slip[0])
            np.testing.assert_allclose(np.linalg.norm(f[0], axis=0), 1, atol=1e-12)
            velocity = amplitude * np.array([-np.sin(phase), np.cos(phase)])
            work = 2 * np.pi * np.sum(f[0] * velocity) / n
            errors.append(abs(work / exact_work - 1))
        self.assertLess(errors[-1], 7e-4)
        np.testing.assert_allclose(np.array(errors[:-1]) / errors[1:], 4, rtol=0.005)

    def test_opening_resets_both_tangents(self):
        e = np.array([[[3.0, 6.0, 6.0, 6.0], [4.0, 8.0, 8.0, 8.0]]])
        force, end, slip = cycle(e, np.array([[0.0, 2.0, 1.0, 0.0]]), np.array([[-60.0, 2.0]]))
        np.testing.assert_allclose(force[0], [[0, 1.2, 0.6, 0], [0, 1.6, 0.8, 0]], atol=1e-14)
        np.testing.assert_allclose(end, -e[:, :, -1])
        self.assertTrue(slip[0])
        force, _, slip = cycle(e, np.zeros((1, 4)), end)
        np.testing.assert_array_equal(force, 0)
        self.assertFalse(slip[0])

    def test_initial_projection_unloading_and_reversal(self):
        e = np.array(
            [[[0.0, 0.0], [0.0, 0.0]], [[-3.0, 0.0], [0.0, 0.0]], [[-0.1, 0.0], [0.0, 0.0]]]
        )
        radius = np.array([[0.5, 1.0], [1.0, 1.0], [0.25, 1.0]])
        initial = np.array([[3.0, 4.0], [2.0, 0.0], [1.0, 0.0]])
        force, _, _ = cycle(e, radius, initial)
        np.testing.assert_allclose(
            force[:, :, 0], [[0.3, 0.4], [-1.0, 0.0], [0.25, 0.0]], atol=1e-14
        )
        np.testing.assert_allclose(
            force[:, :, 1], [[0.3, 0.4], [1.0, 0.0], [0.35, 0.0]], atol=1e-14
        )
