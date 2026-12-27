"""First derivatives suffice to recover a smooth turning point between arc samples."""

import unittest

import torch

from nhp.continuation import refine_turn


def point(x, p):
    return torch.tensor([[x, p]], dtype=torch.float64)


def parabola(z, jacobian):
    x, p = z[0]
    return (p + x**2 - 1).reshape(1, 1), point(2 * x, 1)[None] if jacobian else None


class TurnTests(unittest.TestCase):
    def test_hidden_maximum_in_both_directions(self):
        a, b = point(-0.3, 0.91), point(0.1, 0.99)
        for left, right, sign in [(a, b, 1), (b, a, -1)]:
            z, t = refine_turn(parabola, left, right)
            torch.testing.assert_close(z, point(0, 1), atol=1e-9, rtol=0)
            torch.testing.assert_close(t, point(sign, 0), atol=1e-8, rtol=0)

    def test_unbracketed_and_repeated_endpoints(self):
        a = point(0.2, 0.96)
        for b in (a, point(0.3, 0.91)):
            with self.assertRaises(ValueError):
                refine_turn(parabola, a, b)

    def test_corner_is_not_a_smooth_turn(self):
        def corner(z, jacobian):
            x, p = z[0]
            return (p - 0.2 * abs(x)).reshape(1, 1), point(0.2 if x < 0 else -0.2, 1)[
                None
            ] if jacobian else None

        with self.assertRaisesRegex(ArithmeticError, "stationary"):
            refine_turn(corner, point(-0.4, 0.08), point(0.4, 0.08))

    def test_corner_with_zero_subgradient(self):
        def corner(z, jacobian):
            x, p = z[0]
            j = point(-0.2 * torch.sign(x), 1)[None] if jacobian else None
            return (p - 0.2 * abs(x)).reshape(1, 1), j

        with self.assertRaisesRegex(ArithmeticError, "jump"):
            refine_turn(corner, point(-0.4, 0.08), point(0.4, 0.08))
