"""Known pitchfork and a two-component amplitude constraint."""

import unittest

import torch

from nhp.continuation import AmplitudeTangent, correct_amplitude


def pitchfork(z, jacobian):
    # The zero solution also balances at every parameter value.
    x, y, k = z[0]
    r = torch.stack((y - 2 * x, x * (k - 2 - x * x - y * y)))
    j = z.new_tensor([[[-2, 1, 0], [k - 2 - 3 * x * x - y * y, -2 * x * y, x]]])
    return r[None], j if jacobian else None


class AmplitudeTests(unittest.TestCase):
    def setUp(self):
        self.mask = torch.tensor([True, True, False])
        self.seed = torch.tensor([[0.03, 0.06, 2.0045]], dtype=torch.float64)

    def test_factored_tangent_matches_a_full_bordered_correction(self):
        def factored(z, jacobian):
            r, j = pitchfork(z, jacobian)
            if j is None:
                return r, None
            return r, AmplitudeTangent(lambda b: torch.linalg.solve(j[0, :, :-1], b), j[0, :, -1])

        expected = correct_amplitude(pitchfork, self.seed, self.mask, 0.01)
        actual = correct_amplitude(factored, self.seed, self.mask, 0.01)
        torch.testing.assert_close(actual, expected, atol=1e-13, rtol=0)
        row = self.seed.new_tensor([1, 0])
        tangent = AmplitudeTangent(lambda x: x, row.flip(0))
        with self.assertRaisesRegex(ArithmeticError, "Schur"):
            tangent.bordered(row, self.seed)
        with self.assertRaises(ValueError):
            tangent.bordered(row[:-1], self.seed)

    def test_norm_constrains_all_selected_components_and_keeps_sign(self):
        initial = self.seed.clone()
        for sign in (1, -1):
            for a in (0.01, 1e-4):
                seed = self.seed.clone()
                seed[:, :2] *= sign
                z = correct_amplitude(pitchfork, seed, self.mask, a, tol=1e-15)
                expected = sign * a / 5**0.5
                torch.testing.assert_close(
                    z, z.new_tensor([[expected, 2 * expected, 2 + a * a]]), rtol=0, atol=1e-13
                )
                torch.testing.assert_close(seed.abs(), initial)

    def test_zero_response_and_parameter_in_mask_are_invalid(self):
        for mask in (self.mask[:2], ~self.mask, self.mask.float(), self.mask & False):
            with self.assertRaises(ValueError):
                correct_amplitude(pitchfork, self.seed, mask, 0.02)
        for amplitude in (0, 1e-13, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                correct_amplitude(pitchfork, self.seed, self.mask, amplitude)
        with self.assertRaisesRegex(ValueError, "nonzero"):
            correct_amplitude(pitchfork, self.seed * 0, self.mask, 0.02)

    def test_incomplete_correction_does_not_return_the_predictor(self):
        with self.assertRaisesRegex(ArithmeticError, "limit"):
            correct_amplitude(pitchfork, self.seed, self.mask, 0.02, max_iter=0)

        def singular(z, jacobian):
            return z.new_ones(1, 2), z.new_zeros(1, 2, 3) if jacobian else None

        with self.assertRaises(ArithmeticError):
            correct_amplitude(singular, self.seed, self.mask, 0.02)
