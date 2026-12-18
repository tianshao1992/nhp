"""Contact history, moving event times and stability sensitivities."""

import unittest

import numpy as np

from demo.contact_peaks import build, sweep
from demo.contact_sensitivity import check_section, solve_at
from nhp.analysis.contact_stability import contact_modes
from nhp.forces.analytic.friction import prepare, state_durations


class ContactSensitivityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build()
        cls.solutions = []
        prev = 0
        for freq, x, _ in sweep(10.1, 10.54).steps(cls.model):
            if (prev < 10.3) != (float(freq) < 10.3):
                cls.solutions.append(solve_at(cls.model, 10.3, x))
            prev = float(freq)

    def test_interval_and_response_derivatives(self):
        self.assertEqual(len(self.solutions), 3)
        expected = [-0.2, 0.09406107, -0.13645445]
        for q, target in zip(self.solutions, expected):
            modes, dq, schedule = contact_modes(self.model, 10.3, q)
            self.assertAlmostEqual(sum(length for _, length in schedule), 2 * np.pi, places=12)
            self.assertAlmostEqual(modes[1][0].real.sum(), -0.4, places=11)
            self.assertLess(modes[0][0].real.max(), -1)
            self.assertAlmostEqual(modes[1][0].real.max(), target, places=6)
            np.testing.assert_allclose(dq[1::2][:, [0, 3]], 0, atol=1e-11)
        checks = list(check_section(self.solutions))
        self.assertEqual(len(checks), 72)
        self.assertLess(max(row["error"] for row in checks), 1e-6)

    def test_ad_for_orbit(self):
        q = self.solutions[1]
        modes, dq, _ = contact_modes(self.model, 10.3, q)
        other, ad, _ = contact_modes(build(derivatives="ad"), 10.3, q)
        np.testing.assert_allclose(dq, ad, atol=1e-9)
        for axis in (0, 1):
            np.testing.assert_allclose(modes[axis][1], other[axis][1], atol=1e-8)

    def test_phase_cut_at_slip_onset_or_release(self):
        for a, b in [(5, 0), (0, 6)]:
            with self.subTest(cos=a, sin=b):
                q = np.zeros((11, 2, 2))
                q[1, :, 0] = a, b
                shift = np.zeros_like(q)
                shift[1, :, 0] = -b, a
                panels = state_durations(prepare(self.model.fn, q, 512))
                self.assertEqual(len(panels), 4)
                gradients = np.array([gradient for _, _, gradient in panels])
                np.testing.assert_allclose(gradients.sum(axis=0), 0, atol=1e-12)
                np.testing.assert_allclose(gradients[:, :-4] @ shift.ravel(), 0, atol=1e-12)

    def test_sweep_frequency_tensor(self):
        q = self.solutions[1]
        modes, _, _ = contact_modes(self.model, self.model.scalar(10.3), q)
        self.assertAlmostEqual(modes[1][0].real.max(), 0.09406107, places=6)
        with self.assertRaises(ValueError):
            contact_modes(self.model, np.inf, q)

    def test_no_reset_is_flagged(self):
        with self.assertRaisesRegex(ValueError, "memory state"):
            contact_modes(self.model, 10.3, np.zeros(self.model.size))
