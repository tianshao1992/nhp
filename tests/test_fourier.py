"""Fourier layout, derivative conventions and the AD path used by sampled forces."""

import unittest
from math import tau

import torch

from nhp import HarmonicBalance, Model
from nhp.harmonic import HarmonicBalance as HB
from nhp.harmonic.fourier import analyze, phase_history, synthesize
from nhp.harmonic.model import Model as PhysicalModel


class FourierTests(unittest.TestCase):
    def test_public_imports(self):
        self.assertIs(HB, HarmonicBalance)
        self.assertIs(Model, PhysicalModel)

    def test_phases_and_derivatives(self):
        pairs = torch.tensor(
            [[[2, 3], [1, 2]], [[0, 1], [1, 0]], [[2, 0], [0, -1]]], dtype=torch.float64
        )
        for n in (5, 6, 64):
            t = torch.arange(n, dtype=pairs.dtype) * (tau / n)
            s, c = t.sin(), t.cos()
            s2, c2 = (2 * t).sin(), (2 * t).cos()
            expected = (
                torch.stack((2 + s + 2 * c2, 3 + c - s2)),
                torch.stack((c - 4 * s2, -s - 2 * c2)),
                torch.stack((-s - 8 * c2, -c + 4 * s2)),
            )
            batch = phase_history(pairs, n)
            for order, ref in enumerate(expected):
                torch.testing.assert_close(batch[order], ref, rtol=1e-13, atol=1e-13)
                torch.testing.assert_close(synthesize(pairs, n, order), ref)
            recovered = analyze(batch[0])
            exact = pairs.clone()
            exact[0, 1] = 0
            torch.testing.assert_close(recovered[:3], exact)

    def test_singletons_and_nyquist(self):
        dc = torch.tensor([[3.0]], dtype=torch.float64)
        torch.testing.assert_close(synthesize(analyze(dc), 1), dc)
        signal = torch.tensor([[1.0, -1.0, 1.0, -1.0]])
        torch.testing.assert_close(analyze(signal)[-1], signal.new_tensor([[1.0], [0.0]]))

    def test_autograd_ignores_dummy_sine(self):
        q = torch.randn(3, 2, 2, dtype=torch.float64, requires_grad=True)
        loss = analyze(synthesize(q, 12))[:3].square().sum()
        expected = 2 * q.detach()
        expected[0, 1] = 0
        torch.testing.assert_close(torch.autograd.grad(loss, q)[0], expected)

    def test_grid_must_resolve_complete_pairs(self):
        q = torch.zeros(3, 2, 1)
        for n in (0, 4, 5.5):
            with self.assertRaises(ValueError):
                synthesize(q, n)
        with self.assertRaises(ValueError):
            synthesize(q, 7, order=3)
        with self.assertRaises(ValueError):
            analyze(q)
