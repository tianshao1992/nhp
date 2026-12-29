"""Cross-check tiled real-pair matvecs against complex nonreciprocal port data."""

import unittest
from importlib.util import find_spec

import numpy as np

from nhp.harmonic.jenkins import pairs, phasors


@unittest.skipUnless(find_spec("warp"), "Optional warp-lang required")
class WarpTransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import warp as wp

        cls.devices = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() else [])

    def test_nonreciprocal_transfer_and_adjoint(self):
        import warp as wp

        from nhp.harmonic.warp_transfer import launch_transfer

        rng = np.random.default_rng(9191)
        # Include DC alone, short rows, a full block and an incomplete last
        # four-column group with several source entries per lane.
        for points, h in ((1, 0), (5, 1), (32, 5), (129, 3)):
            n = 3 * points
            shape = (h + 1, n, n)
            g = (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(n)
            g[0] = g[0].real
            x, y = rng.normal(size=(2, points, 3, 2 * h + 1))
            forward = pairs((g @ phasors(x).reshape(h + 1, n, 1))[..., 0])
            gh = g.conj().transpose(0, 2, 1)
            adjoint = pairs((gh @ phasors(y).reshape(h + 1, n, 1))[..., 0])
            for device in self.devices:
                with self.subTest(device=device, points=points, h=h), wp.ScopedDevice(device):
                    blocks = wp.array(g.real.copy()), wp.array(g.imag.copy())
                    a, b = wp.array(x.ravel()), wp.array(y.ravel())
                    out = wp.empty_like(a)
                    launch_transfer(blocks, a, out, False)
                    gx = out.numpy().copy()
                    launch_transfer(blocks, b, out, True)
                    ghy = out.numpy()
                    np.testing.assert_allclose(gx, forward.ravel(), rtol=1e-13, atol=1e-13)
                    np.testing.assert_allclose(ghy, adjoint.ravel(), rtol=1e-13, atol=1e-13)
                    self.assertAlmostEqual(gx @ y.ravel(), x.ravel() @ ghy, places=10)

    def test_reject_wrong_shapes_and_in_place_launch(self):
        import warp as wp

        from nhp.harmonic.warp_transfer import launch_transfer

        with wp.ScopedDevice("cpu"):
            block = wp.zeros((2, 3, 3), dtype=wp.float64)
            x = wp.zeros(9, dtype=wp.float64)
            with self.assertRaisesRegex(ValueError, "distinct vectors"):
                launch_transfer((block, block), x, x, True)
            buffer = wp.empty(10, dtype=wp.float64)
            with self.assertRaisesRegex(ValueError, "distinct vectors"):
                launch_transfer((block, block), buffer[:9], buffer[1:], False)
            with self.assertRaisesRegex(ValueError, "distinct vectors"):
                launch_transfer((block, block), x, wp.empty(8, dtype=wp.float64), False)
            with self.assertRaisesRegex(ValueError, "square harmonic"):
                launch_transfer((block, block[:1]), x, wp.empty_like(x), False)
