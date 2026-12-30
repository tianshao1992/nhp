"""Caller-owned Warp buffers for compensated CSR actions."""

import unittest
from importlib.util import find_spec

import numpy as np
from numpy.testing import assert_array_equal
from scipy import sparse


@unittest.skipUnless(find_spec("warp"), "Optional warp-lang required")
class DeviceBufferTests(unittest.TestCase):
    def setUp(self):
        import warp as wp

        from nhp.fem.warp_compensated import CompensatedCSR

        self.wp = wp
        self.operator = CompensatedCSR

    def check_buffers(self, device):
        wp = self.wp
        rng = np.random.default_rng(1287)
        a = sparse.csr_matrix(rng.normal(size=(8, 13)))
        op = self.operator(a, device=device)
        n = 6
        x, low = [wp.empty((13, n), dtype=wp.float64, device=device) for _ in range(2)]
        out, tail = [wp.empty((8, n), dtype=wp.float64, device=device) for _ in range(2)]
        pointers = out.ptr, tail.ptr
        for _ in range(3):
            h = rng.normal(size=(13, n))
            e = h * 2.0**-54
            x.assign(h)
            low.assign(e)
            op.apply_device(x, low, out, tail)
            wp.synchronize_device(op.device)
            exact = op.apply(h.view(complex), e.view(complex))
            self.assertTrue(np.any(exact[1]))
            self.assertEqual((out.ptr, tail.ptr), pointers)
            for actual, expected in zip((out, tail), exact, strict=True):
                assert_array_equal(actual.numpy(), expected.view(float))
            assert_array_equal(x.numpy(), h)
            assert_array_equal(low.numpy(), e)
        empty = self.operator(sparse.csr_matrix(a.shape), device=device)
        empty.apply_device(x, low, out, tail)
        wp.synchronize_device(op.device)
        assert_array_equal(out.numpy(), 0.0)
        assert_array_equal(tail.numpy(), 0.0)

    def test_host_buffers_reused_for_rectangular_and_empty_actions(self):
        self.check_buffers("cpu")

    def test_cuda_buffers_and_device_mismatch(self):
        wp = self.wp
        if not wp.is_cuda_available():
            self.skipTest("No CUDA device")
        self.check_buffers("cuda:0")
        op = self.operator(sparse.eye(3, format="csr"), device="cuda:0")
        u, v, y, z = [wp.zeros((3, 2), dtype=wp.float64, device="cuda:0") for _ in range(4)]
        with self.assertRaises(ValueError):
            op.apply_device(u, v, y, wp.zeros((3, 2), dtype=wp.float64, device="cpu"))
        stream = wp.Stream("cuda:0")
        wp.synchronize_device("cuda:0")
        with wp.ScopedStream(stream):
            u.fill_(3.0)
            v.fill_(2.0**-55)
            op.apply_device(u, v, y, z)
        wp.synchronize_stream(stream)
        assert_array_equal(y.numpy(), 3.0)
        assert_array_equal(z.numpy(), 2.0**-55)

    def test_overlapping_contiguous_views_are_rejected_before_writing(self):
        wp = self.wp
        op = self.operator(sparse.eye(4, format="csr"))
        buf = wp.ones((17, 1), dtype=wp.float64, device="cpu")
        a, b, c, d = [buf[i : i + 4] for i in (0, 4, 8, 12)]
        for p, q in [(a, d), (c, b), (c, c), (buf[7:11], d), (c, buf[11:15])]:
            with self.assertRaisesRegex(ValueError, "Overlapping"):
                op.apply_device(a, b, p, q)
            assert_array_equal(buf.numpy(), 1.0)
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            op.apply_device(a, b, op._value.reshape((4, 1)), d)
        # Adjacent buffers in the same allocation are safe.
        b.fill_(2.0**-56)
        op.apply_device(a, b, c, d)
        assert_array_equal(c.numpy(), 1.0)
        assert_array_equal(d.numpy(), 2.0**-56)

    def test_invalid_layout_and_wrong_column_counts(self):
        wp = self.wp
        op = self.operator(sparse.eye(4, format="csr"))
        x, low, out, tail = [wp.zeros((4, 3), dtype=wp.float64, device="cpu") for _ in range(4)]
        for bad in (
            np.zeros((4, 3)),
            wp.zeros((4, 3), dtype=wp.float32, device="cpu"),
            wp.zeros((4, 4), dtype=wp.float64, device="cpu"),
            wp.zeros((4, 6), dtype=wp.float64, device="cpu")[:, ::2],
            wp.zeros(12, dtype=wp.float64, device="cpu"),
        ):
            for i in range(4):
                args = [x, low, out, tail]
                args[i] = bad
                with self.assertRaises(ValueError):
                    op.apply_device(*args)
