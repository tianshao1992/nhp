"""无需网络和大型矩阵 / Reduced fixtures for the industrial benchmark."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import sparse

from research.sparse_solvers import industrial_data as data
from research.sparse_solvers.industrial import columns, problem
from research.sparse_solvers.solvers import errors


class IndustrialTests(unittest.TestCase):
    def test_cache_integrity_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(data, "FOLDER", Path(tmp)):
            with self.assertRaises(ValueError):
                data.source("../invalid")
            with self.assertRaises(FileNotFoundError):
                data.source("gyro")
            path = Path(tmp) / "gyro.mat"
            path.write_bytes(b"bad input")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                data.source("gyro", download=True)
            self.assertEqual(path.read_bytes(), b"bad input")

    def test_sparse_load_subset_and_order(self):
        b = sparse.csc_array(np.arange(27).reshape(3, 9))
        block = columns(b, 3)
        self.assertTrue(block.flags.f_contiguous)
        np.testing.assert_array_equal(block, b[:, [0, 4, 8]].toarray())
        np.testing.assert_array_equal(columns(np.arange(3), 1), np.arange(3)[:, None])
        with self.assertRaises(ValueError):
            columns(b, 10)

    def test_weak_equation_and_sensor(self):
        # A unit error can be entirely invisible in the unscaled norm.
        a = sparse.diags([1e12, 1.0])
        b = np.array([[1e12, 1e12], [1.0, 2.0]])
        system = problem("example", a, b, sparse.csr_matrix([[0, 1]]), width=2)
        x = system.reference.copy()
        x[1, 1] = 0
        result = errors(system, x)
        self.assertLess(result["residual"], 1e-8)
        self.assertGreater(result["scaled_residual"], 1e-6)
        self.assertEqual(result["output"], 1.0)
        self.assertAlmostEqual(result["forward"], 2 / np.sqrt(5))

    def test_manufactured_data_requires_explicit_unloaded_case(self):
        a = sparse.diags([2.0, 5.0, 9.0])
        with self.assertRaises(ValueError):
            problem("BenElechi1", a)
        with self.assertRaises(ValueError):
            problem("ct20stif", [[2, 1], [0, 1]])
        system = problem("ct20stif", a)
        np.testing.assert_allclose(system.b, a @ system.reference)

    @unittest.skipUnless(
        (data.FOLDER / "fenics_rail_79841.zip").exists(), "Optional published rail input"
    )
    def test_sum_of_rail_inputs_reproduces_a_constant_field(self):
        a, b, c = data.rail(79841)
        np.testing.assert_allclose(a @ np.ones(len(b)), 3484.8 * b.sum(axis=1), atol=1e-16)
        np.testing.assert_array_equal(c @ np.ones(len(b)), [1, 0, 0, 0, 0, 0])
