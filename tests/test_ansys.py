"""Synthetic Matrix Market fixtures for the MAPDL matrix adapter."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from nhp.fem.ansys import read_ansys


class AnsysTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.mass = self.write("M.mtx", "coordinate real symmetric", "2 2 2\n1 1 2\n2 2 1")
        self.stiffness = self.write(
            "K.mtx", "coordinate real symmetric", "2 2 3\n1 1 4.0D+01\n2 1 -1.0d+01\n2 2 20"
        )

    def write(self, name, header, entries):
        path = self.root / name
        path.write_text(f"%%MatrixMarket matrix {header}\n% fixture\n{entries}\n", encoding="ascii")
        return path

    def test_solver_order_and_symmetric_expansion(self):
        model = read_ansys(self.mass, self.stiffness, dofs=((41, "UX"), (7, "UZ")))
        self.assertEqual(model.index(7, "UZ"), 1)
        self.assertEqual(model.K.format, "csr")
        np.testing.assert_array_equal(model.K.toarray(), [[40, -10], [-10, 20]])
        np.testing.assert_array_equal(model.M.toarray(), np.diag([2, 1]))
        self.assertEqual(model.C.nnz, 0)
        physical = model.to_model()
        self.assertEqual(physical.Nf, 2)
        np.testing.assert_array_equal(physical.K.numpy(), model.K.toarray())

    def test_general_matrix_keeps_both_triangles_and_combines_duplicates(self):
        damping = self.write(
            "C.mtx", "coordinate real general", "2 2 3\n1 2 0.25\n2 1 -0.5\n1 2 0.25"
        )
        model = read_ansys(self.mass, self.stiffness, damping)
        self.assertIsNone(model.dofs)
        np.testing.assert_array_equal(model.C.toarray(), [[0, 0.5], [-0.5, 0]])

    def test_fortran_exponents_across_multiple_read_buffers(self):
        n = 4096
        entries = "\n".join(f"{i} {i} {i}.0D-02" for i in range(1, n + 1))
        path = self.write("质量.mtx", "coordinate real general", f"{n} {n} {n}\n{entries}")
        model = read_ansys(path, path)
        self.assertEqual(model.M.nnz, n)
        np.testing.assert_allclose(model.M.diagonal(), np.arange(1, n + 1) / 100)

    def test_rejects_unsupported_headers_before_loading_values(self):
        for header in (
            "coordinate complex general",
            "coordinate pattern general",
            "array real general",
        ):
            with self.subTest(header=header), self.assertRaisesRegex(ValueError, "real-valued"):
                path = self.write("invalid.mtx", header, "2 2" if "array" in header else "2 2 1")
                read_ansys(path, self.stiffness)
