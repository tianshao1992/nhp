"""Synthetic assembled text fixtures for the Abaqus reader."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import isspmatrix_csr

from nhp.fem.abaqus import read_abaqus


class AbaqusTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))

    def write(self, name, data):
        path = self.folder / f"job_{name}1.mtx"
        path.write_text(data, encoding="utf-8")
        return path

    def test_shared_mapping_preserves_negative_nodes_and_missing_rows(self):
        mass = self.write("MASS", "** test\n21,2,21,2,1.2D+0\n21,2,21,2,8d-1")
        stiffness = self.write("STIF", "21,2,21,2,7\n-3,1,21,2,-2\n21,2,-3,1,-2")
        damping = self.write("DMPV", "21,1,21,1,0.75")
        model = read_abaqus(mass, stiffness, damping)
        self.assertEqual(model.dofs, ((-3, 1), (21, 1), (21, 2)))
        self.assertEqual(model.index(21, 2), 2)
        self.assertTrue(all(isspmatrix_csr(a) for a in (model.M, model.K, model.C)))
        np.testing.assert_array_equal(model.M.toarray(), np.diag([0, 0, 2]))
        np.testing.assert_array_equal(model.K.toarray(), [[0, 0, -2], [0, 0, 0], [-2, 0, 7]])
        np.testing.assert_array_equal(model.C.toarray(), np.diag([0, 0.75, 0]))

    def test_triangles_follow_requested_equation_order(self):
        mass = self.write("MASS", "6,1,6,1,1\n9,1,9,1,2")
        stiffness = self.write("STIF", "6,1,9,1,-1\n9,1,9,1,3")
        model = read_abaqus(mass, stiffness, storage="lower", dofs=[(9, 1), (6, 1)])
        np.testing.assert_array_equal(model.K.toarray(), [[3, -1], [-1, 0]])
        np.testing.assert_array_equal(model.M.toarray(), [[2, 0], [0, 1]])
        self.assertEqual(model.C.nnz, 0)
        physical = model.to_model()
        self.assertEqual(physical.Nf, 2)
        np.testing.assert_array_equal(physical.K.numpy(), model.K.toarray())
        upper = read_abaqus(mass, stiffness, storage="upper")
        np.testing.assert_array_equal(upper.K.toarray(), [[0, -1], [-1, 3]])
        with self.assertRaisesRegex(ValueError, "triangle"):
            read_abaqus(mass, stiffness, storage="lower")
        with self.assertRaisesRegex(ValueError, "omits"):
            read_abaqus(mass, stiffness, dofs=[(6, 1)])

    def test_coordinate_size_and_unsymmetric_entries(self):
        mass = self.write("MASS", "1 1 2")
        stiffness = self.write("STIF", "1,2,3\n2,1,-2")
        model = read_abaqus(mass, stiffness, format="coordinate")
        self.assertIsNone(model.dofs)
        np.testing.assert_array_equal(model.M.toarray(), [[2, 0], [0, 0]])
        np.testing.assert_array_equal(model.K.toarray(), [[0, 3], [-2, 0]])
        padded = read_abaqus(mass, stiffness, format="coordinate", size=10000)
        self.assertEqual(padded.M.shape, (10000, 10000))
        self.assertEqual(padded.K.nnz, 2)
        with self.assertRaises(ValueError):
            read_abaqus(mass, stiffness, format="coordinate", size=1)

    def test_malformed_data_identifies_file_and_line(self):
        for format, row in [
            ("matrix-input", "1,2,3"),
            ("matrix-input", "1,1,1,1,1,5"),
            ("matrix-input", "1,0,1,2,3"),
            ("coordinate", "1,1,nan"),
            ("coordinate", "0,1,2"),
            ("coordinate", "1,,2"),
        ]:
            with self.subTest(format=format, row=row):
                bad = self.write("MASS", "** header\n" + row)
                with self.assertRaisesRegex(ValueError, "MASS1.mtx:2"):
                    read_abaqus(bad, bad, format=format)

    def test_empty_files_and_invalid_options_are_rejected(self):
        path = self.write("MASS", "")
        for kwargs in ({}, {"format": "element"}, {"storage": "auto"}, {"size": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                read_abaqus(path, path, **kwargs)
