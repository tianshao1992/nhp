"""离线工业输入 / Exercise the real MAT and Matrix Market readers on tiny systems."""

import unittest
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.io import mmwrite, savemat
from scipy.sparse import csc_matrix

from research.sparse_solvers import industrial_data as data
from research.sparse_solvers import max_stand as stand
from research.sparse_solvers.gyro import sweep
from research.sparse_solvers.industrial import systems
from research.sparse_solvers.solvers import measure


class IndustrialFileTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        for module in (data, stand):
            self.enterContext(patch.object(module, "FOLDER", self.folder))
            self.enterContext(
                patch.object(module, "urlopen", side_effect=AssertionError("offline"))
            )
        self.enterContext(patch.dict(data.DIGEST))
        self.enterContext(patch.dict(stand.FILES))

    def suite_file(self, name, a, **fields):
        key = name.split("/")[-1]
        path = self.folder / f"{key}.mat"
        savemat(path, {"Problem": dict(name=name, A=csc_matrix(a), **fields)})
        data.DIGEST[key] = sha256(path.read_bytes()).hexdigest()

    def test_suite_sparse_rhs_and_identity(self):
        a = np.array([[4.0, -1], [-1, 3]])
        b = np.array([[1, 0, 2, 3, 0], [0, 3, 1, 0, 4]])
        self.suite_file("BenElechi/BenElechi1", a, b=csc_matrix(b))
        (case,) = systems("BenElechi1", 3, "SuperLU")
        assert_allclose(case.reference, np.linalg.solve(a, b[:, [0, 2, 4]]), rtol=1e-12)
        for method in ("CPU-J", "SuperLU"):
            row = measure(case, method, trial=0, rtol=1e-10)
            self.assertTrue(row["passed"])
            self.assertLess(row["forward"], 1e-10)
        self.suite_file("Boeing/ct20stif", a)
        (case,) = systems("ct20stif", 1, "SuperLU")
        assert_allclose(case.b, a @ np.random.default_rng(42).standard_normal((2, 1)))
        self.suite_file("WrongGroup/ct20stif", a)
        with self.assertRaisesRegex(ValueError, "SuiteSparse"):
            data.suite("ct20stif")

    def test_rail_archive_and_sensor_indices(self):
        path = self.folder / "fenics_rail_96.zip"
        nodes = np.arange(1, 97, dtype=float)
        b = nodes[:, None] * np.arange(1, 8)
        with ZipFile(path, "w") as archive:
            for key, matrix in dict(S=np.diag(nodes), M_GAMMA=2 * np.eye(96), B=b).items():
                stream = BytesIO()
                mmwrite(stream, matrix if key == "B" else csc_matrix(matrix))
                archive.writestr(f"ODE_96_{key}.mtx", stream.getvalue())
        data.DIGEST[path.stem] = sha256(path.read_bytes()).hexdigest()
        (case,) = systems("rail-96", 7, "SuperLU")
        assert_allclose(case.reference, b / (nodes[:, None] + 2), rtol=1e-12)
        # 节点从 1 开始 / Quadratic probe detects index shifts in zero-sum rows.
        assert_array_equal(case.observer @ nodes, [154, 121, 8, 8, 159, 190])
        assert_array_equal(case.observer @ nodes**2, [10300, 7925, 752, 816, 16591, 19186])

    def test_gyro_mat_against_coupled_real_equations(self):
        k = np.array([[5.0, -1], [-1, 3]])
        m = 1e-8 * np.array([[2, 0.3], [0.3, 1]])
        b, c = np.array([1.0, 2]), np.array([[0, 1], [1, -1]])
        names = ["tip", "gap"]
        aux = dict(M=csc_matrix(m), B=csc_matrix(b[:, None]), C=csc_matrix(c), cname=names)
        self.suite_file("Oberwolfach/gyro", k, aux=aux)
        (case,) = systems("gyro", 1, "SuperLU")
        assert_allclose(case.observer @ case.reference[:, 0], c @ np.linalg.solve(k, b))
        rows = list(sweep(data.suite("gyro"), hz=[1800, 2600]))
        self.assertCountEqual([r["hz"] for r in rows], [1800, 2600] * 2)
        for row in rows:
            self.assertTrue(row["passed"])
            w = 2 * np.pi * row["hz"]
            a, d = k - w**2 * m, w * 1e-6 * k
            # 独立实块解 / Real and imaginary parts for the exp(iωt) convention.
            u = np.linalg.solve(np.block([[a, -d], [d, a]]), np.r_[0.055e-6 * b, 0, 0])
            y = c @ (u[:2] + 1j * u[2:])
            self.assertEqual(row["channel"], names[np.argmax(abs(y))])
            for name, expected in zip(names, y, strict=True):
                actual = row[f"{name}_amplitude"] * np.exp(1j * np.deg2rad(row[f"{name}_deg"]))
                assert_allclose(actual, expected, rtol=1e-9)

    def test_max_mat_boundary_terms_and_mass(self):
        parts = []
        for i, (name, n) in enumerate(zip(stand.FILES, (10, 30, 6, 23), strict=True)):
            e, a = np.diag([i + 2.0, 5]), np.array([[-2.0, 1], [1, -3]])
            a1, a2 = np.diag([0.02, 0.01]), np.diag([0.01, 0.04])
            b = 1e-5 * np.arange(1, 2 * n + 1).reshape(2, n)
            c = np.column_stack([np.linspace(0, 1, n), np.linspace(1, 0, n)])
            fields = dict(E=e, A=a, A1=a1, B=b, C=c)
            if i == 0:
                fields["A2"] = a2
            path = self.folder / name
            savemat(path, {key: csc_matrix(value) for key, value in fields.items()})
            stand.FILES[name] = sha256(path.read_bytes()).hexdigest()
            # 仅底座包含地面换热 / Ground convection applies only to the base.
            lhs = e - 10 * a + (1000 * a1 + 100 * a2 if i == 0 else 100 * a1)
            parts.append((lhs, e, b, c))

        (_, _, first, _), (_, flux, second, _) = stand.trace(2)
        temperatures = []
        for i, (lhs, e, b, c) in enumerate(parts):
            x = np.linalg.solve(lhs, 340.5 * b[:, (9, 9, 1, 0)[i]])
            temperatures.append(c @ x)
            assert_allclose(first[i], c @ x, atol=1e-10, rtol=0)
            x = np.linalg.solve(lhs, e @ x + 10 * b @ flux[i])
            assert_allclose(second[i], c @ x, atol=1e-10, rtol=0)
        expected = 1000 * (temperatures[1][8] - temperatures[0][7])
        assert_allclose(flux[0][7], expected, atol=1e-8, rtol=0)
