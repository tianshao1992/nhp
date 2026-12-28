"""Independent total/updated Lagrangian checks on T10, H8 and H20."""

import unittest
from importlib.util import find_spec

import numpy as np
from scipy import sparse

from research.mistuning import finite_spin, spin_batch
from research.mistuning.prestress import gradients
from research.sector_mesh.t10 import EDGES, assemble_t10

MAT = dict(young=220e9, poisson=0.3)
THERMAL = 1.2e-5 * 28


def tetra():
    corners = np.vstack([np.zeros(3), np.eye(3)])
    x = np.vstack([corners, corners[EDGES].mean(axis=1)])
    x[4, 2] += 0.015
    return x, np.arange(10)[None, :]


def hex_mesh(width):
    from skfem import ElementHex1, ElementHexS2

    from research.mistuning.td45_quadrature import HEX

    x = (ElementHexS2() if width == 20 else ElementHex1()).doflocs.copy()
    x[-1, 2] += 0.02
    return x, np.argsort(HEX[:width])[None, :]


def relative(x, ref):
    return np.linalg.norm(x - ref) / np.linalg.norm(ref)


class SpinBatchTest(unittest.TestCase):
    def check_green(self, x, cells):
        # Repeat an element across batch boundaries to exercise duplicate scatter.
        cells = np.repeat(cells, 3, axis=0)
        rng = np.random.default_rng(182)
        u = rng.normal(0, 1e-3, x.shape)
        q = rng.normal(size=x.shape)
        op = spin_batch.Tangent(x, cells, **MAT, block=2)
        k, f = op(u, THERMAL)
        ref, force = finite_spin.tangent(x, cells, u, **MAT, thermal=THERMAL)
        self.assertLess(relative(k.toarray(), ref.toarray()), 1e-13)
        self.assertLess(relative(f, force), 1e-12)
        step = 1e-6
        fd = (op(u + step * q, THERMAL)[1] - op(u - step * q, THERMAL)[1]) / (2 * step)
        self.assertLess(relative(k @ q.ravel(), fd), 1e-8)
        self.assertLess(relative(k.toarray(), k.T.toarray()), 1e-13)
        self.assertLess(relative(op(u, THERMAL)[1], f), 1e-14)

    def test_t10_green(self):
        self.check_green(*tetra())

    @unittest.skipUnless(find_spec("skfem"), "H8 and H20 require scikit-fem")
    def test_hex_green(self):
        for width in (8, 20):
            with self.subTest(width=width):
                self.check_green(*hex_mesh(width))

    def test_jaumann_virtual_work(self):
        # Independent transport of Cauchy stress at fixed initial volume. The omitted
        # volume-rate term would be σ:grad(v) div(q). No library tangent enters here.
        x, cells = tetra()
        rng = np.random.default_rng(25)
        u = rng.normal(0, 0.013, x.shape)
        v, q = rng.normal(size=(2, *x.shape))
        k, f = spin_batch.Tangent(x, cells, law="log", **MAT)(u, THERMAL)
        mu = MAT["young"] / (2 * (1 + MAT["poisson"]))
        lam = 2 * mu * MAT["poisson"] / (1 - 2 * MAT["poisson"])
        eye = np.eye(3)

        def hooke(strain):
            return lam * np.trace(strain) * eye + 2 * mu * strain

        def work(t):
            value = 0.0
            for _, grad, w in gradients(x, cells):
                F = eye + u.T @ grad[0]
                g = grad[0] @ np.linalg.inv(F)
                left, s, _ = np.linalg.svd(F)
                sigma = hooke(left @ np.diag(np.log(s)) @ left.T - THERMAL * eye)
                L = q.T @ g
                W = (L - L.T) / 2
                D = (L + L.T) / 2
                rate = hooke(D) + W @ sigma - sigma @ W
                test = v.T @ g @ np.linalg.inv(eye + t * L)
                value += w[0] * np.linalg.det(F) * np.sum(test * (sigma + t * rate))
            return value

        self.assertAlmostEqual(work(0) / (v.ravel() @ f), 1.0, places=11)
        step = 1e-6
        fd = (work(step) - work(-step)) / (2 * step)
        self.assertAlmostEqual((v.ravel() @ (k @ q.ravel())) / fd, 1.0, places=8)

    def test_elastic_rigid_rotation_and_invalid_geometry(self):
        x, cells = tetra()
        u = x @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]) - x
        for law in ("green", "log"):
            op = spin_batch.Tangent(x, cells, law=law, **MAT)
            self.assertLess(np.linalg.norm(op(u)[1]) / MAT["young"], 1e-12)
            with self.assertRaisesRegex(ValueError, "Jacobian"):
                op(-2 * x)
            with self.assertRaises(ValueError):
                op(u.astype(complex))
        for options in (dict(law="unknown"), dict(block=0)):
            with self.assertRaises(ValueError):
                spin_batch.Tangent(x, cells, **MAT, **options)

    def test_t10_rotating_equilibrium(self):
        x, cells = tetra()
        mass = assemble_t10(x, cells, density=7840, **MAT).M
        free = np.repeat(x[:, 2] > 0.05, 3)
        trace = sparse.eye(x.size, format="csr")[:, free]
        options = dict(speed=70.0, thermal=THERMAL, steps=2, axis=1)
        ref = finite_spin.equilibrium(x, cells, mass, trace, **MAT, **options)
        op = spin_batch.Tangent(x, cells, **MAT)
        state = spin_batch.equilibrium(op, mass, trace, **options)
        self.assertLess(relative(state.displacement, ref.displacement), 1e-11)
        self.assertLess(relative(state.stiffness.toarray(), ref.stiffness.toarray()), 1e-12)
        with self.assertRaisesRegex(ArithmeticError, "Step"):
            spin_batch.equilibrium(op, mass, trace, limit=1, **options)
        with self.assertRaises(ValueError):
            spin_batch.equilibrium(op, mass, trace.astype(complex), **options)
