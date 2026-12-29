"""EO4 benchmark checks for a small fixture and an optional independent H8 solve."""

import unittest
from dataclasses import replace
from importlib.util import find_spec

import numpy as np
from scipy import sparse

from nhp.forces.jenkins import Law
from nhp.harmonic.distributed import JenkinsBalance, PhaseGrid
from nhp.harmonic.jenkins import pairs
from papers.geometry import MESH
from papers.shroud import Case, Sector, sectors, surface
from research.cuda_fem.warp_distributed import CASES, _certify, _compare, benchmark, gradient


class ShroudBenchmarkTests(unittest.TestCase):
    def test_orbit_comparison_rejects_a_changed_slip_map(self):
        law = Law(1.0, 1.0, 0.25, 0.3)
        eq = JenkinsBalance(np.zeros((2, 3, 3)), np.array([[0, 0, 0], [0, 1, 0]]), [1.0], law)
        a = eq.newton()
        self.assertEqual(_compare(a, a), 0)
        with self.assertRaises(AssertionError):
            _compare(a, replace(a, slipped=~a.slipped))

    def test_independent_checks_detect_invalid_adjoint_and_reaction(self):
        frame = Sector(
            sparse.eye(3, format="csr"),
            sparse.diags([1.2e6, 1.5e6, 1.8e6], format="csr"),
            sparse.csr_matrix(np.vstack([np.eye(3), [0.5, 0.7, 1.0]])),
            np.array([0.0, 0.0, 0.5]),
        )
        hz = 106
        frames = [frame, frame]
        face = surface(None, np.ones(1), 0)
        law, grid = Law(0.5, 0.4, 0.11, 0.3, 48), PhaseGrid(2)
        data = face.project([frame.direct(2 * np.pi * h * hz) for h in range(4)])
        eq = JenkinsBalance(*data, face.area, law, grid=grid)
        orbit = eq.newton()
        case = Case(face, law, orbit, grid)
        q = pairs(orbit.displacement.reshape(eq.free.shape))
        adj = eq.linearize(q).solve(gradient(case), transpose=True)
        row = _certify(frames, hz, case, eq, adj)
        self.assertLess(row["field_bound_N"], 1e-9)
        self.assertGreater(row["open_points"], 0)
        with self.assertRaisesRegex(ArithmeticError, "adjoint"):
            _certify(frames, hz, case, eq, 2 * adj)
        wrong = replace(case, orbit=replace(orbit, reaction=0.9 * orbit.reaction))
        with self.assertRaisesRegex(ArithmeticError, "FE recovery"):
            _certify(frames, hz, wrong, eq, adj)

    @unittest.skipUnless(
        MESH.is_file() and find_spec("warp") and find_spec("skfem"),
        "requires Warp, scikit-fem and cached H8 input",
    )
    def test_four_patch_all_stick_start(self):
        result = benchmark(sectors(1), CASES[0], "cpu", 1)
        self.assertEqual(len(result["trials"]), 1)
        for key in ("cpu", "warp"):
            row = result["trials"][0][key]
            self.assertAlmostEqual(row["axial_um"], 7.127547344, delta=1e-7)
            self.assertEqual(row["slip_points"], 4)
            self.assertLess(row["balance_uJ"], 1e-6)
            self.assertAlmostEqual(row["slopes"]["preload"], 1.111941758, delta=1e-6)
