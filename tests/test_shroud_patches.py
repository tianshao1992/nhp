"""Conservation, full-field checks, stick rejection and recovery at fixed resolution."""

import unittest
from importlib import import_module
from importlib.util import find_spec
from math import tau
from unittest.mock import patch

import numpy as np
from scipy import sparse

from nhp.forces.jenkins import Law
from nhp.harmonic.jenkins import refine_jenkins
from papers.geometry import MESH
from papers.shroud import Case, Sector, Surface, correct, interpolate, recover, sectors, surface

study = import_module("papers.2020_blade_root_joint.patches")
cached = unittest.skipUnless(find_spec("skfem") and MESH.is_file(), "needs scikit-fem and H8")


class PatchTests(unittest.TestCase):
    def test_failed_stick_seed_reuses_previous_at_same_resolution(self):
        face = Surface(np.ones(1), sparse.eye(3, format="csr"))
        maps = [np.eye(4), np.eye(4)]
        first, _ = study.evaluate(1, 2798, face, maps, 3.0, 128)
        with patch.object(
            face, "solve", side_effect=[RuntimeError("No convergence"), first.orbit]
        ) as call:
            _, row = study.evaluate(1, 2800, face, maps, 3.0, 128, first)
        self.assertEqual(row["seed"], "previous")
        self.assertIn("No convergence", row["failures"])
        self.assertIs(call.call_args.kwargs["initial"], first.orbit.displacement)
        self.assertEqual([item.args[1].samples for item in call.call_args_list], [128, 128])

    def test_midline_splits_mass_and_virtual_work(self):
        for n in (3, 6, 9, 15):
            nodes = np.linspace(0, 1, n + 1)
            r, z = np.meshgrid(nodes + 2, nodes)
            face = np.column_stack((r.ravel(), np.zeros(r.size), z.ravel()))
            w = np.ones(n + 1) / n
            w[[0, -1]] *= 0.5
            area = np.outer(w, w).ravel()
            surf = surface(face, area, 2)
            np.testing.assert_allclose(surf.area, 0.25, atol=1e-14)
            np.testing.assert_allclose(surf.lift @ np.repeat(surf.area, 3), np.repeat(area, 3))
            np.testing.assert_allclose(surf.lift.T @ np.ones(3 * r.size), 1)
            rng = np.random.default_rng(n)
            u, f = rng.normal(size=3 * r.size), rng.normal(size=12)
            self.assertAlmostEqual(u @ (surf.lift @ f), (surf.lift.T @ u) @ f)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            surface(np.vstack([face[:-1], face[0]]), area, 2)
        with self.assertRaises(ValueError):
            surface(face, area, 16)

    def test_net_load_corrects_inaccurate_prediction(self):
        # Simple three-DOF surrogate. EO4 axial observable is half the jump.
        frame = Sector(
            sparse.eye(3, format="csr"),
            sparse.diags([3e6, 4e6, 5e6], format="csr"),
            sparse.csr_matrix(np.vstack([np.eye(3), [0.7, 0.5, 1]])),
            np.array([0.0, 0.0, 0.5]),
        )
        hz = 80.0
        full = [frame.direct(h * tau * hz) for h in range(4)]
        face = Surface(np.ones(1), sparse.eye(3, format="csr"))
        law = Law(0.22, 0.1, 0.12, 0.3)
        expected = face.solve(full, law)
        bad = [full[0]] + [a * 1.01 for a in full[1:]]
        seed = Case(face, law, face.solve(bad, law))
        with self.assertRaises(ArithmeticError):
            list(recover([frame, frame], hz, [seed]))
        case, errors = correct([frame, frame], hz, bad, seed, "scipy")
        with self.assertRaises(ArithmeticError):
            correct([frame, frame], hz, bad, seed, "scipy", limit=len(errors) - 2)
        _, last = correct([frame, frame], hz, bad, seed, "scipy", limit=len(errors) - 1)
        np.testing.assert_allclose(last, errors)
        self.assertGreater(errors[0], 1e-3)
        self.assertLess(errors[-1], 2e-9)
        np.testing.assert_allclose(case.orbit.displacement, expected.displacement, atol=2e-9)
        [(case, row)] = recover([frame, frame], hz, [seed], responses=bad)
        self.assertGreater(row["first_jump_um"], 1e-3)
        self.assertLess(row["jump_um"], 2e-9)
        self.assertGreaterEqual(row["field_bound_N"], row["fe_N"])
        self.assertLess(row["field_bound_N"], 1e-6)
        self.assertLess(row["balance_uJ"], 1e-7)

    @cached
    def test_full_fe_tiny_slip_is_missed_with_64_steps(self):
        frames, w, x = sectors(1)
        base = [frames[h % 2].direct(h * tau * 2800) for h in range(4)]
        surf = surface(x, w, 0)
        result = refine_jenkins(
            *surf.project(base), w, Law(0.22, 0.1, 4.92, 0.30, 64), max_samples=256
        )
        coarse, fine = result[:2]
        self.assertEqual(sum(coarse.orbit.slipped), 0)
        self.assertGreater(coarse.violation, 6e-4)
        self.assertEqual(sum(fine.orbit.slipped), 2)
        self.assertFalse(result[-1].passed)
        self.assertAlmostEqual(fine.orbit.work.sum(), 0.0014766, delta=1e-6)
        cases = [Case(surf, r.law, r.orbit) for r in result]
        for _, row in recover(frames, 2800, cases):
            self.assertLess(row["fe_N"], 1e-7)
            self.assertLess(row["reaction_N"], 1e-8)

    @cached
    def test_modal_increment_and_full_field_independent_of_legacy_map(self):
        frames, w, x = sectors(1)
        modes = [frame.modes() for frame in frames]
        ref = 2800
        full = [frames[h % 2].direct(h * tau * ref) for h in range(4)]
        base = interpolate(full, modes, ref, ref)
        np.testing.assert_array_equal(base, full)
        for d, count in ((1, 0), (2, 2), (0, 4)):
            case, _ = study.evaluate(1, ref, surface(x, w, d), base, 0.105, 128)
            self.assertEqual(np.count_nonzero(case.orbit.opened), count)
            self.assertAlmostEqual(abs(case.axial), 4.0284, delta=0.0003)
        [(case, row)] = recover(frames, ref, [case])
        self.assertLess(row["jump_um"], 2e-9)
        self.assertAlmostEqual(case.orbit.opened.max(), 0.117, delta=0.001)
