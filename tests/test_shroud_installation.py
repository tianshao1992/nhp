"""Interference, equilibrium preloads and dynamic contact with existing clearances."""

import unittest
from dataclasses import replace
from importlib import import_module
from importlib.util import find_spec
from math import tau

import numpy as np
from scipy import sparse

from nhp.fem import normal_contact
from nhp.forces.jenkins import Law
from papers.geometry import MESH
from papers.shroud import Anchor, Sector, Surface

install = import_module("papers.2003_friction_interface.installation")


class NormalContactTests(unittest.TestCase):
    def test_elastic_relief_and_one_active_patch(self):
        # Both free overlaps positive. Coupling to the first point opens the second.
        g = np.array([[1.0, 0.5], [0.5, 1.0]])
        k = np.array([2.0, 3.0])
        delta = np.array([3.0, 0.8])
        state = normal_contact(g, k, delta)
        np.testing.assert_allclose(state.load, [2, 0], atol=1e-13)
        np.testing.assert_allclose(state.gap, [0, 0.2], atol=1e-13)
        np.testing.assert_allclose(state.derivative(np.eye(2)), np.diag([2 / 3, 0]), atol=1e-13)
        g[0, 0] = 0
        self.assertEqual(state.flexibility[0, 0], 1.0)
        with self.assertRaises(ValueError):
            state.load[0] = 0

    def test_closing_one_patch_can_pull_another_into_contact(self):
        # Clipping the uncoupled pressure before the solve would miss this case.
        g = np.array([[1.0, -0.8], [-0.8, 1.0]])
        d = np.array([1.0, -0.1])
        k = np.array([2.0, 3.0])
        state = normal_contact(g, k, d)
        self.assertTrue(np.all(state.load > 0))
        direction = np.array([-0.3, 0.4])
        left, right = [normal_contact(g, k, d + s * direction).load for s in [-1e-5, 1e-5]]
        np.testing.assert_allclose(state.derivative(direction), (right - left) / 2e-5, atol=1e-9)
        dk = np.array([0.7, 1.2])
        left, right = [normal_contact(g, k + s * dk, d).load for s in [-1e-5, 1e-5]]
        np.testing.assert_allclose(
            state.derivative(state.load * dk / k**2), (right - left) / 2e-5, atol=1e-9
        )

    def test_stiff_limit_and_zero_pressure_transition(self):
        contact = normal_contact([[0.5]], [1e8], [2.0])
        self.assertAlmostEqual(contact.load[0], 4, delta=1e-7)
        self.assertAlmostEqual(contact.derivative([1])[0], 2, delta=5e-8)
        clear = normal_contact([[0.5]], [2.0], [-1.0])
        np.testing.assert_array_equal(clear.derivative([3]), [0.0])
        with self.assertRaisesRegex(ArithmeticError, "switching"):
            normal_contact([[0.5]], [2.0], [0.0]).derivative([1.0])

    def test_force_and_active_set_survive_cancellation(self):
        for g, k, d in [(0.2, 1e19, 0.1), (0.5, 1e18, 2.0), (0.5, 1e11, 2.0)]:
            state = normal_contact([[g]], [k], [d])
            self.assertAlmostEqual(state.load[0], d / (g + 1 / k))
            self.assertAlmostEqual(k * state.compression[0], state.load[0])
            self.assertEqual(state.gap[0], 0)
            self.assertAlmostEqual(state.derivative([1])[0], 1 / (g + 1 / k))
        with self.assertRaisesRegex(ArithmeticError, "switching"):
            normal_contact([[0.5]], [1e18], [1e-12]).derivative([1.0])

    def test_reject_indeterminate_force_split_but_allow_disparate_scales(self):
        for k in (1e15, 1e16):
            with self.assertRaisesRegex(ArithmeticError, "individual"):
                normal_contact(np.ones((2, 2)), [k, k], [1, 1])
        state = normal_contact(np.diag([1e-9, 1e9]), [1e9, 1e-9], [2e-9, 2e9])
        np.testing.assert_allclose(state.load, [1, 1], rtol=1e-8)
        np.testing.assert_allclose(state.derivative([2e-9, 2e9]), [1, 1])

    def test_invalid_static_systems(self):
        for g, k, d in [
            ([[-1]], [2], [1]),
            ([[1, 0], [0.5, 1]], [1, 1], [1, 2]),
            ([[1]], [0], [1]),
            ([[np.nan]], [1], [1]),
            ([[1]], [1], [1j]),
            ([[1]], [2, 3], [1]),
        ]:
            with self.assertRaises(ValueError):
                normal_contact(g, k, d)


class InstallationTests(unittest.TestCase):
    def setUp(self):
        self.area = np.array([0.4, 0.6])
        # One low-order structure, two distinct patches, symmetric normal/shear coupling.
        values = np.array([1.2, 1.5, 1.8]) * 1e6
        b = np.vstack((np.eye(3), np.diag([0.8, 1.2, 1.0])))
        b[0, 1] = 0.2
        rows = np.vstack([b, [0.5, 0.7, 1.0]])
        s = Sector(
            sparse.eye(3, format="csr"),
            sparse.diags(values, format="csr"),
            sparse.csr_matrix(rows),
            np.array([0.0, 0.0, 0.5]),
        )
        self.frames = [s, s]
        self.hz = 106.0
        self.model = Anchor(
            Surface(self.area, sparse.eye(6, format="csr")),
            Law(0.5, 0.4, 0.11, 0.3, 64),
            [s.direct(tau * self.hz * h) for h in range(4)],
            [(values, rows)] * 2,
            self.hz,
        )

    def test_full_field_does_not_multiply_cancellation_by_large_stiffness(self):
        model = replace(self.model, law=replace(self.model.law, kn=1e12))
        delta = install.target_overlap(model, [0.32, 0.24])
        joint = install.assemble(model, delta)
        np.testing.assert_allclose(joint.static.load, [0.128, 0.144])
        check = install.static_check(self.frames[0], joint)
        self.assertLess(check["static_bound_N"], 1e-12)
        self.assertLess(check["static_jump_um"], 1e-12)

    def test_preload_correction_matches_reassembly_with_both_force_laws(self):
        for model in [self.model, install.history.continuous(self.model, panels=16)]:
            delta = install.target_overlap(model, model.law.preload)
            joint = install.assemble(model, delta)
            point = install.peaks.evaluate(model, self.hz, by_point=True)
            fixed = point.slopes["kn"]
            total = fixed + point.local["preload"] @ joint.preload_slope()
            values = []
            for step in (-1e-5, 1e-5):
                law = replace(model.law, kn=model.law.kn + step)
                other = install.assemble(replace(model, law=law), delta)
                values.append(install.peaks.evaluate(other.total, self.hz).amplitude)
            self.assertAlmostEqual(total, (values[1] - values[0]) / 2e-5, delta=1e-8)
            self.assertGreater(abs(total - fixed), 1e-3)
        with self.assertRaisesRegex(ArithmeticError, "clearance"):
            install.assemble(self.model, [0.15, -0.2]).preload_slope()

    def test_target_and_both_dynamic_coordinates(self):
        p = np.array([0.32, 0.24])
        delta = install.target_overlap(self.model, p)
        load = install.assemble(self.model, delta)
        np.testing.assert_allclose(load.static.load, p * self.area, atol=1e-12)
        self.assertGreater(np.linalg.norm(load.total.surf.offset[:, 1]), 0.01)
        signature = install.compare(self.frames, self.model, delta, self.hz)
        self.assertLess(signature["change_um"], 1e-8)
        self.assertLess(signature["change_N"], 1e-8)
        self.assertLess(signature["static_bound_N"], 1e-10)
        self.assertEqual(signature["static_open"], 0)
        with self.assertRaises(ValueError):
            install.target_overlap(self.model, [0, 1.0])

    def test_static_clearance_is_not_zero_preload_at_zero_gap(self):
        row = install.compare(self.frames, self.model, [-5.0, -5.0], self.hz)
        self.assertEqual(row["static_open"], 2)
        self.assertEqual(row["open_area_time"], 1)
        self.assertAlmostEqual(row["work_uJ"], 0)
        self.assertGreater(row["neglected_work_uJ"], 0.01)
        self.assertLess(row["neglected_bound_N"], 1e-8)

    def test_failed_zero_gap_baseline_keeps_verified_open_orbit(self):
        model = replace(self.model, law=replace(self.model.law, kn=100.0))
        row = install.compare(self.frames, model, [-5.0, -5.0], self.hz)
        self.assertAlmostEqual(row["work_uJ"], 0)
        self.assertLess(row["field_bound_N"], 1e-8)
        self.assertIn("Newton", row["neglected_failure"])
        self.assertIsNone(row["neglected_work_uJ"])

    def test_offset_changes_only_dc_and_is_not_differentiated_in_frequency(self):
        with self.assertRaises(ValueError):
            replace(self.model.surf, offset=np.array([1.0, 2.0]))
        model = install.assemble(self.model, [0.15, -0.2]).total
        pt = install.peaks.evaluate(model, self.hz)
        left, right = [install.peaks.evaluate(model, self.hz + df, pt) for df in (-0.0001, 0.0001)]
        fd = (right.amplitude - left.amplitude) / 0.0002
        self.assertAlmostEqual(pt.slopes["hz"], fd, delta=1e-8)
        check = install.compare(self.frames, self.model, [0.15, -0.2], self.hz + 0.2)
        self.assertEqual(check["static_open"], 1)
        self.assertLess(check["field_bound_N"], 1e-8)


@unittest.skipUnless(find_spec("skfem") and MESH.is_file(), "needs cached H8 mesh")
class InstalledBladeTests(unittest.TestCase):
    def test_partial_assembly_has_two_independent_contact_origins(self):
        frames, model, *_ = install.peaks.prepare(1, 3, 128)
        _, area, face = install.sectors(1)
        d = install.pressure.radial(face, area)
        row = install.compare(frames, model, -0.4 + 0.9 * d, model.ref)
        self.assertEqual(row["static_open"], 12)
        self.assertAlmostEqual(row["work_uJ"], 0.317249592, delta=1e-6)
        self.assertGreater(row["neglected_work_uJ"], 1.35 * row["work_uJ"])
        self.assertLess(row["change_um"], 1e-9)
        self.assertLess(row["field_bound_N"], 1e-8)
