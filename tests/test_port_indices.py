"""Index semantics and physical full-field acceptance for contact ports."""

import unittest

import numpy as np
import torch

from nhp import HBConfig
from nhp.fem import ContactHarmonics, FEMatrices
from nhp.forces import DoubleGap, Gap
from nhp.forces.projection import projection_for


class PortIndexTests(unittest.TestCase):
    def test_byte_ids_do_not_silently_remove_contact_on_first_port(self):
        solver = ContactHarmonics(FEMatrices(K=2 * np.eye(2), M=np.eye(2)), np.eye(2), np.eye(2))
        b = np.array([[0.0, 0.0], [1.0, 0.2]])
        for backend, q in (("analytic", None), ("ad", None), ("analytic", 0)):
            cfg = HBConfig(1, 8, backend)
            for ports in (
                np.array([0, 1], np.uint8),
                np.array([0], np.uint8),
                torch.tensor([0, 1], dtype=torch.uint8),
            ):
                with self.subTest(backend=backend, q=q, ports=ports):
                    law = Gap(ports, 0.5, 1.0, integration="event")
                    result = solver.solve(1, b, law, cfg, krylov_order=q, max_err=1e-12)
                    self.assertAlmostEqual(result.x[1, 0].real, 0.8781419962326555, places=11)
                    self.assertAlmostEqual(result.x[1, 1].real, 0.2, places=12)
                    self.assertGreater(result.reaction[1, 0].real, 0.12)
                    other = Gap([0], 0.5, 1.0, integration="event")
                    replay = solver.recover(1, b, other, cfg, result.displacement)
                    self.assertLess(replay.field_residual, 1e-11)
                    with self.assertRaises(ArithmeticError):
                        solver.recover(1, b, law, cfg, b)

    def test_sampled_and_event_reassembly_follow_mutated_indices(self):
        x = torch.tensor([[0.0, 0.0, 0.0, 0.0, 1.0, 0.2, 0.0, 0.0]], dtype=torch.float64)
        for backend in ("analytic", "ad"):
            for mode in ("aft", "event"):
                dof = np.array([0], dtype=np.uint8)
                f = Gap(dof, 0.5, 1.0, integration=mode)
                aft = projection_for(backend)(2, 8, 2, f)
                aft.process(x)
                self.assertGreater(aft.get_vector()[0, 4].item(), 0.1)
                self.assertGreater(aft.get_jacobian()[0, 4, 4].item(), 0.1)
                self.assertAlmostEqual(aft.force_history(x)[0][0, 0].item(), 1.0)
                dof[0] = 1
                aft.process(x)
                self.assertFalse(aft.get_vector().any())
                self.assertFalse(aft.get_jacobian().any())

    def test_coincident_stops_cannot_balance_nonzero_load_at_exact_resonance(self):
        solver = ContactHarmonics(FEMatrices(K=[[1.0]], M=[[2.0]]), [[1]], [[1]])
        f = DoubleGap([0], 0.0, 1.0, integration="event")
        for backend, q in (("analytic", 0), ("analytic", None), ("ad", None)):
            with self.subTest(backend=backend, q=q):
                cfg = HBConfig(1, 8, backend)
                with self.assertRaises((ArithmeticError, RuntimeError)):
                    solver.solve(1, [[0.0], [1.0]], f, cfg, krylov_order=q)
                with self.assertRaises(ArithmeticError):
                    solver.recover(1, [[0.0], [1.0]], f, cfg, [[0.0], [2.0**52]])

    def test_near_coincident_stops_still_cannot_balance_a_unit_load(self):
        solver = ContactHarmonics(FEMatrices(K=[[1.0]], M=[[2.0]]), [[1]], [[1]])
        cfg = HBConfig(1, 8, "analytic")
        for gap in (2.0**-55, 2.0**-49, 1e-14):
            f = DoubleGap([0], gap, 1.0, integration="event")
            with self.assertRaises(ArithmeticError):
                solver.solve(1, [[0.0], [1.0]], f, cfg, krylov_order=0)
        law = DoubleGap([0], 1.2, 1.0, integration="event")
        self.assertEqual(solver.solve(1, [[0.0], [1.0]], law, cfg, krylov_order=0).x[1, 0], -1)

    def test_exact_linear_limit_and_mixed_gap_derivative(self):
        for nh in (2, 5):
            x = torch.zeros((1, 2 * nh), dtype=torch.float64)
            x[0, 2] = 2.0**52
            for backend in ("ad", "analytic"):
                f = DoubleGap([0], 0.0, 1.0, integration="event")
                f.setfrom("g", 0.0)
                a = projection_for(backend)(nh, 32, 1, f)
                a.process(x)
                self.assertTrue(torch.equal(a.get_vector(), x))
                self.assertAlmostEqual(a.get_vector(f.g)[0, 2].item(), -4 / np.pi, places=12)
                diag = torch.eye(x.numel(), dtype=x.dtype)
                diag[1, 1] = 0
                torch.testing.assert_close(a.get_jacobian()[0], diag, atol=2e-15, rtol=0)

    def test_nonfinite_event_geometry_is_not_an_open_stop(self):
        x = torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=torch.float64)
        for cls in (Gap, DoubleGap):
            for backend in ("analytic", "ad"):
                for g, k in ((np.nan, 1.0), (0.1, np.nan)):
                    a = projection_for(backend)(2, 8, 1, cls([0], g, k, integration="event"))
                    with self.assertRaisesRegex(ValueError, "finite"):
                        a.process(x)
