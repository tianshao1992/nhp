"""Synthetic tests for the read-only blisk audit. No downloaded mesh required."""

import unittest
from importlib.util import find_spec
from io import BytesIO

import numpy as np

from research.mistuning.blisk20 import check_family, frequencies, read_med, sector, spectrum
from research.mistuning.prestress import centrifugal, geometric, preload, stress


def ring():
    """One C3D8 per sector, two radii and two axial layers, in metres."""
    angles = (np.arange(20) - 0.5) * np.pi / 10
    x = np.array(
        [[r * np.cos(a), r * np.sin(a), z] for a in angles for z in (0, 0.1) for r in (0.3, 0.4)]
    )
    cells = (4 * np.arange(20)[:, None] + [0, 1, 5, 4, 2, 3, 7, 6]) % len(x)
    return x, cells, np.arange(0, len(x), 2)


class BliskTests(unittest.TestCase):
    def test_infinitesimal_stress_tensor(self):
        # σ_xx = E ε_xx in free uniaxial tension. A skew increment must disappear.
        skew = np.array([[0, 0.2, 0], [-0.2, 0, 0], [0, 0, 0]])
        strain = np.diag([0.01, -0.003, -0.003])
        np.testing.assert_allclose(stress(strain + skew, 200, 0.3), np.diag([2, 0, 0]), atol=1e-13)
        shear = np.zeros((3, 3))
        shear[0, 1] = 0.02
        sigma = stress(shear, 200, 0.3)
        self.assertAlmostEqual(sigma[0, 1], 200 * 0.02 / 2.6)
        np.testing.assert_allclose(sigma, sigma.T)

    @unittest.skipUnless(find_spec("skfem"), "optional scikit-fem")
    def test_uniform_stress_on_hexes_and_collapsed_wedge(self):
        from nhp.fem import assemble_h8
        from research.sector_mesh.h20 import assemble_h20

        base = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
        corners = np.vstack([base, base + [0, 0, 1]])
        edges = [
            [0, 1],
            [1, 2],
            [2, 3],
            [3, 0],
            [4, 5],
            [5, 6],
            [6, 7],
            [7, 4],
            [0, 4],
            [1, 5],
            [2, 6],
            [3, 7],
        ]
        for count in (8, 20, 15):
            with self.subTest(count=count):
                points = corners.copy()
                if count == 15:
                    points[[3, 7]] = points[[2, 6]]
                if count != 8:
                    points = np.vstack([points, points[edges].mean(axis=1)])
                x, ids = np.unique(points.astype(float), axis=0, return_inverse=True)
                self.assertEqual(len(x), count)
                cells = ids.reshape(1, -1)
                assemble = assemble_h8 if count == 8 else assemble_h20
                fe = assemble(x, cells, young=200, poisson=0.3, density=3)
                u = x * [0.01, -0.003, -0.003]
                kg, force = geometric(x, cells, u, young=200, poisson=0.3, return_force=True)
                np.testing.assert_allclose(force.ravel(), fe.K @ u.ravel(), atol=1e-13)
                np.testing.assert_allclose(kg @ np.ones(3 * count), 0, atol=1e-13)
                # δu = (x,0,0) gives ∫σ_xx dV = 2V, V=1 for the cube or 1/2 for the wedge.
                test = (x * [1, 0, 0]).ravel()
                self.assertAlmostEqual(test @ (kg @ test), 1 if count == 15 else 2)
                transverse = (x * [0, 1, 0]).ravel()
                self.assertAlmostEqual(transverse @ (kg @ transverse), 0)
                if count == 8:
                    load = centrifugal(x, fe.M, 30 / np.pi)
                    np.testing.assert_allclose(load.sum(0), [1.5, 1.5, 0], atol=1e-13)
                    np.testing.assert_allclose(
                        np.cross(x, load).sum(0), [-0.75, 0.75, 0], atol=1e-13
                    )

    @unittest.skipUnless(find_spec("skfem"), "optional scikit-fem")
    def test_static_equilibrium_and_square_speed_scaling(self):
        from nhp.fem import assemble_h8
        from nhp.fem.cyclic import trace

        x, cells, fixed, low, high, rotation = sector(*ring())
        fe = assemble_h8(x, cells, young=110e9, poisson=0.31, density=4430)
        t0, t1 = trace(len(x), fixed, [(low, high)], rotation)
        base = preload(x, fe.K, fe.M, t0 + t1, 5000)
        fast = preload(x, fe.K, fe.M, t0 + t1, 10000)
        np.testing.assert_allclose(fast.displacement, 4 * base.displacement, atol=1e-15)
        np.testing.assert_allclose(fast.displacement[fixed], 0)
        np.testing.assert_allclose(fast.displacement[low] @ rotation.T, fast.displacement[high])
        np.testing.assert_allclose(fast.reaction.sum(0), -fast.load.sum(0), atol=1e-6)
        self.assertLess(fast.residual, 1e-10)
        with self.assertRaises(ValueError):
            preload(x, fe.K, fe.M, t0 + 1j * t1, 10000)

    def test_table_uses_logged_values(self):
        table = """#
#-------
## Test 10000 tr/min - liaison SOLIDE
MODE F_ARRET F_PRECONTRAINT ECART_PCT
1 100.000 105.000 5.000
2 200.000 212.000 6.000"""
        log = """LIAISON_SOLIDE=_F() RIGI_GEOM VITESSE=1047.1975511965977
LISTE_R=(100.0001,200), PARA='F_ARRET'
LISTE_R=(105.000105,212), PARA='F_PRECONTRAINT'
LISTE_R=(5,6), PARA='ECART_PCT'"""
        self.assertEqual(frequencies(table, log, 2)[0, 0], 100.0001)
        for bad in (
            log.replace("1047.", "104."),
            log.replace("105.000105", "105.000405"),
            log.replace("105.000105", "106.0"),
            log + " RIGI_ROTA",
        ):
            with self.assertRaises(ValueError):
                frequencies(table, bad, 2)
        with self.assertRaises(ValueError):
            frequencies(table.replace("SOLIDE", "RBE3"), log, 2)

    def test_cyclic_cut_and_asymmetric_defects(self):
        x, cells, bore = ring()
        xyz, cell, fixed, low, high, r = sector(x, cells, bore)
        self.assertEqual(cell.shape, (1, 8))
        np.testing.assert_allclose(xyz[low] @ r.T, xyz[high], atol=1e-13)
        self.assertEqual(len(xyz) - len(np.union1d(fixed, high)), 2)
        with self.assertRaises(ValueError):
            sector(x, cells, bore[1:])
        with self.assertRaises(ValueError):
            sector(x, cells[:-1], bore)
        x[1, 0] += 1e-6
        with self.assertRaises(ValueError):
            sector(x, cells, bore)

    @unittest.skipUnless(find_spec("h5py"), "optional h5py")
    def test_med_units_winding_and_master_removal(self):
        import h5py

        x, cells, bore = ring()
        stream = BytesIO()
        with h5py.File(stream, "w") as h:
            family = h.create_group("FAS/model/ELEME/bore")
            family.attrs["NUM"] = -1
            family["GRO/NOM"] = np.array([b"ALESAGE"], dtype="S80")
            step = h.create_group("ENS_MAA/model/step")
            step["NOE/COO"] = np.vstack(([0, 0, 0], 1000 * x)).T.ravel()
            step["MAI/HE8/NOD"] = cells[:, [0, 3, 2, 1, 4, 7, 6, 5]].T.ravel() + 2
            step["MAI/QU4/NOD"] = cells[:, [0, 3, 7, 4]].T.ravel() + 2
            step["MAI/QU4/FAM"] = -np.ones(len(cells))
            step["MAI/PO1/NOD"] = [1]
        points, elements, fixed = read_med(stream)
        np.testing.assert_allclose(points, x, atol=1e-15)
        np.testing.assert_array_equal(elements, cells)
        np.testing.assert_array_equal(fixed, bore)
        with h5py.File(stream, "r+") as h:
            h["ENS_MAA/model/step/MAI/HE8/NOD"][0] = 1
        with self.assertRaisesRegex(ValueError, "bore master"):
            read_med(stream)

    @unittest.skipUnless(find_spec("skfem"), "optional scikit-fem")
    def test_spectrum_waves_against_separate_full_ring(self):
        from scipy.linalg import eigvalsh

        from nhp.fem import assemble_h8

        x, cells, bore = ring()
        fe = assemble_h8(x, cells, young=110e9, poisson=0.31, density=4430)
        free = np.repeat(~np.isin(np.arange(len(x)), bore), 3)
        k, m = (a[free][:, free].toarray() for a in (fe.K, fe.M))
        full = np.sqrt(eigvalsh(k, m)) / (2 * np.pi)
        for _, hz, residual in spectrum(sector(x, cells, bore)):
            self.assertLess(residual, 1e-7)
            for value in hz:
                self.assertLess(min(abs(full - value)), 1e-7)

    def test_mode_rank_needs_a_separated_family(self):
        modes = [(n, [10 + n, 21 + n], 0) for n in range(11)]
        ref = np.sort(np.r_[10:21, 11:20])
        self.assertEqual(check_family(modes, ref), 0)
        with self.assertRaises(ValueError):
            check_family(modes, ref[:-1])
        with self.assertRaises(ArithmeticError):
            check_family(modes, ref + 1)
        modes[0] = (0, [10, 19], 0)
        with self.assertRaises(ValueError):
            check_family(modes, ref)

    def test_rank_rejects_rounded_doublet_at_any_frequency_scale(self):
        for scale in (0.001, 1.0, 1000.0):
            for dtype in (np.float32, np.float64):
                with self.subTest(scale=scale, dtype=dtype):
                    modes = [
                        (n, np.array([22000 + 40 * n, 24000 + n], dtype=dtype) * scale, 0)
                        for n in range(11)
                    ]
                    first = np.array([hz[0] for _, hz, _ in modes])
                    ref = np.sort(np.r_[first, first[1:-1]])
                    f = first[-1]
                    rounded = np.nextafter(f, dtype(np.inf))
                    self.assertGreater(rounded, f)
                    modes[-1] = (10, [f, rounded], 0)
                    with self.assertRaisesRegex(ValueError, "separated"):
                        check_family(modes, ref)
                    modes[-1] = (10, [f, f + dtype(2 * scale)], 0)
                    self.assertEqual(check_family(iter(modes), ref), 0)

    def test_wave_residual_can_hide_a_crossing_away_from_the_raw_extrema(self):
        modes = [(n, [10 + n, 21 + n], 0) for n in range(11)]
        ref = np.sort(np.r_[10:21, 11:20])
        modes[0] = (0, [10, 20 + 1e-7], 0)
        modes[1] = (1, [11, 20 + 2e-7], 2e-8)
        with self.assertRaisesRegex(ValueError, "separated"):
            check_family(modes, ref)
        modes[1] = (1, [11, 20 + 2e-7], 1e-10)
        self.assertEqual(check_family(modes, ref), 0)
        modes[10] = (10, [20, 31], 1e-8)
        with self.assertRaisesRegex(ValueError, "separated"):
            check_family(modes, ref)

    def test_rank_rejects_invalid_frequencies_and_residuals(self):
        modes = [(n, [10 + n, 21 + n], 0) for n in range(11)]
        ref = np.sort(np.r_[10:21, 11:20])
        for invalid in (np.nan, np.inf, -1.0, 1j):
            for hz, residual in (([10, invalid], 0), ([10, 21], invalid)):
                with self.subTest(hz=hz, residual=residual), self.assertRaises(ValueError):
                    check_family([(0, hz, residual), *modes[1:]], ref)
        with self.assertRaises(ValueError):
            check_family([(0, [0, 21], 0), *modes[1:]], ref)
