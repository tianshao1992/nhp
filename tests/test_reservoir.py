"""No network or M³E files required. 主子块抽取与符号预算。"""

import csv
import os
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse

from nhp.fem import rigid_body_modes
from nhp.fem.multigrid import _hierarchy
from research.sparse_solvers import reservoir
from research.sparse_solvers.m3e import manufactured
from research.sparse_solvers.reservoir import first_level, neighborhood, node_graph


def chain(n):
    k = sparse.diags([-1.0, 3.0, -1.0], [-1, 0, 1], shape=(n, n))
    return sparse.kron(k, np.eye(3), format="csr")


class ReservoirTests(unittest.TestCase):
    def test_shared_setup_uses_same_columns_as_individual_runs(self):
        a = chain(17)
        batch = manufactured("fixed", a, seed=42, loads=4)
        for j in range(4):
            single = manufactured("fixed", a, seed=42 + j)
            assert_array_equal(batch.reference[:, j], single.reference[:, 0])
            assert_allclose(batch.b[:, j], single.b[:, 0], atol=1e-14)
        with self.assertRaises(ValueError):
            manufactured("fixed", a, loads=0)

    def test_graph_distance_not_numbering_and_fixed_boundary(self):
        # Each retained node must keep all three components even for a single coupling.
        a = chain(8).tolil()
        a[1, 23] = a[23, 1] = 0.125
        a = a.tocsr()
        original = a.toarray()
        block, nodes, cut = neighborhood(a, 0, 1, max_nodes=3)
        assert_array_equal(nodes, [0, 1, 7])
        self.assertEqual(cut, 6)
        dofs = [0, 1, 2, 3, 4, 5, 21, 22, 23]
        assert_array_equal(block.toarray(), original[np.ix_(dofs, dofs)])
        local = manufactured("fixed", block)
        x = np.zeros((24, 1))
        x[dofs] = local.reference
        assert_allclose(local.b, (a @ x)[dofs])
        assert_array_equal(neighborhood(a, 0, 2, max_nodes=5)[1], [0, 1, 2, 6, 7])
        assert_array_equal(a.toarray(), original)

    def test_reject_invalid_patch_or_graph(self):
        a = chain(7)
        for seed, radius in ((-1, 1), (7, 1), (1, 0), (3, 3)):
            with self.assertRaises(ValueError):
                neighborhood(a, seed, radius, max_nodes=7)
        with self.assertRaises(MemoryError):
            neighborhood(a, 3, 2, max_nodes=4)
        with self.assertRaises(ValueError):
            node_graph(a[:-1, :-1])
        with self.assertRaises(ValueError):
            node_graph(a, chunk=0)

    @unittest.skipUnless(find_spec("pyamg"), "Optional PyAMG")
    def test_full_graph_is_symbolic_and_only_local_cases_are_solved(self):
        q = np.arange(125)
        with (
            TemporaryDirectory() as root,
            patch.object(os, "environ", {**os.environ, "NHP_RUN_PARENT": root}),
            patch.object(reservoir, "matrix", return_value=chain(len(q))),
            patch.object(reservoir, "guenda_coefficients") as coordinates,
        ):
            with patch("sys.argv", ["reservoir", "--full-graph"]):
                reservoir.main()
            coordinates.assert_not_called()
            self.assertTrue(next(Path(root).glob("*/symbolic.csv")).is_file())
            self.assertFalse(list(Path(root).glob("*/local.csv")))

            coordinates.return_value = np.column_stack([q, np.cos(q), np.sin(q)])
            with patch("sys.argv", ["reservoir", "--radius", "24", "--repeat", "1"]):
                reservoir.main()
            with next(Path(root).glob("*/local.csv")).open(encoding="utf8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 8)
            self.assertEqual({row["case"] for row in rows}, {"guenda11m-fixed-62-r24"})
            self.assertTrue(all(r["n"] == "147" and r["passed"] == "True" for r in rows))
            args = [
                "reservoir",
                "--radius",
                "24",
                "--repeat",
                "1",
                "--additive",
                "--block",
                "--maxiter",
                "1",
                "--loads",
                "3",
            ]
            with patch("sys.argv", args):
                reservoir.main()
            rows = []
            for path in Path(root).glob("*/local.csv"):
                with path.open(encoding="utf8") as file:
                    rows.extend(r for r in csv.DictReader(file) if r["columns"] == "3")
            self.assertEqual(len(rows), 18)
            self.assertEqual(
                {
                    r["method"]
                    for r in rows
                    if r["method"].startswith(("CPU-Additive", "CPU-Damped"))
                },
                {"CPU-Additive3", "CPU-Additive6", "CPU-Damped3", "CPU-Damped6"},
            )
            self.assertTrue(all(r["passed"] == "False" for r in rows))
            self.assertTrue(all(r["columns"] == "3" and r["capped"] == "3" for r in rows))

    @unittest.skipUnless(find_spec("pyamg"), "Optional PyAMG")
    def test_symbolic_memory_matches_actual_first_level(self):
        a = chain(125)
        q = np.arange(125)
        modes = rigid_body_modes(np.column_stack([q, np.cos(q), np.sin(q)]))
        graph = node_graph(a, chunk=7)
        blocks = a.tobsr(blocksize=(3, 3))
        assert_array_equal(graph.indices, blocks.indices)
        assert_array_equal(graph.indptr, blocks.indptr)
        for row in first_level(a, chunk=11):
            b = modes[:, : row["width"]]
            fine, coarse, *_ = _hierarchy(a, b, nodal=True)
            assert_allclose(fine.P @ coarse.B, b, atol=1e-12)
            matrices = dict(
                fine_bsr=fine.A,
                prolongation=fine.P,
                restriction=fine.R,
                ra=fine.R @ fine.A,
                coarse_bsr=coarse.A,
            )
            for name, m in matrices.items():
                self.assertEqual(row[name], m.data.nbytes + m.indptr.nbytes + m.indices.nbytes)
            self.assertEqual(row["subtotal_bytes"], sum(row[key] for key in matrices))
            self.assertEqual(row["candidate_bytes"], b.nbytes)
