"""Exercise the M³E stream reader without external archives or network access."""

import bz2
import csv
import hashlib
import tarfile
import unittest
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from research.sparse_solvers import industrial_data, m3e, m3e_io

ENTRIES = [(1, 1, 2), (1, 2, -0.5), (2, 1, -0.5), (2, 2, 3), (2, 3, 0), (3, 2, 0), (3, 3, 1)]
SHAPE = (3, len(ENTRIES))


def coo(entries=ENTRIES):
    body = "".join(f"{i:12d} {j:12d} {v:20.12e}\n" for i, j, v in entries)
    return f"3 {len(entries)}\n{body}".encode("ascii")


class M3EStreamTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("pyamg"), "Optional PyAMG")
    def test_candidate_diagnostic_reports_actual_method(self):
        a = m3e_io.read_coo(BytesIO(coo()), SHAPE)
        args = SimpleNamespace(
            loads=1, direct=None, methods=["CPU-V"], rtol=1e-8, maxiter=10, interval=1, pause=0
        )
        with TemporaryDirectory() as tmp:
            m3e.diagnose(m3e.manufactured("demo", a), args, Path(tmp), np.eye(3))
            with (Path(tmp) / "diagnostic.csv").open(encoding="utf-8-sig") as file:
                row = next(csv.DictReader(file))
            self.assertEqual(row["method"], "CPU-Elastic3")
            self.assertEqual(row["passed"], "True")

    def test_archive_candidate_cache_and_invalid_records(self):
        u = np.array([[-0.5, 2, 3], [0.5, 4, 6]], dtype="<f8")
        rows = np.vstack([np.column_stack((np.eye(3), np.cross(x, np.eye(3)))) for x in u])

        def encode(b):
            return (
                "6 6\n" + "".join("".join(f"{v:20.12e}" for v in row) + "\n" for row in b)
            ).encode()

        raw = encode(rows)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "demo.tar.bz2"
            with tarfile.open(path, "w:bz2") as tar:
                member = tarfile.TarInfo("guenda11m/guenda11m.rbm")
                member.size = len(raw)
                tar.addfile(member, BytesIO(raw))
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            with (
                patch.object(industrial_data, "FOLDER", Path(tmp)),
                patch.dict(m3e.CASES, {"guenda11m": (path.name, (6, 6), digest)}),
                patch.object(m3e, "RBM_SHA", hashlib.sha256(u).hexdigest()),
            ):
                np.testing.assert_array_equal(m3e.guenda_coefficients(), u)
                with patch.object(m3e, "read_rbm", side_effect=AssertionError):
                    np.testing.assert_array_equal(m3e.guenda_coefficients(), u)
                next(Path(tmp).glob("*.f64")).write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    m3e.guenda_coefficients()
        for bad in (raw[:-1], raw + b"!", raw.replace(b"6 6", b"6 5")):
            with self.assertRaises(ValueError):
                m3e_io.read_rbm(BytesIO(bad), 6)
        for index in (0, 3, 4):
            bad = rows.copy()
            bad[0, index] = 17
            with self.assertRaises(ValueError):
                m3e_io.read_rbm(BytesIO(encode(bad)), 6)

    def test_shared_setup_and_load_seeds_for_diagnostics(self):
        a = m3e_io.read_coo(BytesIO(coo()), SHAPE)
        args = SimpleNamespace(
            loads=3,
            direct=None,
            methods=["CPU-Checked"],
            rtol=1e-8,
            maxiter=10,
            interval=1,
            pause=0,
        )
        system = m3e.manufactured("demo", a, shift=0.25)
        with TemporaryDirectory() as tmp, patch.object(m3e, "PCG", wraps=m3e.PCG) as setup:
            m3e.diagnose(system, args, Path(tmp))
            setup.assert_called_once()
            with (Path(tmp) / "diagnostic.csv").open(encoding="utf-8-sig") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([row["seed"] for row in rows], ["42", "43", "44"])
            self.assertTrue(all(row["passed"] == "True" for row in rows))
            self.assertTrue(all(row["case"] == system.name for row in rows))
            self.assertEqual([float(row["setup_s"]) for row in rows[1:]], [0, 0])
            self.assertTrue(all(float(row["forward"]) < 1e-12 for row in rows))

    def test_budgeted_direct_uses_one_context_for_all_loads(self):
        a = m3e_io.read_coo(BytesIO(coo()), SHAPE)
        args = SimpleNamespace(loads=2, direct=2, budget_kb=100, rtol=1e-8)
        system = m3e.manufactured("demo", a)
        with TemporaryDirectory() as tmp, patch.object(m3e, "pardiso64") as factor:
            solve = factor.return_value.__enter__.return_value
            solve.side_effect = lambda b: np.linalg.solve(a.toarray(), b)
            m3e.diagnose(system, args, Path(tmp))
            factor.assert_called_once_with(a, threads=2, max_peak_kb=100)
            self.assertEqual(solve.call_count, 2)
            with (Path(tmp) / "direct.csv").open(encoding="utf-8-sig") as file:
                first, second = csv.DictReader(file)
            self.assertEqual(first["passed"], "True")
            self.assertEqual(second["passed"], "True")
            self.assertEqual(float(first["release_s"]), 0)
            self.assertEqual(float(second["setup_s"]), 0)

    def test_manufactured_load_and_separate_shift_do_not_change_source(self):
        a = m3e_io.read_coo(BytesIO(coo()), SHAPE)
        before = a.toarray()
        raw = m3e.manufactured("case", a)
        shifted = m3e.manufactured("case", a, 0.25)
        np.testing.assert_array_equal(a.toarray(), before)
        np.testing.assert_array_equal(shifted.reference, raw.reference)
        np.testing.assert_allclose(shifted.a.toarray(), before + np.diag(a.diagonal() / 4))
        np.testing.assert_allclose(shifted.b, shifted.a @ raw.reference)
        self.assertNotEqual(shifted.name, raw.name)
        with self.assertRaises(ValueError):
            m3e.manufactured("case", a, -1)

    def test_verified_read_only_cache_and_corruption(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.coo.bz2"
            path.write_bytes(bz2.compress(coo()))
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            with (
                patch.object(industrial_data, "FOLDER", Path(tmp)),
                patch.dict(m3e.CASES, {"demo": (path.name, SHAPE, digest)}),
            ):
                a = m3e.matrix("demo")
                self.assertEqual(a.nnz, 5)
                self.assertFalse(a.data.flags.writeable)
                del a
                with patch.object(m3e, "read_coo", side_effect=AssertionError):
                    self.assertEqual(m3e.matrix("demo").nnz, 5)
                next(Path(tmp).glob("*.csr/data.npy")).write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    m3e.matrix("demo")

    def test_stream_selects_only_the_named_member(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.tar.bz2"
            with tarfile.open(path, mode="w:bz2") as archive:
                for name in ("ignore.coo", "guenda11m/guenda11m.coo"):
                    info = tarfile.TarInfo(name)
                    data = coo() if name.startswith("guenda") else b"other"
                    info.size = len(data)
                    archive.addfile(info, BytesIO(data))
            with m3e._stream(path, 1) as stream:
                self.assertEqual(stream.read(), coo())

    def test_bz2_cross_block_row_and_explicit_zeros(self):
        calls = []
        with bz2.open(BytesIO(bz2.compress(coo()))) as stream, patch.object(m3e_io, "_BLOCK", 3):
            a = m3e_io.read_coo(stream, SHAPE, progress=lambda done, n: calls.append((done, n)))
        self.assertEqual(calls, [(3, 7), (6, 7), (7, 7)])
        self.assertTrue(a.has_canonical_format)
        self.assertEqual(a.dtype, np.float64)
        self.assertEqual(a.indices.dtype, np.int32)
        self.assertEqual(a.indptr.dtype, np.int32)
        np.testing.assert_array_equal(a.indptr, [0, 2, 5, 7])
        np.testing.assert_array_equal(a.indices, [0, 1, 0, 1, 2, 1, 2])
        np.testing.assert_array_equal(a.data, [2, -0.5, -0.5, 3, 0, 0, 1])

    def test_tar_member_stream(self):
        buf = BytesIO()
        info = tarfile.TarInfo("example/example.coo")
        info.size = len(coo())
        with tarfile.open(fileobj=buf, mode="w:bz2") as archive:
            archive.addfile(info, BytesIO(coo()))
        buf.seek(0)
        with tarfile.open(fileobj=buf, mode="r|bz2") as archive:
            with archive.extractfile(archive.next()) as stream:
                a = m3e_io.read_coo(stream, SHAPE)
        np.testing.assert_array_equal(a @ np.ones(3), [1.5, 2.5, 1.0])

    def test_reject_malformed_or_incomplete_input(self):
        data = coo()
        for bad in (b"4 7\n" + data[4:], data[:-1], data + b"!", data[:-1] + b" "):
            with self.subTest(bad=bad[:8]), self.assertRaises(ValueError):
                m3e_io.read_coo(BytesIO(bad), SHAPE)
        for entry in ((0, 1, 1), (2, 4, 1), (2, 2, np.nan), (2, 2, -1), (2, 1, 1), (1, 3, 1)):
            with self.subTest(entry=entry), patch.object(m3e_io, "_BLOCK", 3):
                changed = [*ENTRIES[:3], entry, *ENTRIES[4:]]
                with self.assertRaises(ValueError):
                    m3e_io.read_coo(BytesIO(coo(changed)), SHAPE)

    def test_missing_diagonal_and_asymmetry(self):
        with self.assertRaisesRegex(ValueError, "missing diagonal"):
            m3e_io.read_coo(BytesIO(coo(ENTRIES[1:])), (3, 6))
        for entries in (ENTRIES[:1] + ENTRIES[2:], [*ENTRIES[:2], (2, 1, 0.5), *ENTRIES[3:]]):
            with self.assertRaisesRegex(ValueError, "Asymmetric"):
                m3e_io.read_coo(BytesIO(coo(entries)), (3, len(entries)))

    def test_local_symmetry_uses_diagonal_scales_and_preserves_original(self):
        # An almost cancelled coupling can be tiny relative to nodal energies.
        entries = [*ENTRIES[:4], (2, 3, 1e-14), *ENTRIES[5:]]
        a = m3e_io.read_coo(BytesIO(coo(entries)), SHAPE)
        self.assertEqual(a[1, 2], 1e-14)
        self.assertEqual(a[2, 1], 0)
        # A large isolated diagonal must not mask local asymmetry.
        bad = [(1, 1, 1e17), *ENTRIES[1:4], (2, 3, 1e-6), *ENTRIES[5:]]
        with self.assertRaisesRegex(ValueError, "Asymmetric"):
            m3e_io.read_coo(BytesIO(coo(bad)), SHAPE)

    def test_global_symmetry_rejects_accumulated_defects(self):
        entries = [(i, j, 1 if i == j else 9e-13) for i in range(1, 4) for j in range(i, 4)]
        with self.assertRaisesRegex(ValueError, "Frobenius"):
            m3e_io.read_coo(BytesIO(coo(entries)), (3, len(entries)))
