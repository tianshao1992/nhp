"""双侧叶冠试验 / Ahmed (2022), Politecnico di Torino, Figs. 51–52, 54, 63–64, 66–69."""

import argparse
import re
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

URL = "https://iris.polito.it/bitstream/11583/2972153/2/conv_thesis_rizwan_ahmed.pdf"
PDF = Path(__file__).resolve().parent / "results" / "ahmed" / "ahmed.pdf"
DIGEST = "b1e1e1658a0d6a7c85429b25ae8f10560694d177ce2bbe04db20fbc172743f2e"
FS = 19200  # Hz, §5.7.2
DRIVE = np.array([1, 2, 3, 5, 7])  # N, Table 12
HZ = np.arange(305, 320.25, 0.25)
# 图号、PDF 页、图块、频率、横轴每格毫秒 / Page and grid calibration, not measured forces.
PANELS = {
    "63": (108, 0, 312, (2, 2)),
    "64": (109, 0, 312, (1, 1)),
    "66L": (111, 0, 308, (5, 5)),
    "66M": (111, 1, 311.5, (5, 5)),
    "66R": (111, 2, 316, (5, 5)),
    "69up": (113, 1, 310, (2, 2)),
    "69down": (114, 0, 310, (1, 2)),
}


def _figure(doc, page, index=0):
    """Extract stroked xy polylines and grid positions from a pinned PDF form."""
    forms = doc.pages[page - 1]["/Resources"]["/XObject"]
    stream = list(forms.values())[index].get_object().get_data()
    curves, xs, ys = [], [], []
    for block in re.findall(rb"^[\d.]+ [\d.]+ m\n(?:[\d.]+ [\d.]+ l\n)+S\n", stream, re.M):
        xy = np.array([r.split()[:2] for r in block.splitlines()[:-1]], float)
        if len(xy) > 2:
            curves.append(xy)
        elif abs(xy[0, 0] - xy[1, 0]) > 300:
            ys.append(xy[0, 1])
        elif abs(xy[0, 1] - xy[1, 1]) > 95:
            xs.append(xy[0, 0])
    return curves, np.array(xs), np.array(ys)


def _waveforms(doc, name):
    """Read (Tx, Ty, N) in newtons. Discard both clipped endpoints per panel."""
    page, index, _, ms = PANELS[name]
    curves, xs, ys = _figure(doc, page, index)
    n = 4 if name in ("63", "64") else 3
    if len(curves) != 2 * n:
        raise ValueError("Incomplete contact force channels")
    for side, dx_ms in enumerate(ms):
        x, y = np.stack(curves[side * n : side * n + n])[:, 1:-1, :].T
        ticks = ys[ys < 150] if side else ys[ys > 150]
        grid = np.split(xs, np.flatnonzero(np.diff(xs) < 0) + 1)[side]
        dt = np.median(np.diff(x[:, 0])) * dx_ms / (1000 * np.median(np.diff(grid)))
        if (
            np.ptp(x, axis=1).max() > 0.02
            or abs(dt * FS - 1) > 0.02
            or np.max(abs(x[:, 0] - np.linspace(x[0, 0], x[-1, 0], len(x)))) > 0.03
        ):
            raise ValueError("Check force sampling and panel time scale")
        zero = 0 if name == "66L" else 1
        force = (y - ticks[zero]) * 20 / np.mean(np.diff(ticks))
        if n == 4 and not np.allclose(np.linalg.norm(force[:, :2], axis=1), force[:, 3], atol=0.03):
            raise ValueError("Tangential magnitude does not match Fig. 63 or 64")
        yield force[:, :3]


def _normal(doc, side):
    """Fig. 54, static Z [case, clamping then runs 1..17]. Keep actual run ends."""
    curves, _, ys = _figure(doc, 99, side)
    ticks = ys[ys > 240]
    base, step = (30, 10) if side else (40, 20)
    result = []
    for i in (30, 35, 40):
        chunks = sorted(curves[i : i + 5], key=lambda line: line[0, 0])
        # 段首是过渡读数 / The first point of each new colour repeats the preceding run.
        xy = np.vstack([chunks[0], *(c[1:] for c in chunks[1:])])
        if not np.allclose(xy[:, 0], 54.6 + 18.1 * np.arange(18)):
            raise ValueError("Check loading order in Fig. 54")
        result.append(base + step * (xy[:, 1] - ticks[0]) / np.mean(np.diff(ticks)))
    return np.array(result)


def _sweep(doc, page):
    """Figs. 67 and 68. Align reverse direction in ascending Hz, invert the log ordinate."""
    (up, down), xs, ys = _figure(doc, page)
    slope, offset = np.polyfit(ys, np.log(np.arange(20, 101, 10)), 1)
    x, y = np.stack((up, down[::-1]), axis=1).T
    if not np.allclose(x, np.linspace(xs[0], xs[-1], len(HZ)), atol=0.01):
        raise ValueError("Expected 0.25 Hz steps")
    return np.exp(offset + slope * y)


def _peaks(doc):
    """Figs. 51–52. Sorted N/F, peak accelerance and peak frequency."""
    (a,), x, y = _figure(doc, 96, 1)
    (f,), _, z = _figure(doc, 97)
    if a.shape != (15, 2) or not np.array_equal(a[:, 0], f[:, 0]):
        raise ValueError("Unmatched peak series")
    return np.column_stack(
        [
            np.interp(a[:, 0], x, np.arange(0, 61, 10)),
            np.interp(a[:, 1], y, np.arange(0, 251, 50)),
            np.interp(f[:, 1], z, np.arange(309.5, 313.1, 0.5)),
        ]
    )


def read(path=PDF, *, download=False):
    """Read peak pairs, normal forces, 5 N sweeps and per-side force histories."""
    path = Path(path)
    fetch = download and not path.exists()
    if fetch:
        request = Request(
            URL, headers={"User-Agent": "NHP/1.0 (+https://github.com/tianshao1992/nhp)"}
        )
        with urlopen(request, timeout=90) as r:
            data = r.read(13_000_000)
    else:
        data = path.read_bytes()
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError("Unexpected SHA-256. Check the thesis version.")
    if fetch:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(data)
    from pypdf import PdfReader

    doc = PdfReader(BytesIO(data))
    normal = np.stack([_normal(doc, i) for i in range(2)])
    sweeps = np.stack([_sweep(doc, page) for page in (112, 113)])
    waves = {name: tuple(_waveforms(doc, name)) for name in PANELS}
    return _peaks(doc), normal, sweeps, waves


def preload_error(peaks, normal_b):
    """Leave out a whole case. Interpolate only inside the other cases' ratio range."""
    # 图 50 图例 N/FE 的从小到大序位 / Independent matching by Fig. 50 legend rank.
    rank = np.array([[12, 8, 5, 2, 0], [13, 10, 7, 4, 1], [14, 11, 9, 6, 3]])
    target = peaks[rank]
    ratios = (normal_b[:, [0]] / DRIVE, normal_b[:, [5, 8, 11, 14, 17]] / DRIVE)
    scores = []
    for x in ratios:
        errors = []
        for j in range(3):
            train = np.arange(3) != j
            xp = x[train].ravel()
            idx = xp.argsort()
            if not np.array_equal(x[j].argsort(), np.arange(4, -1, -1)) or np.any(
                np.diff(xp[idx]) <= 0
            ):
                raise ValueError("Check force ratios and series order")
            # Retain the same 13 physical points for both variants, with no clipping.
            mask = (x[j] >= xp.min()) & (x[j] <= xp.max())
            if not np.array_equal(mask, (rank[j] > 0) & (rank[j] < 14)):
                raise ValueError("Interpolation endpoints changed")
            y = target[train, :, 1:].reshape(-1, 2)
            pred = np.column_stack([np.interp(x[j, mask], xp[idx], v[idx]) for v in y.T])
            errors.extend(pred - target[j, mask, 1:])
        scores.append(
            [
                np.sqrt(np.mean((x - target[:, :, 0]) ** 2)),
                *np.sqrt(np.mean(np.square(errors), axis=0)),
            ]
        )
    return np.array(scores)


def harmonic_error(force, hz, order):
    """前段拟合、末周期检验 / Last-cycle relative error for DC plus H harmonics."""
    force = np.asarray(force, float)
    if (
        force.ndim != 2
        or force.shape[1] != 3
        or not np.isfinite(force).all()
        or not isinstance(order, (int, np.integer))
        or order < 1
        or not 0 < hz * order < FS / 2
    ):
        raise ValueError("Expected [samples,3] finite forces and harmonics below Nyquist")
    n = int(np.ceil(FS / hz))
    if len(force) < 2 * n:
        raise ValueError("Need at least two cycles")
    theta = 2 * np.pi * hz / FS * np.arange(len(force))[:, None] * np.arange(1, order + 1)
    basis = np.column_stack((np.ones(len(force)), np.cos(theta), np.sin(theta)))
    coeff = np.linalg.lstsq(basis[:-n], force[:-n], rcond=None)[0]
    test = force[-n:]
    if not np.ptp(test, axis=0).any():
        raise ValueError("No alternating force in test cycle")
    scale = np.linalg.norm(test - test.mean(axis=0))
    return np.linalg.norm(test - basis[-n:] @ coeff) / scale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--pdf", type=Path, default=PDF)
    args = parser.parse_args()
    peaks, normal, sweeps, waves = read(args.pdf, download=args.download)
    print("N/F, peak accelerance (m/s²/N), frequency (Hz)\n", peaks.round(3))
    print("Normal force (N), sides A/B by case, clamp and end of 1, 2, 3, 5, 7 N series")
    print(normal[:, :, [0, 5, 8, 11, 14, 17]].round(2))
    print("RMSE N/F (15), peak accelerance and Hz (13), initial then run-end B")
    print(preload_error(peaks, normal[1]).round(4))
    for i, (up, down) in enumerate(sweeps, 1):
        print(
            "Case",
            i,
            "up/down at 310 Hz",
            np.round([up[20], down[20]], 2),
            "max difference",
            round(abs(up - down).max(), 2),
            "at",
            HZ[abs(up - down).argmax()],
            "Hz",
        )
    print("Fig, side, samples, Nmin, |T| at Nmin, max(|T| - 0.8N), error % H=1,3,5")
    for key, pair in waves.items():
        for side, force in zip("AB", pair):
            low = force[force[:, 2].argmin()]
            errors = [100 * harmonic_error(force, PANELS[key][2], h) for h in (1, 3, 5)]
            excess = np.hypot(force[:, 0], force[:, 1]) - 0.8 * force[:, 2]
            print(
                key,
                side,
                len(force),
                round(low[2], 2),
                round(np.linalg.norm(low[:2]), 2),
                round(excess.max(), 2),
                np.round(errors, 2),
            )


if __name__ == "__main__":
    main()
