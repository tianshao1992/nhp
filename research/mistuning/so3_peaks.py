"""SO-3 高速实测峰值 / Przysowa & Russhard, doi:10.3390/s20010068 (CC BY 4.0).

Extract labelled vector paths from a specific PDF. No raw timing samples were
published with these figures. Do not pair blade numbers with the low-speed test.
"""

import argparse
import re
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import NamedTuple
from urllib.request import Request, urlopen

import numpy as np

from .so3 import BLADES, DATA, HEADERS

PDF = DATA / "sensors-20-00068.pdf"
URL = (
    "https://mdpi-res.com/d_attachment/sensors/sensors-20-00068/article_deploy/sensors-20-00068.pdf"
)
DIGEST = "0cf52778cb5020edb86042c82d898b0173861b2e1e135f69561f9a35b1d81946"
# 论文图号 → 页码、矢量对象编号 / Page and PDF form identifiers.
PANELS = {
    "9": (9, 13),
    "11": (10, 15),
    "12a": (10, 16),
    "12b": (10, 17),
    "14": (11, 19),
    "19b": (14, 26),
}


class Peaks(NamedTuple):
    """Rows in legend order, columns in blade order. Missing values are NaN."""

    mm_pp: np.ndarray
    hz: np.ndarray


def _coordinates(path):
    return np.array(re.findall(r"([\d.]+) ([\d.]+) [ml](?:\n|$)", path), float).reshape(-1, 2)


def _axis(ticks):
    """从至少三条轴刻度反算单位 / Check that the labelled scale is affine."""
    if len(ticks) < 3:
        raise ValueError("Need at least three axis ticks")
    y, value = ticks.T
    convert = np.poly1d(np.polyfit(y, value, 1))
    if not np.allclose(convert(y), value, atol=1e-5, rtol=0):
        raise ValueError("Inconsistent axis ticks")
    return convert


def _panel(form, key):
    ticks = np.array(
        re.findall(r"54 ([\d.]+) m\n50\.5 [\d.]+ l\n\nB\n[^()]{1,130}\(([\d.]+)\) Tj", form), float
    )
    # 每根柱和每条折线均有独立裁剪框 / Each series path starts after a clip.
    paths = form.split("re W n ")[1:]
    rows = 3 if key == "19b" else 2
    lines = 0 if key in ("9", "19b") else 2
    if len(paths) != rows * BLADES + lines:
        raise ValueError("Unexpected number of paths")
    amp = np.full((rows, BLADES), np.nan)
    hz = np.full_like(amp, np.nan)
    mm = _axis(ticks[ticks[:, 1] < 100])
    for k, path in enumerate(paths[: amp.size]):
        j, b = divmod(k, BLADES)
        xy = _coordinates(path.partition("h\n")[0])
        if key == "14" and k == 4 and not len(xy):
            continue  # 原图掩蔽第 5 叶 / Masked in the acceleration trace.
        if (
            xy.shape != (4, 2)
            or not 54 + 334.8 * b / BLADES < xy[0, 0] < 54 + 334.8 * (b + 1) / BLADES
        ):
            raise ValueError("Unexpected bar geometry or blade order")
        amp[j, b] = mm(xy[2, 1])
    for j, path in enumerate(paths[amp.size :]):
        x, y = _coordinates(path.partition("\n\nS")[0]).T
        b = np.arange(BLADES)
        if key == "14" and j == 0:
            b = np.delete(b, 4)
        if not np.allclose(x, 54 + 12.4 * b):
            raise ValueError("Unexpected frequency trace")
        hz[j, b] = _axis(ticks[ticks[:, 1] > 100])(y)
    return Peaks(amp.round(3), hz.round(2))


def read(path=PDF, *, download=False):
    """Read Figs. 9, 11, 12a/b, 14 and 19b. Requires optional pypdf."""
    path = Path(path)
    fetch = download and not path.exists()
    if fetch:
        with urlopen(Request(URL, headers=HEADERS), timeout=90) as response:
            content = response.read(5_000_000)
    else:
        content = path.read_bytes()
    if sha256(content).hexdigest() != DIGEST:
        raise ValueError("Unexpected SHA-256. Check the MDPI PDF version.")
    if fetch:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            out.write(content)

    from pypdf import PdfReader

    doc = PdfReader(BytesIO(content))
    result = {}
    for key, (page, number) in PANELS.items():
        obj = doc.pages[page - 1]["/Resources"]["/XObject"][f"/Im{number}"]
        result[key] = _panel(obj.get_data().decode("latin1"), key)
    return result


def transfer(eo9, eo8):
    """同一 M3 模态的留一对照 / Leave one blade out, separately for each ramp.

    Return EO8 predictions [mean, unshifted, scaled] and two weak-response
    flags [EO9, EO8]. Amplitudes never enter the frequency fits.
    """
    x, y = eo9.hz, eo8.hz
    if x.ndim != 2 or any(a.shape != x.shape for a in (*eo9, *eo8)):
        raise ValueError("Expected matching ramp-by-blade arrays")
    valid = np.isfinite(x) & np.isfinite(y)
    if np.any(valid.sum(axis=1) < 3) or np.any(x[valid] <= 0) or np.any(y[valid] <= 0):
        raise ValueError("Need three positive EO9/EO8 pairs per ramp")
    for a in (eo9.mm_pp[valid], eo8.mm_pp[valid]):
        if not np.isfinite(a).all() or np.any(a < 0):
            raise ValueError("A paired frequency requires both measured amplitudes")
    pred = np.full((3, *x.shape), np.nan)
    weak = np.zeros((2, *x.shape), bool)
    for r, i in zip(*np.nonzero(valid), strict=True):
        train = valid[r].copy()
        train[i] = False
        ratio = np.median(y[r, train] / x[r, train])
        pred[:, r, i] = np.mean(y[r, train]), x[r, i], ratio * x[r, i]
        for j, a in enumerate((eo9.mm_pp[r], eo8.mm_pp[r])):
            weak[j, r, i] = a[i] < 0.5 * np.median(a[train])
    return pred, weak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    figures = read(download=parser.parse_args().download)
    for key, (amp, hz) in figures.items():
        print(
            f"Fig. {key}: maximum pp [mm] {np.nanmax(amp, axis=1)}, "
            f"blade {np.nanargmax(amp, axis=1) + 1}"
        )
        if np.isfinite(hz).any():
            print(
                "  frequency CV [%]",
                (100 * np.nanstd(hz, axis=1) / np.nanmean(hz, axis=1)).round(3),
            )
    pred, weak = transfer(figures["12b"], figures["14"])
    truth = figures["14"].hz
    error = pred - truth
    print("EO8 RMSE [Hz], rows mean / EO9 / scaled, columns accel / decel")
    print(np.sqrt(np.nanmean(error**2, axis=2)).round(3))
    for r, label in enumerate(("accel", "decel")):
        print(label, "errors >1%", np.flatnonzero(abs(error[2, r]) > 0.01 * truth[r]) + 1)
        for name, mask in zip(("EO9", "EO8"), weak, strict=True):
            print("  weak", name, np.flatnonzero(mask[r]) + 1)
        strong = ~weak[:, r].any(axis=0) & np.isfinite(error[2, r])
        print(
            "  strong pairs", strong.sum(), "RMSE [Hz]", np.sqrt(np.mean(error[2, r, strong] ** 2))
        )


if __name__ == "__main__":
    main()
