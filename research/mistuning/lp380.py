"""380 MW 汽轮机末级 53 叶 / Rzadkowski et al., doi:10.3390/app12104884 (CC BY 4.0)."""

import argparse
import re
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

PDF = Path(__file__).resolve().parent / "results" / "lp380" / "applsci-12-04884.pdf"
URL = (
    "https://mdpi-res.com/d_attachment/applsci/applsci-12-04884/article_deploy/applsci-12-04884.pdf"
)
DIGEST = "62197271ed6958805a83258b2b870f2eda973e9466161ca918bc8cbbdb7a2ff9"
BLADES = 53

# 图号: 页码、纵轴范围、网格高度 (PDF pt) / Visually calibrated axes, not blade values.
AXES = {
    4: (9, 0, 1.6, 195.96),
    5: (9, 0, 0.4, 242.70),
    6: (10, 0, 15, 173.22),
    7: (11, 2.3, 3, 190.74),
    8: (11, 2.3, 3, 168.54),
    9: (12, 2.3, 3, 164.76),
    10: (12, 0, 6, 231.96),
    11: (13, 0, 7, 161.58),
    12: (13, 0, 1.6, 136.08),
    13: (14, 0, 1.2, 168.18),
    14: (14, 0, 1, 170.58),
    15: (15, 3.34, 3.5, 188.94),
    16: (16, 3.34, 3.5, 186.48),
    17: (16, 3.32, 3.5, 127.14),
    18: (17, 3.36, 3.5, 181.38),
    19: (18, 0, 1.6, 189.48),
    20: (18, 0, 1.1, 256.62),
    21: (19, 0, 6, 214.44),
    22: (20, 0, 0.35, 187.92),
    23: (22, 0, 0.4, 231.54),
}


def _bars(stream):
    """Read consecutive downward rectangles. Legends and grid lines are excluded."""
    for block in re.findall(rb"^(?:[\d.]+ [\d.]+ [\d.]+ -[\d.]+ re\n){10,}", stream, re.M):
        x, y, w, h = np.array([line.split()[:4] for line in block.splitlines()], float).T
        if len(x) != BLADES or np.ptp(y + h) > 1e-6 or np.any(w <= 0) or np.any(np.diff(x) <= 0):
            raise ValueError("Expected 53 ordered bars sharing a baseline")
        yield -h


def read(path=PDF, *, download=False):
    """Return {figure: [series in legend order, blade−1]}, mm or normalized frequency."""
    path = Path(path)
    fetch = download and not path.exists()
    if fetch:
        request = Request(
            URL, headers={"User-Agent": "NHP/1.0 (+https://github.com/tianshao1992/nhp)"}
        )
        with urlopen(request, timeout=90) as response:
            content = response.read(1_000_000)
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
    for page in sorted({a[0] for a in AXES.values()}):
        rows = list(_bars(doc.pages[page - 1].get_contents().get_data()))
        for figure, (p, lo, hi, height) in AXES.items():
            if p != page:
                continue
            count = 3 if figure in (9, 11, 15) else 2
            if len(rows) < count or np.max(rows[:count]) > height:
                raise ValueError(f"Unexpected Fig. {figure} scale or series count")
            result[figure] = lo + (hi - lo) * np.array(rows[:count]) / height
            del rows[:count]
        if rows:
            raise ValueError(f"Unexpected extra series on page {page}")
    return result


def holdout(values):
    """留出一整轮 / Predict both pressures using the other runs of the same pressure rank.

    Input shape [run, high/low, blade]. Return global and blade-specific RMSE.
    """
    v = np.asarray(values, float)
    if v.ndim != 3 or v.shape[0] < 2 or v.shape[1] != 2 or not v.size or not np.isfinite(v).all():
        raise ValueError("Expected finite high/low pairs in at least two runs")
    pred = (v.sum(axis=0) - v) / (len(v) - 1)
    return np.array(
        [np.mean((model - v) ** 2) ** 0.5 for model in (pred.mean(-1, keepdims=True), pred)]
    )


def registration(a, b):
    """Two rows of correlations for b[(offset ± j) mod N]. Never reorder the source."""
    x, y = np.asarray(a, float), np.asarray(b, float)
    if x.ndim != 1 or x.shape != y.shape or x.size < 3 or not np.isfinite([x, y]).all():
        raise ValueError("Expected paired blade vectors")
    if min(np.ptp(x), np.ptp(y)) == 0:
        raise ValueError("Constant vector has no identifiable alignment")
    x = (x - x.mean()) / x.std()
    y = (y - y.mean()) / y.std()
    j = np.arange(len(x))
    return np.array([y[(j[:, None] + s * j) % len(x)] @ x / len(x) for s in (1, -1)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    figures = read(download=parser.parse_args().download)
    for number, rows in figures.items():
        print(
            f"Fig. {number}: means {rows.mean(axis=1).round(5)}, "
            f"maxima {rows.max(axis=1).round(5)}, blades {rows.argmax(axis=1) + 1}"
        )

    for start, label in ((12, "mm"), (16, "normalized frequency")):
        values = np.stack([figures[i] for i in range(start, start + 3)])
        print(
            label,
            "high > low",
            (values[:, 0] > values[:, 1]).sum(axis=1),
            "RMSE global / per blade",
            holdout(values),
        )

    for number in (4, 5, 6, 7, 8, 9, 10, 11):
        a, b = figures[number][[0, -1]]
        delta = 100 * np.abs(a / b - 1)
        print(
            f"Fig. {number}: first vs last, median / max [%]",
            np.median(delta),
            delta.max(),
            "below 10%",
            (delta < 10).sum(),
        )

    scores = registration(figures[7][0], figures[8][0])
    direction, offset = np.unravel_index(scores.argmax(), scores.shape)
    print("EO3 direction / offset", (1, -1)[direction], offset)
    for a, b in [(7, 8), (6, 10)]:
        for i, series in enumerate(figures[b]):
            corr = registration(figures[a][0], series)
            print(
                f"Figs. {a}/{b}, {i + 2} probes, direct / aligned r",
                corr[0, 0],
                corr[direction, offset],
            )
    single, multi = figures[23].mean(axis=1)
    print("Fig. 23 mean excess [%]", 100 * (single / multi - 1))


if __name__ == "__main__":
    main()
