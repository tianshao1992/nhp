"""汽轮机末级叶冠实测 / Ye et al., Sensors 2019, doi:10.3390/s19112501 (CC BY 4.0)."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import NamedTuple
from urllib.request import Request, urlopen
from xml.etree import ElementTree

import numpy as np

DATA = Path(__file__).resolve().parent / "results" / "steam"
SOURCES = {
    "ye2019.xml": (
        "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6603571/fullTextXML",
        "5e4877aa075b293e18c334f586ae850943885dbb24abe4db268b10a5d87e979c",
    ),
    "ye2019.pdf": (
        "https://mdpi-res.com/d_attachment/sensors/sensors-19-02501/article_deploy/"
        "sensors-19-02501.pdf",
        "071c0393ba17686e98a9545edcf0e899dfdc92f5f7080da360531f00e31208ae",
    ),
}
QUANTITIES = ("Normalized frequency", "Normalized strain")
ORDERS = (4, 5)
BLADES = (11, 52)


def _source(folder, name, download):
    path = Path(folder) / name
    url, digest = SOURCES[name]
    fetch = download and not path.exists()
    if fetch:
        request = Request(
            url, headers={"User-Agent": "NHP/1.0 (+https://github.com/tianshao1992/nhp)"}
        )
        with urlopen(request, timeout=90) as response:
            content = response.read(6_000_000)
    else:
        content = path.read_bytes()
    if sha256(content).hexdigest() != digest:
        raise ValueError(f"{name}: unexpected SHA-256. Check the publisher's version.")
    if fetch:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(content)
    return content


def _table(xml):
    root = ElementTree.fromstring(xml)
    if root.findtext(".//article-id[@pub-id-type='doi']") != "10.3390/s19112501":
        raise ValueError("Unexpected DOI")
    table = root.find(".//table-wrap[@id='sensors-19-02501-t001']/table")
    if table is None or [c.text for c in table.findall("thead/tr/th")][3:] != [
        "SG Measurements",
        "BTT Measurements",
        "Relative Errors",
    ]:
        raise ValueError("Unexpected Table 1 columns")
    values = np.full((2, 2, 2, 3), np.nan)
    for row in table.findall("tbody/tr"):
        item, eo, blade, sg, btt, error = [cell.text.strip() for cell in row.findall("td")]
        key = QUANTITIES.index(item), ORDERS.index(int(eo)), BLADES.index(int(blade))
        if not error.endswith("%") or not np.isnan(values[key]).all():
            raise ValueError("Expected a unique percentage for each measurement")
        values[key] = float(sg), float(btt), float(error[:-1].replace("−", "-"))
        if not np.isfinite(values[key]).all():
            raise ValueError("Nonfinite Table 1 entry")
    if not np.isfinite(values).all() or np.any(values[..., :2] <= 0):
        raise ValueError("Expected eight positive SG/BTT pairs")
    return values


def read(folder=DATA, *, download=False):
    """Table 1 axes: [frequency/strain, EO4/5, blade 11/52, SG/BTT/published %]."""
    return _table(_source(folder, "ye2019.xml", download))


def errors(table):
    """按应变片为参照计算带符号偏差 / Signed percent difference relative to SG."""
    return 100 * (table[..., 1] / table[..., 0] - 1)


class Figures(NamedTuple):
    """Digital readings [test, EO, blade−1]. All quantities are normalized."""

    amplitude: np.ndarray
    fitted: np.ndarray
    frequency: np.ndarray
    half_width: np.ndarray


def _bars(rgb):
    # 由轴线标定，排除右上角图例。Calibration is specific to the pinned PDF.
    axis = (rgb == 38).all(-1)
    top, _, legend, bottom = np.flatnonzero(axis.sum(1) > 120)
    x = np.flatnonzero((rgb[bottom - 1] == [255, 0, 255]).all(-1))
    groups = np.split(x, np.flatnonzero(np.diff(x) > 1) + 1)
    if len(groups) != 80 or any(len(g) not in (3, 4) for g in groups):
        raise ValueError("Expected 80 separate magenta bars")
    r, g, b = np.moveaxis(rgb, -1, 0)
    fill = (r == 255) & (g == 0) & (b > 0)
    red = (r == 255) & (g < 242) & (b < 242)
    for mask in (fill, red):
        mask[: legend + 1, 500:] = False
    bars, fits = [], []
    for group in groups:
        # 柱边约 1 像素。The red trend can cross the top of a bar.
        bars.append(np.flatnonzero(fill[:, group].any(1))[0] - 1)
        y, col = np.where(red[:, group])
        if not len(y):
            raise ValueError("Missing red fit above a blade")
        weights = 255 - np.maximum(g[y, group[col]], b[y, group[col]])
        fits.append(np.average(y, weights=weights))
    return (bottom - np.array([bars, fits])) / (bottom - top)


def _crosses(rgb, lower, upper):
    """Fig. 14. Bound the centre from the visible vertical stroke, never interpolate."""
    axis = (rgb == 38).all(-1)
    left, right = np.flatnonzero(axis.sum(0) > 120)
    top, _, _, bottom = np.flatnonzero(axis.sum(1) > 120)
    dy = (upper - lower) / (bottom - top)
    # 右边框比第 80 叶多一格。Use both colours to locate each column.
    x = left + np.rint(np.arange(1, 81) * (right - left) / 81).astype(int)
    marks = np.array([(rgb == color).all(-1) for color in ([255, 0, 0], [0, 0, 255])])
    marks[:, : top + 90] = False  # mask both legend symbols
    count = marks.sum(axis=(0, 1))
    result = np.full((2, 2, 80), np.nan)
    for j, centre in enumerate(x):
        col = centre - 1 + count[centre - 1 : centre + 2].argmax()
        for run, mask in enumerate(marks):
            y = np.flatnonzero(mask[:, col])
            if not len(y):
                continue
            # 十字竖线覆盖中心 ±5 px。Allow one more pixel for axis/marker rounding.
            lo, hi = y[-1] - 5, y[0] + 5
            if hi < lo:
                raise ValueError("Unexpected vertical marker span")
            result[0, run, j] = upper - (0.5 * (lo + hi) - top) * dy
            result[1, run, j] = (0.5 * (hi - lo) + 1) * dy
    return result


def figures(folder=DATA, *, download=False):
    """Optional pypdf and Pillow. Extract native pixels without resampling pages."""
    from pypdf import PdfReader

    doc = PdfReader(BytesIO(_source(folder, "ye2019.pdf", download)))
    images = {
        im.name: np.asarray(im.image.convert("RGB"))
        for page in (9, 11)
        for im in doc.pages[page].images
    }
    bars = [_bars(images[f"Im{i}.png"]) for i in (125, 126, 127, 128)]
    amp, fit = np.array(bars).transpose(1, 0, 2).reshape(2, 2, 2, 80)
    freq, width = np.stack(
        [
            _crosses(images["Im132.png"], 0.82, 0.85),
            _crosses(images["Im133.png"], 0.80, 0.84),
        ],
        axis=2,
    )
    return Figures(amp, fit, freq, width)


def spectrum(amplitude):
    """单边空间谱 / Single-sided orders 1–40, excluding DC, Nyquist counted once."""
    a = np.asarray(amplitude, dtype=float)
    if a.shape[-1:] != (80,) or not np.isfinite(a).all() or (a < 0).any():
        raise ValueError("Expected 80 finite nonnegative amplitudes")
    spec = abs(np.fft.rfft(a, axis=-1)[..., 1:]) / 40
    spec[..., -1] /= 2
    return spec


def compare(fig, table):
    """Compare *both* figure labels with Table 1, allowing half a printed unit."""
    idx = np.array(BLADES) - 1
    delta = fig.frequency[..., idx] - table[0, ..., 1]
    return delta, abs(delta) <= fig.half_width[..., idx] + 0.00005


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DATA)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--figures", action="store_true", help="Read PDF Figs. 10, 11 and 14")
    args = parser.parse_args()
    table = read(args.folder, download=args.download)
    calculated = errors(table)
    print("Table 1: EO, blade, SG, BTT, published %, computed %")
    for i, label in enumerate(QUANTITIES):
        print(label)
        for j, eo in enumerate(ORDERS):
            for k, blade in enumerate(BLADES):
                print(eo, blade, *table[i, j, k], f"{calculated[i, j, k]:.6f}")
        print("mean/max absolute [%]", abs(calculated[i]).mean(), abs(calculated[i]).max())
    print("max rounding difference [percentage points]", abs(calculated - table[..., 2]).max())
    if args.figures:
        fig = figures(args.folder, download=args.download)
        for name, values in (("bars", fig.amplitude), ("fit", fig.fitted)):
            spec = spectrum(values)
            print(name, "orders 1–40, peak order and level [test, EO]")
            print(spec.argmax(-1) + 1, spec.max(-1))
            print("peak order in 2–39", spec[..., 1:-1].argmax(-1) + 2)
        print("mean bar heights", fig.amplitude.mean(-1))
        print("visible frequency markers", np.isfinite(fig.frequency).sum(-1))
        delta, consistent = compare(fig, table)
        print("Fig. 14 minus Table 1 BTT [test, EO, blade]", delta)
        print("compatible pairs per figure label", consistent.sum((1, 2)))


if __name__ == "__main__":
    main()
