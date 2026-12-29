"""逐叶实测 / Usmanov et al. 48-blade ARIAS rig and a separate 18-blade modal audit.

Read publisher figures and JATS tables, not the underlying experimental traces.
See docs/rig_measurements.md for attribution, calibration and limits.
"""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree

import numpy as np
from scipy.signal import fftconvolve

DATA = Path(__file__).resolve().parent / "results" / "rig26"
SOURCES = {
    "arias.xml": "0ac86dae1154406935619048024d901fc5eb8aeeac969c1d37423cdb3a424d3b",
    "rig18.xml": "1c30d5ec4a55f6aa76a22e81b2b5b7db0274142e1c0166318515452f47b57e30",
    "g007.png": "5593286791dfeee7773dd3ed7c2b0b2fb460e4b7702ef728110629f5c9f6d795",
    "g008.png": "87a3cbd7d4d24a496ea3f91fc8c47da96d69af00585939e30cf355dbed6aff1e",
}
# Left, right, top, bottom (pixel), lower and upper ordinate. Both abscissae span 0..50.
PANELS = (
    ((176, 1407, 81, 1040, 0, 250), (1723, 2929, 93, 1042, 490, 530)),
    ((174, 1394, 85, 1089, 0, 250), (1684, 2873, 94, 1091, 495, 530)),
)


def source(folder, name, *, download=False):
    article = "16-07648" if name == "rig18.xml" else "14-10597"
    image = name.endswith(".png")
    url = f"https://mdpi-res.com/d_attachment/applsci/applsci-{article}/article_deploy/"
    file = f"applsci-{article}"
    url += f"html/images/{file}-{name}" if image else file + ".xml"
    path = folder / name
    fetch = download and not path.exists()
    if fetch:
        with urlopen(url, timeout=45) as response:
            data = response.read(2_000_000)
    else:
        data = path.read_bytes()
    if sha256(data).hexdigest() != SOURCES[name]:
        raise ValueError(f"Unexpected {name} version. Check the table and axis calibration.")
    if fetch:
        folder.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as stream:
            stream.write(data)
    return data


def table(xml, number):
    rows = xml.findall(f".//table-wrap[@id='applsci-{number}']//tr")
    return [
        ["".join(cell.itertext()).strip().replace("−", "-") for cell in row] for row in rows[1:]
    ]


def modal_audit(percent):
    """Eq. 37. A column mean must be consistent with zero at the printed resolution."""
    a = np.asarray(percent, float)
    if a.ndim != 2 or not a.size or not np.isfinite(a).all() or np.any(a <= -100):
        raise ValueError("Need finite perturbations of positive squared frequencies")
    mean = a.mean(axis=0)
    return mean, abs(mean) <= 0.05 + 1e-12


def read18(data):
    root = ElementTree.fromstring(data)
    if root.findtext(".//article-id[@pub-id-type='doi']") != "10.3390/app16157648":
        raise ValueError("Unexpected 18-blade source")
    rows = np.array(table(root, "16-07648-t002"), float)
    if rows.shape != (18, 12) or not np.array_equal(rows[:, 0], np.arange(1, 19)):
        raise ValueError("Expected 11 modal families in blade order")
    return modal_audit(rows[:, 1:])


def read48(data):
    root = ElementTree.fromstring(data)
    if root.findtext(".//article-id[@pub-id-type='doi']") != "10.3390/app142210597":
        raise ValueError("Unexpected 48-blade source")
    summary = table(root, "14-10597-t001")
    numbers = np.array([[float(s.split()[0]) for s in row[-2:]] for row in summary])
    measured = numbers.reshape(2, 3, 2).transpose(1, 0, 2)
    # Tables 2–4 also contain a percentage difference, not a third observation.
    pairs = []
    for n in (2, 3, 4):
        rows = table(root, f"14-10597-t00{n}")
        if [row[0] for row in rows] != ["Experimental", "Numerical", "Difference"]:
            raise ValueError("Check row labels in comparison table")
        pairs.append([row[1:3] for row in rows[:2]])
    pairs = np.array(pairs, float)
    if pairs.shape != (3, 2, 2) or not np.array_equal(measured[:, :, 0], pairs[:, 0]):
        raise ValueError("Check experimental means across Tables 1 to 4")
    return measured, pairs[:, 1]


def markers(mask, panel, radius=11.5):
    x0, x1, y0, y1, low, high = panel
    dy, dx = np.mgrid[-18:19, -18:19]
    disk = np.hypot(dx, dy) <= radius
    ring = (np.hypot(dx, dy) >= radius + 1) & (np.hypot(dx, dy) <= radius + 6)
    score = fftconvolve(
        mask[y0:y1, x0:x1].astype(np.float32), disk / disk.sum() - ring / ring.sum(), mode="same"
    )
    xs = np.rint(np.arange(1, 49) * (x1 - x0) / 50).astype(int)
    scores = score[:, xs[:, None] + np.arange(-1, 2)].max(axis=2)
    ids = scores.argmax(axis=0)
    quality = scores.max(axis=0)
    return high - ids * (high - low) / (y1 - y0), quality


def read_chart(data, panels, radius):
    from PIL import Image

    image = np.asarray(Image.open(BytesIO(data)).convert("RGB"), dtype=np.int16)
    r, g, b = image.transpose(2, 0, 1)
    blue = (b - r > 65) & (g - r > 38) & (b - g > 30) & (g < 156)
    red = (r - g > 78) & (r - b > 80) & (g > 30)
    return np.array([[markers(mask, panel, radius) for panel in panels] for mask in (blue, red)])


def blade_peaks(images, radius=11.5):
    """Return [free, Al, steel] × [amplitude µm, frequency Hz] × blade.

    蓝色参考曲线在两幅图中重复，逐点选取圆点对比度更高的一幅。
    """
    a, b = [read_chart(data, panels, radius) for data, panels in zip(images, PANELS, strict=True)]
    left, right = a[0], b[0]
    nominal = np.where(left[:, 1] > right[:, 1], left[:, 0], right[:, 0])
    contrast = np.stack((np.maximum(left[:, 1], right[:, 1]), a[1, :, 1], b[1, :, 1]))
    if not np.all(contrast >= 0.20):
        raise ArithmeticError("Unresolved marker. Do not fill from adjacent blades.")
    return np.stack((nominal, a[1, :, 0], b[1, :, 0]))


def holdout(baseline, damped, groups=4):
    """Contiguous blade blocks. Compare group means with a uniform attenuation and shift."""
    x, y = np.asarray(baseline, float), np.asarray(damped, float)
    if (
        x.ndim != 2
        or len(x) != 2
        or x.shape != y.shape
        or not 2 <= groups <= x.shape[1]
        or not np.all(np.isfinite([x, y]))
        or np.any(x <= 0)
        or np.any(y <= 0)
    ):
        raise ValueError("Need paired positive peak amplitudes and frequencies")
    flat, scaled = np.empty_like(x), np.empty_like(x)
    for block in np.array_split(np.arange(x.shape[1]), groups):
        train = np.ones(x.shape[1], bool)
        train[block] = False
        a = x[:, train].mean(axis=1)
        b = y[:, train].mean(axis=1)
        flat[:, block] = b[:, None]
        scaled[0, block] = x[0, block] * b[0] / a[0]
        scaled[1, block] = x[1, block] + (b[1] - a[1])
    return flat, scaled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DATA)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    data = {name: source(args.folder, name, download=args.download) for name in SOURCES}
    mean, valid = read18(data["rig18.xml"])
    print("18 blades: column means [percentage points]", mean)
    print("Rejected modal families (1-based)", np.flatnonzero(~valid) + 1)
    measured, simulated = read48(data["arias.xml"])
    images = (data["g007.png"], data["g008.png"])
    series = np.stack([blade_peaks(images, r) for r in (10.5, 11.5, 12.5)])
    values = series[1]
    observed = np.stack((values.mean(-1), values.std(-1, ddof=1)), axis=-1)
    print("48 blades: Table 1 and digitized [mean, sample std]", measured, observed)
    if np.any(abs(observed - measured) > np.array([0.5, 0.15])[None, :, None]):
        raise ArithmeticError("Digitization does not reproduce Table 1")
    print("Max change over marker radii", np.max(abs(series - values), axis=(0, 3)))
    print(
        "Experimental and simulated mean shifts [Hz]",
        measured[1:, 1, 0] - measured[0, 1, 0],
        simulated[1:, 1] - simulated[0, 1],
    )
    for i, name in enumerate(("aluminum", "steel"), 1):
        delta = series[:, i, 0] - series[:, 0, 0]
        print(
            name,
            "blade numbers increasing by >3 µm at all radii",
            np.flatnonzero(delta.min(0) > 3) + 1,
        )
        print("Largest increase: blade, µm", delta[1].argmax() + 1, delta[1].max())
        for prediction in holdout(values[0], values[i]):
            print("Held-out MAE [µm, Hz]", np.mean(abs(prediction - values[i]), axis=1))


if __name__ == "__main__":
    main()
