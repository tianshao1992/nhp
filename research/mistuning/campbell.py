"""低压末级 Campbell 交点 / Kokong et al. (2021), doi:10.1088/1757-899X/1096/1/012092."""

import argparse
import re
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import NamedTuple
from urllib.request import Request, urlopen

import numpy as np

DATA = Path(__file__).resolve().parent / "results" / "campbell" / "kokong2021.pdf"
DOI = "10.1088/1757-899X/1096/1/012092"
URL = f"https://iopscience.iop.org/article/{DOI}/pdf"
TABLE_DIGEST = "eaf741bad21b07910b0995c1e4a6199c7410ba153c73f1fcaba7a67a642f58f6"


class Crossing(NamedTuple):
    mode: int
    eo: int
    rpm: float


class Case(NamedTuple):
    blades: int
    rpm: np.ndarray
    hz: np.ndarray
    reported: list[Crossing]


def crossings(rpm, hz, *, orders=range(1, 7), band=(2500, 3000)):
    """Piecewise-linear intersections. Columns of hz must track the same mode across rows."""
    rpm, hz = np.asarray(rpm, float), np.asarray(hz, float)
    lo, hi = band
    if (
        rpm.ndim != 1
        or len(rpm) < 2
        or not np.isfinite(rpm).all()
        or np.any(np.diff(rpm) <= 0)
        or rpm[0] < 0
        or not rpm[0] <= lo < hi <= rpm[-1]
    ):
        raise ValueError("Expected increasing nonnegative rpm covering the search band")
    if (
        hz.ndim != 2
        or hz.shape[0] != len(rpm)
        or hz.shape[1] == 0
        or not np.isfinite(hz).all()
        or (hz <= 0).any()
    ):
        raise ValueError("Expected positive modal Hz [speed, mode]")
    orders = tuple(orders)
    if not orders or any(
        isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k <= 0 for k in orders
    ):
        raise ValueError("Expected positive integer engine orders")
    hits = []
    for k in sorted(set(orders)):
        # 激振频率为 kN/60 Hz。Keep all sign changes, count roots at knots only once.
        for mode, gap in enumerate(hz.T - k * rpm / 60, 1):
            zero = gap == 0
            flat = zero[:-1] & zero[1:] & (rpm[:-1] < hi) & (rpm[1:] > lo)
            if flat.any():
                raise ValueError(f"Mode {mode}, EO{k}: coincident lines, non-isolated crossing")
            change = (np.signbit(gap[:-1]) != np.signbit(gap[1:])) & ~zero[:-1] & ~zero[1:]
            i = np.flatnonzero(change)
            roots = rpm[i] - gap[i] * np.diff(rpm)[i] / np.diff(gap)[i]
            for n in np.r_[rpm[zero], roots]:
                if lo <= n <= hi:
                    hits.append(Crossing(mode, int(k), float(n)))
    return sorted(hits)


def _sections(text):
    """Take numbers and EO suffixes from Tables 4–7, excluding dynamic IOP cover metadata."""
    text = " ".join(text.split())
    if f"doi:{DOI}" not in text:
        raise ValueError("Unexpected paper DOI")
    sections = []
    for t, blades in ((4, 1), (6, 5)):
        frequency = re.findall(
            rf"Table {t}\. Natural Frequency of {blades} blades? system with rotational speed "
            r"Speed Natural Frequency \(Hz\) rad/sec Hz rpm 1 2 3 4 5 6 ([\d. ]+?) Figure \d+\.",
            text,
        )
        critical = re.findall(
            rf"Table {t + 1} Critical Speed {blades} (?:system blade|blade system) between "
            r"2500-3000 rpm No Mode Critical speed \((?:rpm|RPM)\) Excitation frequency "
            r"ratio ([\d. x]+x)\b",
            text,
        )
        if len(frequency) != 1 or len(critical) != 1:
            raise ValueError(f"Missing or ambiguous Tables {t} and {t + 1}")
        sections.extend([frequency[0], critical[0]])
    if sha256("\n".join(sections).encode()).hexdigest() != TABLE_DIGEST:
        raise ValueError("Unexpected SHA-256 for normalized Tables 4–7")
    return sections


def _case(blades, frequency, critical):
    rows = np.array(frequency.split(), float).reshape(6, 9)
    omega, shaft_hz, rpm = rows[:, :3].T
    if not (
        np.array_equal(rpm, shaft_hz * 60)
        and np.allclose(omega, 2 * np.pi * shaft_hz, atol=0.005, rtol=0)
    ):
        raise ValueError("Inconsistent rad/s, Hz or rpm columns")
    ref = np.array(critical.replace("x", "").split(), float).reshape(-1, 4)
    reported = [Crossing(int(mode), int(eo), float(n)) for _, mode, n, eo in ref]
    return Case(blades, rpm, rows[:, 3:], reported)


def read(path=DATA, *, download=False):
    """Return the single blade, five-blade group and explicit abstract claim [rpm]."""
    from pypdf import PdfReader

    path = Path(path)
    fetch = download and not path.exists()
    if fetch:
        request = Request(
            URL, headers={"User-Agent": "NHP/1.0 (+https://github.com/tianshao1992/nhp)"}
        )
        with urlopen(request, timeout=90) as response:
            pdf = response.read(5_000_000)
    else:
        pdf = path.read_bytes()
    doc = PdfReader(BytesIO(pdf))
    # 按正文页号定位，允许下载封面变化。Body pages 1 and 8–11 of 12.
    text = " ".join(doc.pages[i - 13].extract_text() for i in (1, 8, 9, 10, 11))
    t4, t5, t6, t7 = _sections(text)
    claim = re.search(
        r"For the 5 blades system, natural frequency occurs at ([\d.]+) and ([\d.]+) rpm",
        " ".join(text.split()),
    )
    if claim is None:
        raise ValueError("Unexpected five-blade abstract")
    cases = _case(1, t4, t5), _case(5, t6, t7), tuple(map(float, claim.groups()))
    if fetch:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(pdf)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=DATA)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    single, group, abstract = read(args.path, download=args.download)
    print("Five blades, abstract [rpm]", abstract)
    for case in (single, group):
        frozen = np.broadcast_to(case.hz[-1], case.hz.shape)
        hits = crossings(case.rpm, case.hz)
        print(case.blades, "blade(s), frozen at 3000 rpm", crossings(case.rpm, frozen))
        if [p[:2] for p in hits] != [p[:2] for p in case.reported]:
            raise ValueError("Mode/order pairs disagree with the reference table")
        print("mode  EO  computed_rpm  reported_rpm  difference_rpm")
        for p, ref in zip(hits, case.reported, strict=True):
            print(f"{p.mode:4} {p.eo:3} {p.rpm:13.5f} {ref.rpm:12.1f} {p.rpm - ref.rpm:14.5f}")


if __name__ == "__main__":
    main()
