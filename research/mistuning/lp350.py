"""94 叶汽轮机 / IBPA closure and conditional stability at 20% THA.

Mu, Ma & Zivieri (2026), doi:10.3390/app16168122, Tables 1–3 (CC BY).
The optional envelope model is an illustrative extension, not measured mistuning.
"""

import argparse
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import eig, expm, svdvals

DOI = "10.3390/app16168122"
SOURCE = (
    "https://mdpi-res.com/d_attachment/applsci/applsci-16-08122/article_deploy/applsci-16-08122.xml"
)


def read(path):
    """Read the publisher's JATS XML. Never infer blade count from a repeated phase."""
    root = ElementTree.parse(path)
    if root.findtext(".//article-id[@pub-id-type='doi']") != DOI:
        raise ValueError("Unexpected article DOI")

    def table(index):
        rows = root.findall(f".//table-wrap[@id='applsci-16-08122-t00{index}']//tr")
        return [
            ["".join(cell.itertext()).strip().replace("−", "-") for cell in row] for row in rows
        ]

    count = int(next(row[-1] for row in table(1) if row[0] == "number"))
    freq = np.array([row[1:] for row in table(2)[-3:]], float)
    damping = np.array(table(3)[1:], float)
    if (
        count != 94
        or freq.shape != (3, 3)
        or not np.all((freq > 0) & np.isfinite(freq))
        or damping.shape != (9, 4)
        or not np.isfinite(damping).all()
        or not np.array_equal(damping[:, 0], np.arange(0, 361, 45))
    ):
        raise ValueError("Check the R4 blade count, modal frequencies and phase table")
    return count, freq, damping[:, 1:]


def close_ring(samples, count, *, seam=0.5, cubic=False, slope_factor=1.0):
    """Interpolate equal IBPA steps. Bound the unknown curve under a slope hypothesis.

    seam=0 retains the 0° entry, 1 retains 360°. slope_factor multiplies the
    steepest observed secant. Lower and upper bounds concern scalar tabulated
    damping, not the eigenvalues of a mistuned system.
    """
    data = np.array(samples, dtype=float, copy=True)
    if (
        data.ndim != 2
        or len(data) < 3
        or not data.shape[1]
        or not np.isfinite(data).all()
        or not isinstance(count, int)
        or count < 2
        or not 0 <= seam <= 1
        or not 1 <= slope_factor < np.inf
    ):
        raise ValueError("Check phases, blade count, seam and slope factor")
    data[0] = data[-1] = (1 - seam) * data[0] + seam * data[-1]
    phase = np.linspace(0, 360, len(data))
    angle = 360 * np.arange(count) / count
    if cubic:
        value = CubicSpline(phase, data, bc_type="periodic")(angle)
    else:
        value = np.column_stack([np.interp(angle, phase, col) for col in data.T])
    # 环形距离 / A cone at every measurement gives a pointwise admissible interval.
    distance = abs(angle[:, None] - phase)
    distance = np.minimum(distance, 360 - distance)
    rate = slope_factor * abs(np.diff(data, axis=0)).max(axis=0) / phase[1]
    spread = distance[:, :, None] * rate
    return angle, value, (data - spread).max(axis=1), (data + spread).min(axis=1)


def generator(aero, offset):
    """Normalized slow-time generator of a single, isolated positive-frequency family.

    Wave m has phase exp(-2πi m j/N). δ_j is a relative frequency offset.
    The mechanical damping shift −ζ_m I is applied separately.
    """
    aero, offset = np.asarray(aero), np.asarray(offset)
    if (
        aero.ndim != 1
        or len(aero) < 2
        or offset.shape != aero.shape
        or any(a.dtype.kind not in "fiu" or not np.isfinite(a).all() for a in (aero, offset))
    ):
        raise ValueError("Need a real damping value per wave and frequency offset per blade")
    n = len(aero)
    # Uᴴ diag(δ) U in wave coordinates. Do not average opposite directions.
    m = np.arange(n)
    matrix = 1j * np.fft.ifft(offset)[(m[:, None] - m) % n]
    matrix[m, m] -= aero
    return matrix


def envelope(aero, offset):
    """Leading growth and its wave energy partition, before mechanical damping."""
    matrix = generator(aero, offset)
    poles, vectors = eig(matrix)
    lead = poles.real.argmax()
    residual = np.linalg.norm(matrix @ vectors[:, lead] - poles[lead] * vectors[:, lead])
    if residual > 1e-11 * max(1.0, np.linalg.norm(matrix)):
        raise ArithmeticError("Unresolved leading eigenvector")
    # Hermitian part = −diag(aero). Mixing cannot exceed the largest tuned growth.
    margin = -np.dot(aero, abs(vectors[:, lead]) ** 2)
    if abs(margin - poles[lead].real) > 1e-11 * max(1.0, abs(margin)):
        raise ArithmeticError("Modal work and spectral growth disagree")
    return poles, abs(vectors[:, lead]) ** 2


def gain(aero, offset, mechanical, cycles, *, direct=False):
    """Largest amplitude gain over all initial unit envelopes at each supplied time.

    Scalar mechanical damping commutes with the generator. For a uniform time
    grid propagate a single matrix, then shift for all damping levels.
    """
    b = generator(aero, offset)
    z = np.asarray(mechanical, float)
    t = 2 * np.pi * np.asarray(cycles, float)
    if (
        z.ndim != 1
        or not len(z)
        or t.ndim != 1
        or len(t) < 2
        or not np.all(np.isfinite(z) & (z >= 0))
        or not np.isfinite(t).all()
        or t[0] != 0
        or t[1] <= 0
        or not np.allclose(t, t[1] * np.arange(len(t)), rtol=1e-13, atol=0)
    ):
        raise ValueError(
            "Need nonnegative damping values and a uniform cycle grid starting at zero"
        )
    eye = np.eye(len(b))
    if direct:
        return np.array([[svdvals(expm(s * (b - d * eye)))[0] for s in t] for d in z])
    step = expm(t[1] * (b - z.min() * eye))
    amp = np.ones(len(t))
    state = eye
    for j in range(1, len(t)):
        state = step @ state
        amp[j] = svdvals(state)[0]
    return amp * np.exp(-(z - z.min())[:, None] * t)


def pattern(count):
    """A fixed, zero-mean, unit-RMS manufacturing scenario for sensitivity tests only."""
    delta = np.random.default_rng(350).standard_normal(count)
    delta -= delta.mean()
    return delta / np.sqrt(np.mean(delta**2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xml", type=Path)
    parser.add_argument("--mechanical", type=float, default=0.02)
    parser.add_argument(
        "--gain", action="store_true", help="Check transient growth and both interpolants"
    )
    args = parser.parse_args()
    if not 0 <= args.mechanical < np.inf:
        parser.error("Expected finite nonnegative mechanical damping")
    n, freq, table = read(args.xml)
    z = args.mechanical
    print("R4", n, "static, rotating, loaded Hz", freq)
    print(
        "Published angles with negative total damping [row, family], zero based",
        np.argwhere(table + z < 0),
    )
    print("45 deg total", table[1] + z, "wave", n / 8, "closure discrepancy", table[-1] - table[0])
    for seam in [0.0, 0.5, 1.0]:
        for cubic in (False, True):
            angle, a, _, _ = close_ring(table, n, seam=seam, cubic=cubic)
            print(
                "seam, cubic, most unstable wave, critical mechanical, negative counts",
                seam,
                cubic,
                a.argmin(axis=0),
                -a.min(axis=0),
                (a + z < 0).sum(axis=0),
            )
    for factor in (1.0, 2.0, 4.0):
        angle, a, lo, hi = close_ring(table, n, slope_factor=factor)
        print(
            "slope, guaranteed and possible negative counts",
            factor,
            (hi + z < 0).sum(axis=0),
            (lo + z < 0).sum(axis=0),
        )
    print("nearest phase", angle[12], "aero", a[12])
    for family, damping in enumerate(a.T):
        for sigma in [0.0, 0.002, 0.005, 0.01, 0.02]:
            poles, weights = envelope(damping, sigma * pattern(n))
            print(
                "family, frequency RMS, critical damping, unstable poles, leading wave, growth/s",
                family + 1,
                sigma,
                poles.real.max(),
                int((poles.real > z).sum()),
                weights.argmax(),
                2 * np.pi * freq[family, 2] * (poles.real.max() - z),
            )

    if args.gain:
        cycles = np.arange(401) / 4
        for cubic in (False, True):
            damping = close_ring(table, n, cubic=cubic)[1][:, 0]
            offset = 0.02 * pattern(n)
            poles, _ = envelope(damping, offset)
            amp = gain(damping, offset, [z], cycles)[0]
            i = int(amp.argmax())
            print(
                "cubic, critical mechanical, peak cycle, amplitude, last",
                cubic,
                poles.real.max(),
                cycles[i],
                amp[i],
                amp[-1],
            )


if __name__ == "__main__":
    main()
