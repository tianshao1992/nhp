"""实测径流涡轮叶片导纳 / Tsiris et al., doi:10.17028/rd.lboro.32955863.v1 (CC BY 4.0)."""

import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.optimize import least_squares
from scipy.signal import find_peaks

DATA = Path(__file__).resolve().parent / "results" / "radial" / "impact.zip"
URL = "https://ndownloader.figshare.com/files/66498416"
SHA256 = "c88751d4ae1c938f684201889d9ed6f6339f93b6404d7b373ab0415e54875537"
MEMBER = "Impact Testing on a Radial Turbine/impact_testing_data.mat"


def read(path=DATA, *, full=False, download=False):
    """频率、力谱、速度谱、多击标签、次峰比。Rows are trials of one blade."""
    import h5py

    path = Path(path)
    if download and not path.exists():
        with urlopen(URL, timeout=120) as source:
            data = source.read(239_933_815)
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise ValueError("Unexpected Figshare download")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            out.write(data)
        del data
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("Expected Figshare v1 archive")
        with ZipFile(stream) as archive:
            mat = BytesIO(archive.read(MEMBER))
    n = 1_000_000 if full else 250_000
    freq = rfftfreq(n, 1e-6)
    bins = np.flatnonzero((freq >= 1000) & (freq <= 20_000))
    with h5py.File(mat, "r") as file:
        # MATLAB v7.3 行列相反，整批读取连续时间块。Read all trials per HDF5 chunk.
        time = file["time"][:].ravel()
        if not np.allclose(time, np.arange(1_000_000) * 1e-6, rtol=0, atol=1e-12):
            raise ValueError("Expected a 1 MHz time base")
        multiple = file["multiImp_idx"][:].ravel().astype(bool)
        force = file["force"][:, :n]
        ratios = np.array([second_peak(row) for row in force])
        force = rfft(force, overwrite_x=True)[:, bins]
        velocity = rfft(file["velocity"][:, :n], overwrite_x=True)[:, bins]
    return freq[bins], force, velocity, multiple, ratios


def second_peak(force):
    """第二冲击峰相对幅值，低于主峰 10% 记零。Require 0.5 ms peak separation at 1 MHz."""
    peaks, _ = find_peaks(force, height=0.1 * force.max(), distance=500)
    return np.partition(force[peaks], -2)[-2] / force.max() if peaks.size > 1 else 0.0


def mobility(force, velocity, *, weighted=True):
    """Complex V/F per bin. H1 uses force power weights, baseline averages trial ratios."""
    if force.shape != velocity.shape or force.ndim != 2 or not force.shape[0]:
        raise ValueError("Expected matching trial × frequency spectra")
    if not np.isfinite(force).all() or not np.isfinite(velocity).all():
        raise ValueError("Nonfinite spectra")
    power = (abs(force) ** 2).sum(0)
    if np.any(power == 0) or (not weighted and np.any(force == 0)):
        raise ValueError("Missing excitation")
    if not weighted:
        return (velocity / force).mean(0)
    return (force.conj() * velocity).sum(0) / power


def fit(freq, h):
    """局部单模态导纳拟合，返回峰频、拟合频率、阻尼比和相对残差。"""
    if (
        freq.ndim != 1
        or freq.shape != h.shape
        or freq.size < 5
        or not np.isfinite(freq).all()
        or freq.min() <= 0
        or np.any(np.diff(freq) <= 0)
        or not np.isfinite(h).all()
        or np.ptp(abs(h)) == 0
    ):
        raise ValueError("Expected a positive increasing frequency band and varying mobility")
    peak = freq[np.argmax(abs(h))]

    def residual(params):
        natural, damping = params
        r = freq / natural
        mode = 1j * r / (1 - r**2 + 2j * damping * r)
        # 变投影法。Eliminate complex residue and background by linear least squares.
        basis = np.column_stack((mode, np.ones_like(mode)))
        error = basis @ np.linalg.lstsq(basis, h, rcond=None)[0] - h
        return np.r_[error.real, error.imag] / np.linalg.norm(h)

    solution = least_squares(
        residual, [peak, 0.01], x_scale="jac", bounds=([freq[0], 1e-5], [freq[-1], 0.2])
    )
    if not solution.success or solution.active_mask.any():
        raise ValueError("Local pole fit failed or reached a bound")
    return peak, *solution.x, np.linalg.norm(solution.fun)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=DATA)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--full", action="store_true", help="1 s instead of 0.25 s")
    args = parser.parse_args()
    freq, force, velocity, multi, ratios = read(args.path, full=args.full, download=args.download)
    train = np.arange(len(multi)) < 50
    print("single/multiple", (~multi).sum(), multi.sum(), "bin [Hz]", freq[1] - freq[0])
    for threshold in (0.2, 0.5):
        print(
            "second impact threshold",
            threshold,
            "disagreements",
            ((ratios >= threshold) != multi).sum(),
        )
    print("training set, prediction errors [%] for held-out single/multi: 1–10 and 10–20 kHz")
    for group, mask in (("single", ~multi), ("multi", multi), ("all", np.ones_like(multi))):
        idx = train & mask
        for weighted in (False, True):
            h = mobility(force[idx], velocity[idx], weighted=weighted)
            errors = []
            for band in (freq <= 10000, freq >= 10000):
                for test in (~train & ~multi, ~train & multi):
                    measured = velocity[test][:, band]
                    error = force[test][:, band] * h[band] - measured
                    errors.append(100 * np.linalg.norm(error) / np.linalg.norm(measured))
            print(group, idx.sum(), "H1" if weighted else "mean", np.round(errors, 4))

    print("peak [Hz], fitted frequency [Hz], damping ratio, fit residual per split")
    for center in (4750, 9200, 12550, 13500, 17750):
        band = abs(freq - center) <= 150
        for split, mask in (("train", train), ("test", ~train)):
            h = mobility(force[mask][:, band], velocity[mask][:, band])
            print(center, split, np.round(fit(freq[band], h), 6))


if __name__ == "__main__":
    main()
