"""双燕尾自由衰减 / Glorioso & Botto, Mendeley Data, doi:10.17632/xkssd7gr92.1."""

import argparse
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from scipy import signal
from scipy.io import loadmat

ARCHIVE = Path(__file__).resolve().parent / "results" / "botto" / "xkssd7gr92.zip"
FS = 100_000
BANDS = {1: (345, 705), 2: (1110, 1650)}
MAT = {
    1: (
        "FIRST_BENDING_MODE",
        525_982_295,
        "34a43bea3f92a61191e16b461e75334f1cc673fb26c2a1c816ac50589e73fa32",
    ),
    2: (
        "SECOND_BENDING_MODE",
        1_823_666_236,
        "285c2f496e6927d5a69a925b6f54c787c71ce4ed75abd4425b7ab7dd79532dfa",
    ),
}


@dataclass
class Trial:
    mode: int
    number: int
    load: float  # axial force [N], not interface normal force
    raw: np.ndarray  # measured laser velocity [mm/s]
    switch: int | None  # last block of shaker activity, end index
    template: np.ndarray  # published filtered velocity on the raw time grid
    time: np.ndarray  # processed time [s], relative to template start
    reference: np.ndarray  # frequency [Hz], dimensionless loss factor
    amplitude: np.ndarray  # published antinode displacement [micrometres]


def _last_switch(current):
    """末次电流块 / End of the last active 5 ms block. Secondary pulses can mislead."""
    if not current.size:
        return None
    rms = current.reshape(-1, FS // 200).std(axis=1)
    active = np.flatnonzero(rms > 0.1 * rms.max())
    return int((active[-1] + 1) * (FS // 200)) if len(active) else None


def _trial(mode, index, measured, processed):
    def field(obj, key):
        for name in key.split("/"):
            obj = obj[name]
        return np.asarray(obj).ravel()

    raw = field(measured, "LaserVelocity/value")
    clock = field(measured, "LaserVelocity/time")
    if raw.shape != clock.shape or not np.allclose(
        clock, np.arange(len(raw)) / FS, rtol=0, atol=1e-9
    ):
        raise ValueError("Expected uniform 100 kHz laser data")
    load = field(measured, "BC/AxialForce/pressureGauge/Force").item()
    current = field(measured, "BC/ShakerInput/Current/value")
    if current.size and not np.array_equal(field(measured, "BC/ShakerInput/Current/time"), clock):
        raise ValueError("Check shaker and laser clocks")
    time = field(processed, "FreeDecay_time")
    time = time - time[0]
    y = field(processed, "FreeDecay_FilteredVelocity/value")
    ref = np.column_stack([field(processed, key) for key in ("NaturalFrequency", "LossFactor")])
    amplitude = field(processed, "FreeDecay_DisplacementAmplitude")
    if amplitude.shape != time.shape or not np.isfinite(amplitude).all() or np.any(amplitude <= 0):
        raise ValueError("Invalid displacement amplitude")
    if len(ref) != len(time) or np.any(np.diff(time) <= 0) or not np.isfinite(ref).all():
        raise ValueError("Invalid processed time or reference")
    # 一弯处理结果的时间步长随记录变化 / Do not assume equal sample rates.
    template = np.interp(np.arange(0, time[-1], 1 / FS), time, y)
    return Trial(mode, index, load, raw, _last_switch(current), template, time, ref, amplitude)


def trials(path=ARCHIVE):
    """Yield 15 v5 and 59 v7.3 records. Only checked MAT data enter the reader."""
    with ZipFile(path) as archive:
        for mode, (key, size, digest) in MAT.items():
            info = archive.getinfo(f"Measured and Processed Data/{key}.mat")
            if info.file_size != size:
                raise ValueError("Unexpected MAT size")
            with TemporaryDirectory(dir=Path(path).parent) as folder:
                file = Path(folder) / f"{key}.mat"
                with archive.open(info) as stream, file.open("xb") as f:
                    copyfileobj(stream, f, 1 << 20)
                with file.open("rb") as f:
                    if file_digest(f, "sha256").hexdigest() != digest:
                        raise ValueError("Unexpected MAT SHA-256. Check Mendeley version 1.")
                if mode == 1:
                    for i, row in enumerate(loadmat(file, simplify_cells=True)[key], 1):
                        yield _trial(1, i, row["MEASURED_DATA"], row["PROCESSED_DATA"])
                else:
                    import h5py

                    with h5py.File(file, "r") as mat:
                        data = mat[key]
                        for j in range(len(data["MEASURED_DATA"])):
                            m = mat[data["MEASURED_DATA"][j, 0]]
                            p = mat[data["PROCESSED_DATA"][j, 0]]
                            yield _trial(2, j + 1, m, p)


def _band(x, mode, fs=FS):
    sos = signal.butter(4, BANDS[mode], fs=fs, btype="bandpass", output="sos")
    return signal.sosfiltfilt(sos, x)


def _match(z, y):
    """Least squares without fitting a gain. FFT only supplies the inner product."""
    energy = np.r_[0, np.cumsum(z**2)]
    cost = (
        energy[len(y) :]
        - energy[: -len(y)]
        - 2 * signal.correlate(z, y, mode="valid", method="fft")
    )
    k = int(cost.argmin())
    return k, float(np.linalg.norm(z[k : k + len(y)] - y) / np.linalg.norm(y))


def register(raw, template, mode, *, method="fast", switch=None):
    """Return original sample offset and relative waveform mismatch. No f or η used."""
    if (
        mode not in BANDS
        or raw.ndim != 1
        or template.ndim != 1
        or len(raw) < len(template)
        or len(template) < FS // 100
        or not np.isfinite(raw).all()
        or not np.isfinite(template).all()
        or not np.any(template)
    ):
        raise ValueError("Check velocity and template")
    if method == "full":
        return _match(_band(raw, mode), template)
    if method == "fast":
        # 带抗混叠的粗定位 / Search at 10 kHz, refine within ±25 ms at 100 kHz.
        coarse = _band(signal.resample_poly(raw, 1, 10), mode, FS // 10)
        center = 10 * _match(coarse, template[::10])[0]
        start, stop = center - FS // 40, center + FS // 40 + len(template)
    elif method == "switch" and switch is not None:
        start, stop = switch - FS // 5, switch + FS
    else:
        raise ValueError("Unknown method or missing shaker activity")
    start = max(0, start)
    stop = min(len(raw), stop)
    if stop - start < len(template):
        raise ValueError("Incomplete template window")
    pad = FS // 20
    a = max(0, start - pad)
    filtered = _band(raw[a : stop + pad], mode)
    k, error = _match(filtered[start - a : stop - a], template)
    if method == "fast" and error > 0.05:
        return _match(_band(raw, mode), template)
    return k + start, error


def estimate(raw, k, n, mode, cycles=(6, 12, 16)):
    """Global and local phase/log-amplitude slopes from an aligned laser window."""
    if mode not in BANDS or k < 0 or n < 2 or k + n > len(raw):
        raise ValueError("Invalid decay interval")
    a = max(0, k - FS // 10)
    z = signal.hilbert(_band(raw[a : k + n + FS // 10], mode))[k - a : k - a + n]
    if not np.isfinite(z).all() or np.any(abs(z) == 0):
        raise ValueError("Missing analytic signal")
    phase = np.unwrap(np.angle(z))
    log_amp = np.log(abs(z))
    centers = np.rint(np.linspace(0.2, 0.8, 21) * (n - 1)).astype(int)

    def slopes(idx):
        x = idx - idx.mean(axis=-1, keepdims=True)
        gain = FS / (x * x).sum(axis=-1)
        freq = gain * (x * phase[idx]).sum(axis=-1) / (2 * np.pi)
        loss = -gain * (x * log_amp[idx]).sum(axis=-1) / (np.pi * freq)
        return np.stack((freq, loss), axis=-1)

    global_pair = slopes(np.arange(n // 10, 9 * n // 10))
    estimates = [np.broadcast_to(global_pair, (len(centers), 2))]
    for count in cycles:
        radius = round(count * FS / (2 * np.mean(BANDS[mode])))
        if not 0 < radius <= min(centers[0], n - 1 - centers[-1]):
            raise ValueError("Cycle window outside the decay interval")
        estimates.append(slopes(centers[:, None] + np.arange(-radius, radius + 1)))
    return centers / FS, np.stack(estimates)


def errors(record, offset):
    """RMSE per method and quantity. Interpolate the reference only after fitting."""
    t, est = estimate(record.raw, offset, len(record.template), record.mode)
    ref = np.column_stack([np.interp(t, record.time, y) for y in record.reference.T])
    return np.sqrt(np.mean((est - ref) ** 2, axis=1)), (est[:, :, 1] < 0).any(axis=1)


def benchmark(record, repeats):
    """Time only registration. Alternate order and verify every offset before reporting."""
    times = np.empty((repeats, 2))
    args = (record.raw, record.template, record.mode)
    answer = None
    for j in range(repeats):
        for i in (0, 1) if j % 2 == 0 else (1, 0):
            start = perf_counter()
            pair = register(*args, method=("full", "fast")[i])
            times[j, i] = perf_counter() - start
            if answer is not None and (pair[0] != answer[0] or abs(pair[1] - answer[1]) > 1e-7):
                raise ValueError(f"Registration mismatch mode {record.mode} record {record.number}")
            answer = pair
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument(
        "--check",
        type=int,
        default=0,
        metavar="N",
        help="repeat full and fast registration N times",
    )
    args = parser.parse_args()
    if args.check < 0:
        parser.error("--check must be non-negative")
    results = {1: [], 2: []}
    times = np.zeros((args.check, 2))
    missing = 0
    for r in trials(args.archive):
        params = (r.raw, r.template, r.mode)
        k, e = register(*params)
        if args.check:
            if r.number == 1:
                benchmark(r, 1)  # 每模态预热 / warm up both paths outside timing
            times += benchmark(r, args.check)
        if r.switch is None:
            missing += 1
        else:
            pos, err = register(*params, method="switch", switch=r.switch)
            if pos != k:
                print(
                    "Switch mismatch: mode, trial, s, switch error, full-record error",
                    r.mode,
                    r.number,
                    k / FS,
                    round(err, 4),
                    round(e, 4),
                )
        if e > 0.05:
            raise ValueError(f"Inspect registration mode {r.mode} trial {r.number}: {e}")
        rmse, negative = errors(r, k)
        results[r.mode].append((r.load, e, rmse, negative))
    print("Missing shaker records:", missing)
    for mode, rows in results.items():
        load, reg, rmse, neg = map(np.array, zip(*rows))
        print(
            "Mode, records, axial load count/min/max (N), max registration error",
            mode,
            len(rows),
            len(set(load)),
            min(load),
            max(load),
            round(max(reg), 5),
        )
        print("Constant, 6, 12, 16 cycles: RMS Hz and eta, wins vs constant, negative eta trials")
        print(
            np.sqrt(np.mean(rmse**2, axis=0)),
            (rmse < rmse[:, 0:1]).sum(axis=0),
            neg.sum(axis=0),
            sep="\n",
        )
    if args.check:
        print("Registration [s], full / fast, across both modes\n", times)


if __name__ == "__main__":
    main()
