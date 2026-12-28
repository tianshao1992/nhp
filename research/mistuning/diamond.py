"""五叶盘变速试验 / Estimate resonance passage from uncalibrated root strain.

Diamond, D.H. (2024), ramp rates at 45 degrees, CC BY 4.0. See docs/diamond.md.
All fitting uses the OROS time base. No strain-to-displacement conversion.
"""

import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.signal import resample_poly
from scipy.special import erfcx

SOURCE = "https://bladesight-datasets.s3.amazonaws.com/diamond_et_al/2024_ramp_rates_45_deg.db"
SHA256 = "332ca316b607f85ff9880ce00a2b73b5225181e6ef736b5acc5a6e7c5d9544bf"
RATES = tuple(range(30, 121, 10))
FS = 800  # Hz, 25.6 kHz divided by 32
CARRIER = 125.0


def records(path):
    """Verify the public snapshot before opening it. Read a single test at a time."""
    import duckdb

    with Path(path).open("rb") as raw:
        digest = hashlib.sha256()
        for chunk in iter(lambda: raw.read(1 << 20), b""):
            digest.update(chunk)
        if digest.hexdigest() != SHA256:
            raise ValueError("Unexpected database digest")
    config = {"enable_external_access": "false", "threads": 1, "memory_limit": "768MB"}
    with duckdb.connect(str(path), read_only=True, config=config) as db:
        for rate in RATES:

            def edge(channel, threshold):
                query = (
                    f"select toa from toas_{rate}_s where channel=? and is_rising "
                    "and voltage=? order by toa"
                )
                return db.execute(query, [channel, threshold]).fetchnumpy()["toa"]

            # 原表无时间戳 / Preserve acquisition order before decimation.
            query = f"select voltage::double v from sg_{rate}_s order by rowid"
            strain = resample_poly(db.execute(query).fetchnumpy()["v"], 1, 32)
            yield (
                rate,
                strain,
                edge("OROS OPR", 0.0),
                edge("OROS MPR", 2.5),
                (edge("Kraken OPR", 0.1), edge("Kraken Probe 1", 0.1), edge("Kraken Probe 2", 0.1)),
            )


def shaft(opr, mpr):
    """One-revolution speed from OPR and an independent 80-pulse shaft encoder."""
    for t in (opr, mpr):
        if t.ndim != 1 or len(t) < 3 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
            raise ValueError("Need sorted, distinct finite arrivals")
    centers = (opr[1:] + opr[:-1]) / 2
    speed = 1 / np.diff(opr)
    active = (speed * 60 > 800) & (speed * 60 < 1350)
    ix = np.searchsorted(mpr, opr)
    if not active.any() or np.any(ix[1:][active] >= len(mpr)) or np.any(np.diff(ix)[active] != 80):
        raise ArithmeticError("Check for lost or extra encoder pulses in the analysis band")
    reference = 1 / (mpr[ix[1:][active]] - mpr[ix[:-1][active]])
    return centers, speed, np.max(abs(speed[active] - reference))


def chirp(f, rate, natural, decay):
    """线性扫频的复包络 / Causal response to a unit-amplitude linear chirp.

    Work in the rotating frame of the force. rate is signed Hz/s, decay
    is the free decay constant in 1/s. rate=0 gives the frozen transfer.
    """
    f, rate = np.broadcast_arrays(np.asarray(f, float), np.asarray(rate, float))
    if not (
        0 < natural < np.inf
        and 0 < decay < np.inf
        and np.isfinite(f).all()
        and np.isfinite(rate).all()
    ):
        raise ValueError("Check frequency, rate and positive modal parameters")
    z = np.asarray(decay + 2j * np.pi * (f - natural))
    out = np.empty_like(z)
    sweep = rate != 0
    out[~sweep] = 1 / z[~sweep]
    root = np.sqrt(-1j * np.pi * rate[sweep])
    out[sweep] = np.sqrt(np.pi) * erfcx(z[sweep] / (2 * root)) / (2 * root)
    return out


@dataclass
class Passage:
    seconds: int
    eo: int
    time: float
    rate: float
    drive: float
    measured: float
    amplitude: float
    # Equally spaced drive frequencies for the envelope shape fit.
    shape: np.ndarray


GRID = np.linspace(120.0, 130.0, 101)


def demodulate(strain, sigma):
    """窄带复振幅 / Complex baseband signal at 125 Hz."""
    if (
        strain.ndim != 1
        or len(strain) < FS
        or not np.isfinite(strain).all()
        or not 0.01 <= sigma <= 0.1
    ):
        raise ValueError("Check strain and smoothing width")
    t = np.arange(len(strain)) / FS
    z = gaussian_filter1d(2 * strain * np.exp(-2j * np.pi * CARRIER * t), sigma * FS)
    return t, z


def crossings(seconds, strain, centers, speed, *, sigma=0.035):
    """Separate complete up/down crossings on the tachometer, not on strain peaks."""
    if (
        centers.ndim != 1
        or len(centers) < 3
        or speed.shape != centers.shape
        or not np.isfinite([centers, speed]).all()
        or np.any(np.diff(centers) <= 0)
    ):
        raise ValueError("Check speed and times")
    t, z = demodulate(strain, sigma)
    envelope = abs(z)
    shaft_hz = np.interp(t, centers, speed, left=np.nan, right=np.nan)
    for eo in (6, 7, 8):
        f = eo * shaft_hz
        inside = abs(f - CARRIER) < 5.8
        cuts = np.flatnonzero(np.diff(np.r_[False, inside, False]))
        for start, stop in cuts.reshape(-1, 2):
            # Reject partial ramps and threshold chatter.
            if stop - start < FS * 0.2 or abs(f[start] - f[stop - 1]) < 11:
                continue
            mid = (start + stop) // 2
            p = start + np.argmax(envelope[start:stop])
            if min(p - start, stop - p - 1) < 2 or not envelope[p] > 0:
                raise ArithmeticError("Unresolved or boundary strain maximum")
            # Local fit to shaft speed, using only tachometer samples.
            use = (centers >= t[start]) & (centers <= t[stop - 1])
            alpha, offset = np.polyfit(centers[use] - t[mid], eo * speed[use], 1)
            sample_times = t[mid] + (GRID - offset) / alpha
            if sample_times.min() < t[start] or sample_times.max() > t[stop - 1]:
                raise ArithmeticError("Incomplete frequency coverage")
            shape = np.interp(sample_times, t, envelope)
            instant = CARRIER + np.angle(z[p + 1] * z[p - 1].conj()) * FS / (4 * np.pi)
            yield Passage(seconds, eo, t[p], alpha, f[p], instant, envelope[p], shape)


def curve(f, rate, natural, decay, *, transient, sigma):
    """Observe the predicted complex signal through the same Gaussian demodulator.

    Gaussian quadrature in time avoids a second simulated sample grid.
    The changing drive phase belongs to the measurement even for a frozen FRF.
    """
    f, rate = np.broadcast_arrays(f, rate)
    u, w = np.polynomial.hermite.hermgauss(16)
    dt = sigma * np.sqrt(2) * u
    shifted = f[..., None] + rate[..., None] * dt
    phase = 2j * np.pi * ((f[..., None] - CARRIER) * dt + rate[..., None] * dt**2 / 2)
    motion = chirp(shifted, rate[..., None] if transient else 0.0, natural, decay)
    return (motion * np.exp(phase)) @ (w / np.sqrt(np.pi))


def fit(rows, *, transient, sigma):
    """One pole per EO. Fit only shapes on the selected training records."""
    if not rows or len({x.eo for x in rows}) != 1:
        raise ValueError("Fit one engine order at a time")
    rate = np.array([x.rate for x in rows])[:, None]
    obs = np.stack([x.shape for x in rows])
    obs /= np.linalg.norm(obs, axis=1, keepdims=True)

    def residual(pair):
        y = abs(curve(GRID, rate, *pair, transient=transient, sigma=sigma))
        y /= np.linalg.norm(y, axis=1, keepdims=True)
        return (obs - y).ravel()

    solution = least_squares(residual, [125, 6], bounds=([120, 0.5], [130, 50]))
    if not solution.success or solution.active_mask.any():
        raise ArithmeticError("Unresolved pole or active fit bound")
    return solution.x


def predict(rows, pair, *, transient, sigma):
    """Drive and strain frequency at the largest interior predicted envelope peak."""
    rate = np.array([x.rate for x in rows])
    grid = np.linspace(119.5, 130.5, 551)

    def response(f, a):
        return curve(f, a, *pair, transient=transient, sigma=sigma)

    y = abs(response(grid, rate[:, None]))
    index = np.argmax(y, axis=1)
    if np.any((index == 0) | (index == len(grid) - 1)):
        raise ArithmeticError("Predicted peak touches the band edge")
    a, b, c = (y[np.arange(len(y)), index + i] for i in (-1, 0, 1))
    peak = grid[index] + (grid[1] - grid[0]) * 0.5 * (a - c) / (a - 2 * b + c)
    phase = response(peak + rate / FS, rate) * response(peak - rate / FS, rate).conj()
    return peak, peak + np.angle(phase) * FS / (4 * np.pi)


def compare(passages, sigma):
    for eo in (6, 7, 8):
        subset = [x for x in passages if x.eo == eo]
        train = [x for x in subset if x.seconds % 20 == 0]
        test = [x for x in subset if x.seconds % 20 != 0]
        if not train or not test:
            raise ValueError("Need both training and held-out ramp rates")
        observed = np.array([x.drive for x in test])
        measured = np.array([x.measured for x in test])
        print(
            "EO, training, test, synchronous MAE [Hz]",
            eo,
            len(train),
            len(test),
            np.mean(abs(observed - measured)),
        )
        for transient in (False, True):
            pair = fit(train, transient=transient, sigma=sigma)
            peak, frequency = predict(test, pair, transient=transient, sigma=sigma)
            print(
                "transient, Hz, decay /s, drive and strain MAE [Hz]",
                transient,
                *pair,
                np.mean(abs(observed - peak)),
                np.mean(abs(measured - frequency)),
            )
            yield eo, transient, pair, test, peak, frequency


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--sigma", type=float, default=0.035, help="Time width in seconds")
    args = parser.parse_args()
    rows = []
    for rate, y, opr, mpr, _ in records(args.database):
        t, speed, diff = shaft(opr, mpr)
        group = list(crossings(rate, y, t, speed, sigma=args.sigma))
        print("ramp [s], crossings, shaft discrepancy [Hz]", rate, len(group), diff, flush=True)
        rows.extend(group)
    list(compare(rows, args.sigma))


if __name__ == "__main__":
    main()
