"""DGEN 380 光学探头互校 / 14-blade fan, no once-per-revolution reference."""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.interpolate import PchipInterpolator

from . import so3

FS = 500_000
BLADES = 14


def read(path=so3.ARCHIVE):
    """Read the four voltage channels in the same verified Mendeley archive."""
    from nptdms import TdmsFile

    with Path(path).open("rb") as raw:
        so3._verify(raw)
        with ZipFile(raw) as z, z.open("Test_files/DG-test.tdms") as src, TdmsFile.open(src) as td:
            group = "Measured Data"
            channels = td[group].channels()
            if [c.name for c in channels] != [f"sensor {i}" for i in range(4)] or any(
                len(c) != 50 * FS or not np.isclose(c.properties["wf_increment"] * FS, 1)
                for c in channels
            ):
                raise ValueError("Expected four 50 s, 500 kHz optical channels")
            signals = np.full((4, 50 * FS), np.nan)
            for block in td.data_chunks():
                for i, c in enumerate(block[group].channels()):
                    signals[i, c.offset : c.offset + len(c)] = c[:]
            if not np.isfinite(signals).all():
                raise ValueError("Incomplete optical channels")
            return signals


def passages(signal, level):
    """Timestamp in samples and mean voltage in a 501-sample centre window."""
    t = so3.pulses(signal, level, 10000)
    if len(t) < 45 or t[0] < 250 or t[-1] + 251 > len(signal):
        raise ValueError("Insufficient complete optical passages")
    volts = np.array([signal[i - 250 : i + 251].mean() for i in t.astype(int)])
    return t, volts


def mismatch(values):
    """归一化重复误差 / Normalized RMS for lags 1 through 42."""
    s = np.std(values)
    if not np.isfinite(s) or s == 0 or len(values) <= 42:
        raise ValueError("No resolvable variation, or too short for lag 42")
    return np.array([np.mean((values[k:] - values[:-k]) ** 2) ** 0.5 / s for k in range(1, 43)])


def align(first, second):
    """Estimate a cyclic shift and signed angle. Each array starts at its own first pulse."""
    (ta, a), (tb, b) = first, second
    if len(ta) != len(tb) or len(ta) < 15 * BLADES:
        raise ValueError("Need matching counts and 15 complete blade sequences")

    def profile(v):
        avg = v.reshape(-1, BLADES).mean(axis=0)
        return (avg - avg.mean()) / avg.std()

    shifts = []
    for section in (slice(0, 7 * BLADES), slice(7 * BLADES, 15 * BLADES)):
        k, _ = so3.register(profile(a[section]), profile(b[section]))
        shifts.append(k)
    if shifts[0] != shifts[1]:
        raise ValueError("Inconsistent alignment in the two intervals")
    # 以第 2 探头的脉冲序号估计转角 / No extrapolation outside the common window.
    i = np.flatnonzero((ta >= tb[0]) & (ta <= tb[-1]))
    if len(i) < 14 * BLADES:
        raise ValueError("Insufficient time overlap")
    phase = PchipInterpolator(tb, np.arange(len(tb)))(ta[i])
    degrees = 360 * (i + shifts[0] - phase) / BLADES
    return shifts[0], (degrees + 180) % 360 - 180


def main():
    records = []
    for i, y in enumerate(read()):
        t, v = passages(y, 0.04 if i % 2 == 0 else 0.20)
        records.append((t, v))
        rpm = 60 * FS / (t[BLADES:] - t[:-BLADES])
        print(f"sensor {i}: {len(t)} pulses, {rpm.min():.2f}–{rpm.max():.2f} rpm")
        for label, feature in (("interval", np.diff(t)), ("voltage", v)):
            err = mismatch(feature)
            print(f"  {label}: best lag {err.argmin() + 1}, RMS at 14 = {err[13]:.4f}")
    for i in range(2):
        k, phase = align(records[i], records[i + 2])
        print(f"V{i + 1}: k={k}, phase 5/50/95% (degrees)", np.percentile(phase, [5, 50, 95]))


if __name__ == "__main__":
    main()
