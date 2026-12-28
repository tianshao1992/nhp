"""叶尖定时独立复核 / Compare two probe records to strain without calibrating tip motion."""

import argparse

import numpy as np
from scipy.interpolate import PchipInterpolator

from research.mistuning import diamond


def register(opr, kraken):
    """Clock offset from alternating OPR pulses. Test the unused pulses separately."""
    if any(
        t.ndim != 1 or len(t) < 3 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
        for t in (opr, kraken)
    ):
        raise ValueError("Expected increasing OPR times")
    rpm = 60 / np.diff(kraken)
    active = (rpm > 800) & (rpm < 1350)
    # Both clocks report seconds in the dataset. Missed pulses at low speed
    # make an index-to-index join inappropriate.
    j = np.searchsorted(opr, kraken).clip(1, len(opr) - 1)
    j -= abs(opr[j - 1] - kraken) < abs(opr[j] - kraken)
    diff = kraken - opr[j]
    if np.any((abs(diff[:-1][active]) >= 0.001) | (abs(diff[1:][active]) >= 0.001)) or np.any(
        np.diff(j)[active] != 1
    ):
        raise ArithmeticError("Check OPR clock alignment or missing revolutions")
    train = np.arange(len(active)) % 2 == 0
    if not (active & train).any() or not (active & ~train).any():
        raise ArithmeticError("Insufficient common revolutions")
    shift = np.median(diff[:-1][active & train])
    return active, shift, np.max(abs(diff[:-1][active & ~train] - shift))


def slots(opr, arrivals, active, *, offset=0.0):
    """Label blades by angular position, dropping missing or duplicated arrivals.

    The nominal 56° follows the observed median of the first arrival.
    Pair probe 2 after the same blade's passage, including a wrap across OPR.
    """
    if (
        np.shape(active) != (len(opr) - 1,)
        or not np.isfinite(arrivals).all()
        or arrivals.ndim != 1
        or np.any(np.diff(arrivals) < 0)
    ):
        raise ValueError("Check revolution mask and sorted finite probe times")
    angle = PchipInterpolator(opr, np.arange(len(opr)), extrapolate=False)(arrivals)
    valid = np.isfinite(angle)
    angle, arrivals = angle[valid], arrivals[valid]
    for blade in range(5):
        expected = (56 + 72 * blade + offset) / 360
        turn = np.rint(angle - expected).astype(int)
        dev = (angle - expected - turn) * 360
        keep = (abs(dev) < 4) & (turn >= 0) & (turn < len(active))
        idx = turn[keep]
        use = active[idx] & (np.bincount(idx, minlength=len(active))[idx] == 1)
        if not use.any():
            raise ArithmeticError(f"Missing entire blade {blade + 1}")
        error = dev[keep][use]
        yield arrivals[keep][use], error - np.median(error)


def compare(opr, probes, strain, rows, *, sigma=0.035):
    """Independent time samples at measured passages. Never fit a phase per blade."""
    t, p1, p2 = probes
    active, shift, err = register(opr, t)
    ts, z = diamond.demodulate(strain, sigma)
    values = np.full((2, 5, len(rows)), np.nan)
    dropped = np.zeros((2, 5), int)
    for j, arrivals in enumerate((p1, p2)):
        for b, (times, angle) in enumerate(slots(t, arrivals, active, offset=20.1 * j)):
            dropped[j, b] = active.sum() - len(times)
            times = times - shift
            voltage = np.real(
                np.interp(times, ts, z, left=np.nan, right=np.nan)
                * np.exp(2j * np.pi * diamond.CARRIER * times)
            )
            for i, row in enumerate(rows):
                center = row.time + (diamond.CARRIER - row.drive) / row.rate
                use = abs(times - center) * abs(row.rate) < 5.7
                if use.sum() >= 8 and np.std(voltage[use]) > 0 and np.std(angle[use]) > 0:
                    values[j, b, i] = np.corrcoef(angle[use], voltage[use])[0, 1]
    return values, shift, err, dropped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database")
    args = parser.parse_args()
    correlations = []
    for seconds, strain, opr, mpr, probes in diamond.records(args.database):
        t, speed, _ = diamond.shaft(opr, mpr)
        rows = list(diamond.crossings(seconds, strain, t, speed))
        rho, shift, err, dropped = compare(opr, probes, strain, rows)
        print(
            "s, offset and held-out max [µs], excluded slots",
            seconds,
            shift * 1e6,
            err * 1e6,
            dropped.sum(),
        )
        correlations.append(rho)
    table = np.concatenate(correlations, axis=2)
    print("valid", np.isfinite(table).sum(axis=2))
    print("correlation by probe and blade", np.nanmedian(table, axis=2))


if __name__ == "__main__":
    main()
