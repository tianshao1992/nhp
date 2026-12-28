"""SO-3 轴流压气机原始叶尖定时 / Aldabaldetreku, doi:10.17632/v3zjdc9xsn.1.

Only the optical V2 signals and the independent once-per-revolution (OPR)
channel are used. See so3_peaks for a separate high-speed experiment.
"""

import argparse
import shutil
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryFile
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
from scipy.interpolate import PchipInterpolator

DATA = Path(__file__).resolve().parent / "results" / "so3"
ARCHIVE = DATA / "Bilevel_Algorithm_BTC_BTT.zip"
URL = "https://data.mendeley.com/public-api/zip/v3zjdc9xsn/download/1"
HEADERS = {"User-Agent": "NHP/1.0 (+https://github.com/tianshao1992/nhp)"}
DIGEST = "5c34fa64bada8688ddbf9ee440829a0ff3c80855b364811d6f230b3f199981ec"
FS = 250_000
BLADES = 28
PROBES = {"OS-T-H": "X4-ai12", "OS-T-L": "X4-ai15", "OS-P": "X4-ai14"}


def _verify(stream):
    stream.seek(0)
    if file_digest(stream, "sha256").hexdigest() != DIGEST:
        raise ValueError("Unexpected SHA-256. Check the inner Mendeley ZIP, version 1.")
    stream.seek(0)


def _download(path):
    """Keep only the checked inner archive. Never execute or unpack MATLAB code."""
    with TemporaryFile(dir=path.parent) as outer, TemporaryFile(dir=path.parent) as inner:
        with urlopen(Request(URL, headers=HEADERS), timeout=120) as response:
            while chunk := response.read(1024 * 1024):
                outer.write(chunk)
                if outer.tell() > 370_000_000:
                    raise ValueError("Unexpected Mendeley package size")
        with ZipFile(outer) as package:
            info = package.getinfo(f"{ARCHIVE.stem}/{ARCHIVE.name}")
            if info.file_size != 353_815_187:
                raise ValueError("Unexpected inner ZIP size")
            with package.open(info) as content:
                shutil.copyfileobj(content, inner)
        _verify(inner)
        with path.open("xb") as out:
            shutil.copyfileobj(inner, out)


def read(path=ARCHIVE, *, download=False):
    """Read the 10–50 s interval in ADC counts. No data are fetched by default."""
    path = Path(path)
    if download and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        _download(path)
    with path.open("rb") as source:
        _verify(source)
        channels = {}
        with ZipFile(source) as archive:
            for name, channel in {"OPR": "X5-ai2", **PROBES}.items():
                base = "Test_files/SO-test/" + channel
                fmt = archive.read(base + ".dat").splitlines()
                if fmt != [b"250000", b"16", b"1", b"PCM", b"INTEL"]:
                    raise ValueError(f"{channel}: unexpected PCM format")
                with archive.open(base + ".pcm") as signal:
                    signal.seek(2 * 10 * FS)
                    channels[name] = np.frombuffer(signal.read(2 * 40 * FS), "<i2", 40 * FS)
    return channels


def pulses(signal, level, gap, *, interpolate=True):
    """合并单脉冲内多次过阈值 / Midpoint of outer crossings in sample units."""
    index = np.flatnonzero(signal >= level)
    if not index.size:
        return np.empty(0)
    split = np.diff(index) > gap
    start = index[np.r_[True, split]]
    end = index[np.r_[split, True]]
    inside = (start > 0) & (end + 1 < len(signal))
    start, end = start[inside], end[inside]
    if not interpolate:
        return (start + end) / 2

    def crossing(j):
        return j + (float(level) - signal[j]) / (signal[j + 1].astype(float) - signal[j])

    return (crossing(start - 1) + crossing(end)) / 2


def angles(opr, events, *, cubic=True):
    """Within-turn event angles [turn, blade] in degrees. Reject miscounts."""
    if len(opr) < 3 or np.any(np.diff(opr) <= 0) or np.any(np.diff(events) <= 0):
        raise ValueError("Need increasing OPR and event times")
    if not np.isfinite(opr).all() or not np.isfinite(events).all():
        raise ValueError("Nonfinite pulse time")
    edges = np.searchsorted(events, opr)
    bad = np.count_nonzero(np.diff(edges) != BLADES)
    if bad:
        raise ValueError(f"{bad} turns without exactly {BLADES} pulses")
    times = events[edges[0] : edges[-1]].reshape(-1, BLADES)
    turns = np.arange(len(opr))
    phase = PchipInterpolator(opr, turns)(times) if cubic else np.interp(times, opr, turns)
    return 360 * (phase - turns[:-1, None])


def pitch(theta):
    """角距，末叶回到首叶 / Close the 360° cycle at the first blade."""
    return np.diff(theta, axis=-1, append=theta[..., :1] + 360)


def register(reference, other):
    """Return lag k and RMS errors for all matches of j to (j+k) mod N."""
    reference, other = np.asarray(reference), np.asarray(other)
    if reference.ndim != 1 or reference.shape != other.shape or reference.size < 2:
        raise ValueError("Expected two equal-length pitch vectors")
    if not np.isfinite([reference, other]).all():
        raise ValueError("Nonfinite pitch")
    errors = np.array(
        [np.mean((reference - np.roll(other, -k)) ** 2) ** 0.5 for k in range(len(reference))]
    )
    if np.isclose(*np.partition(errors, 1)[:2]):
        raise ValueError("Ambiguous cyclic alignment")
    return errors.argmin(), errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    channels = read(download=parser.parse_args().download)
    opr = pulses(channels["OPR"], 2550, 4000)
    rpm = 60 * FS / np.diff(opr)
    print(f"OPR: {len(rpm)} complete turns, {rpm.min():.2f}–{rpm.max():.2f} rpm")
    # 高阈值反例 / Count missed passages before trying to index blades.
    high = pulses(channels["OS-T-H"], 2200, 100)
    counts = np.diff(np.searchsorted(high, opr))
    print("OS-T-H at 2200 counts, pulses per turn:", np.unique(counts, return_counts=True))
    split = len(rpm) // 2
    for level, sub_sample, cubic in [
        (700, False, False),
        (700, True, False),
        (700, True, True),
        (400, True, True),
        (1200, True, True),
    ]:
        print(f"level={level}, sub_sample={sub_sample}, cubic={cubic}")
        print("probe    ideal RMS   learned RMS   lag  offset   train RMS  next RMS (degrees)")
        for name in PROBES:
            events = pulses(channels[name], level, 100, interpolate=sub_sample)
            theta = angles(opr, events, cubic=cubic)
            train = theta[:split].mean(axis=0)
            test = pitch(theta[split:])
            if name == "OS-T-H":
                reference = train
            k, err = register(pitch(reference), pitch(train))
            phase = np.deg2rad(np.roll(train, -k) - reference)
            offset = np.angle(np.mean(np.exp(1j * phase)), deg=True) % 360
            ideal = np.mean((test - 360 / BLADES) ** 2) ** 0.5
            learned = np.mean((test - pitch(train)) ** 2) ** 0.5
            print(
                f"{name:7} {ideal:10.6f} {learned:12.6f} {k:4} {offset:8.3f} "
                f"{err[k]:10.5f} {np.partition(err, 1)[1]:10.5f}"
            )


if __name__ == "__main__":
    main()
