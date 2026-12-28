"""13 叶涡轮增压器的实测失谐 / Kučera's wheel, doi:10.5281/zenodo.22768030 (CC BY 4.0)."""

import argparse
import csv
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from scipy.signal import find_peaks

DATA = Path(__file__).resolve().parent / "results" / "wheel"
TABLES = ("Data_figure17_strojni.csv", "Data_figure18_rucni.csv")
RAW = tuple(f"Fig16_Data_{j:02}.zip" for j in range(1, 14))
DIGEST = dict(
    zip(
        TABLES + RAW,
        (
            "0b401ce6ef07d968ed5c85fecfe2654c78d9e286abe99f5ce57abf7e50ec4e05",
            "fa17bb98547a28594e629dd393b810c15066c83c66a06302f876c091322e107f",
            "a905f44d083d39c17532dfca420399f57deba01ac17057eb23f9c577ae567aee",
            "91b6f261672b7a3faf57b88913b3aecb0337a91c47446faee45b3813b0349308",
            "7809b5c381df1b5c6fcb6cc88baac1f02aeb7f3cc4fc2a840674076670bb3519",
            "a827bdf11b9c09b2116695c1553dd8893d5d19676cf43f51ec3aa1577ac4d281",
            "2ddec44e7f81637cd76b45f895597f0f0d9e6c06bc3d1553c8a0e7eccbb55c08",
            "867f5ba2ee93423efffa1027344446de3e533192e1830b627860f39688e08c26",
            "2e2a6a1fb21e31ab15e8249089195a4a1c028abc848b70f92770afd8787235e1",
            "2e87d07422eabbd36df03e59e6cb18a049937e0c5decbebc43804ae009ee7c3f",
            "37148459baa3ad5571c9580e1dd782d4a41a4909cd5f985bc80916049b779ab4",
            "ffd55bec43e9676b1528937dffc892c50cd015247dd2c632acecc1c74a1d734a",
            "8abf76de0f6ecd2f9ab5ea1c0fa18cd5226fb7835916954ee968b31a0e00bf21",
            "d4d3ab014b6a203dc0e33017c9fc361148d27796c7979b77e464df6455a5aeae",
            "88c08bae4ca4fabc8f66a41d9f84f5a3312fec98122b90f10f3519ebb5c34d4b",
        ),
        strict=True,
    )
)
# 论文表 1 的单叶有限元频率 / Used only to define independent peak-search bands.
FE_HZ = np.array([4075.7, 7020.7, 8556.3, 10664.0, 11831.0, 14548.0, 16108.0])


def _check(name, content):
    if sha256(content).hexdigest() != DIGEST[name]:
        raise ValueError(f"{name}: unexpected SHA-256, check the Zenodo version")
    return content


def download(folder=DATA, *, raw=False):
    """Explicit downloads only. Never overwrite an existing or mismatched file."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in TABLES + (RAW if raw else ()):
        path = folder / name
        if path.exists():
            _check(name, path.read_bytes())
            continue
        url = f"https://zenodo.org/api/records/22768030/files/{name}/content"
        with urlopen(url, timeout=90) as response:
            data = _check(name, response.read(10_000_000))
        with path.open("xb") as out:
            out.write(data)


def _table(content):
    rows = csv.reader(content.decode("utf-8-sig").splitlines(), delimiter=";")
    blades = [r for r in rows if len(r) > 1 and r[1].startswith("Blade ")]
    if [r[1] for r in blades] != [f"Blade {j}" for j in range(1, 14)]:
        raise ValueError("Expected blades 1–13 in order")
    freq = np.array([r[2:9] for r in blades], float)
    if (
        freq.shape != (13, 7)
        or not np.isfinite(freq).all()
        or np.any(freq <= 0)
        or np.any(np.diff(freq, axis=1) <= 0)
    ):
        raise ValueError("Expected seven positive, increasing frequencies per blade")
    return freq


def read(folder=DATA):
    """Machine and manual frequencies [Hz], each (13 blades, 7 modes), in file order."""
    machine, manual = (_table(_check(f, (Path(folder) / f).read_bytes())) for f in TABLES)
    return machine, manual


def _channels(path):
    """LabVIEW 小数逗号。Read just one zipped member in memory, no extraction."""
    with ZipFile(BytesIO(_check(path.name, path.read_bytes()))) as z:
        with z.open(path.name[6:-4] + ".lvm") as stream:
            header = [stream.readline().strip() for _ in range(24)]
            if header[18] != b"Y_Unit_Label\tVolts\tNewtons":
                raise ValueError("Expected laser [V] and hammer [N]")
            dt = np.array(header[21].replace(b",", b".").split()[1:], float)
            if not np.array_equal(dt, [1 / 51200] * 2):
                raise ValueError("Unexpected sample interval")
            data = np.fromstring(stream.read().replace(b",", b".").decode("ascii"), sep=" ")
    t, laser, hammer = data.reshape(1024000, 3).T
    if not np.isfinite(data).all() or np.max(abs(t - np.arange(len(t)) * dt[0])) > 5.1e-7:
        raise ValueError("Unexpected LabVIEW time axis or missing sample")
    return laser, hammer


def peaks(laser, hammer, *, tail=0.01):
    """First five complete 0.2 s impacts. Report dominant bins, not mode identities."""
    n, before = 10240, 100
    if not 0 < tail <= 1 or laser.shape != hammer.shape or laser.ndim != 1 or len(laser) < n:
        raise ValueError("Expected matching signals and an exponential tail in (0, 1]")
    hits, _ = find_peaks(hammer, height=max(1.0, 0.1 * hammer.max()), distance=n)
    hits = hits[(hits >= before) & (hits + n - before <= len(hammer))][:5]
    if len(hits) < 5:
        raise ValueError("Need five isolated impact windows")
    indices = hits[:, None] - before + np.arange(n)
    window = np.geomspace(1.0, tail, n)
    force = np.fft.rfft(hammer[indices] * window)
    response = np.fft.rfft(laser[indices] * window)
    if not np.isfinite(response).all() or not np.all(abs(force) > 0):
        raise ValueError("Nonfinite response or missing excitation")
    gain = abs(response / force).mean(axis=0)
    hz = np.fft.rfftfreq(n, 1 / 51200)
    # 固定 ±8% 先验带宽，相邻频带以 FE 中点分开。No measured peaks used.
    edges = np.r_[0, (FE_HZ[1:] + FE_HZ[:-1]) / 2, 18000]
    result = []
    for ref, left, right in zip(FE_HZ, edges[:-1], edges[1:], strict=True):
        mask = (hz >= max(ref * 0.92, left)) & (hz < min(ref * 1.08, right))
        result.append(hz[mask][gain[mask].argmax()])
    return np.array(result)


def replay(folder=DATA):
    """Compare a rectangular and a 1% exponential window with identical impacts."""
    rows = []
    for name in RAW:
        laser, hammer = _channels(Path(folder) / name)
        rows.append([peaks(laser, hammer, tail=t) for t in (1.0, 0.01)])
    return np.array(rows).transpose(1, 0, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DATA)
    parser.add_argument("--download", action="store_true")
    parser.add_argument(
        "--raw", action="store_true", help="Reprocess 13 manual impact records (~110 MB)"
    )
    args = parser.parse_args()
    if args.download:
        download(args.folder, raw=args.raw)
    machine, manual = read(args.folder)
    np.set_printoptions(precision=3, suppress=True)
    for label, f in (("machine", machine), ("manual", manual)):
        print(label, "mean [Hz]", f.mean(0))
        print(label, "population deviation [Hz]", f.std(0))
        print(label, "scatter [%]", 100 * f.std(0) / f.mean(0))
        print(label, "blade deviations [%]", 100 * (f / f.mean(0) - 1), sep="\n")
    print("mean |difference| [Hz]", abs(machine - manual).mean(0))
    print("max |difference| [Hz]", abs(machine - manual).max(0))
    if args.raw:
        for label, f in zip(("rectangular", "exponential"), replay(args.folder), strict=True):
            print(label, "peaks [Hz]", f, sep="\n")
            print("within one bin", (abs(f - manual) <= 5).sum(0))
            print("mean |difference| [Hz]", abs(f - manual).mean(0))
            print("max |difference| [Hz]", abs(f - manual).max(0))
            print("50 kHz labels: mean |difference| [Hz]", abs(f * 50 / 51.2 - manual).mean(0))


if __name__ == "__main__":
    main()
