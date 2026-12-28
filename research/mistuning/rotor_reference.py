"""Rotor 67 叶尖响应 / Read ANSYS TD-45 figures in memory and compare on their grids."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from urllib.request import Request, urlopen

import numpy as np

_URL = "https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_tec/graphics/"
# File indices differ from the figure numbers. Fail closed if the published raster changes.
_SHA = {
    21: "3eb64a303111606d2501b98de74d286c6a1d5ed006726a8cb506133d0c70b00d",
    22: "765b9297a1eafc626ea962c73664866e7c66f62f30a6f1c26e535716d645a41d",
    27: "2b911744750ab1a3197be3303fb7fbbd6a5d09fb6426005b8801adef3914a6c5",
    28: "f762c61d56780c64dbf8d5bc03f4f9ba83fa7898d786e71614b6a99e3b318c11",
}


@dataclass(frozen=True)
class Reference:
    """Amplitudes in m. The frame is zero-based, the reported peak sector is one-based."""

    frequency: np.ndarray
    envelope: np.ndarray
    blades: np.ndarray
    frame: int
    sector: int | None


def frequency(mistuned):
    """HARFRQ 线性步进 / NSUBST=50, exclude the lower endpoint."""
    start, step = (503.76, 1.0) if mistuned else (513.76, 0.5)
    return start + step * np.arange(1, 51)


def _image(index):
    url = _URL + f"gtec_mistuning_{index}.png"
    request = Request(url, headers={"User-Agent": "NHP/1.0 (+https://github.com/tianshao1992/nhp)"})
    with urlopen(request, timeout=60) as response:
        data = response.read(200_000)
    if sha256(data).hexdigest() != _SHA[index]:
        raise ValueError("TD-45 figure changed. Recheck axes and line geometry.")
    from PIL import Image

    return np.asarray(Image.open(BytesIO(data)).convert("RGB"))


def _envelope(rgb, mistuned, shift=0.0):
    """上包络 / Sample the centre of the top stroke. shift tests x-axis registration in pixels."""
    if mistuned:  # Fig. 45.27
        size, left, right, lo, hi = (409, 480), 61, 432, 496, 576
        bottom, top, offset = 353.5, 75.5, 0
    else:  # Fig. 45.19
        size, left, right, lo, hi = (338, 428), 56, 397, 512, 552
        bottom, top, offset = 292, 36, 10
    if rgb.shape != (*size, 3):
        raise ValueError("Unexpected frequency plot size")
    x = left + (frequency(mistuned) - lo) * (right - left) / (hi - lo)
    ink = np.ptp(rgb, axis=2) > 60
    columns = np.flatnonzero(ink.any(axis=0))
    if (
        len(columns) < 2
        or np.any(np.diff(columns) != 1)
        or np.max(abs(columns[[0, -1]] - x[[0, -1]])) > 2
    ):
        raise ValueError("Incomplete envelope or incorrect frequency grid")
    y = np.empty(columns.size)
    for j, col in enumerate(columns):
        rows = np.flatnonzero(ink[:, col])
        gaps = np.flatnonzero(np.diff(rows) > 1)
        end = rows[gaps[0]] if gaps.size else rows[-1]
        y[j] = (rows[0] + end) / 2
    return 1e-6 * (offset + 100 * (bottom - np.interp(x + shift, columns, y)) / (bottom - top))


def _bars(rgb, mistuned):
    """单频柱图 / Preserve blade order. The mistuned vertical axis begins at 15 µm."""
    if mistuned:  # Fig. 45.28
        size, left, pitch = (420, 480), 61.5, (438 - 61.5) / 24
        bottom, top, lo, hi = 361, 79, 15, 65
    else:  # Fig. 45.20
        size, left, pitch = (394, 479), 56, 16.5
        bottom, top, lo, hi = 343, 45.5, 0, 100
    if rgb.shape != (*size, 3):
        raise ValueError("Unexpected bar plot size")
    ink = np.ptp(rgb, axis=2) > 30
    y = np.empty(22)
    for j in range(22):
        x = round(left + j * pitch)
        # The vertical axis clips the first column. Read just inside its right half.
        window = slice(x - 2, x + 3) if j else slice(x + 2, x + 5)
        bar = ink[round(top) : bottom, window]
        if not bar.any(axis=0).all():
            raise ValueError(f"Missing bar for sector {j + 1}")
        # A one-pixel dark outline precedes the coloured fill.
        y[j] = round(top) + np.median(np.argmax(bar, axis=0)) - 1
    return 1e-6 * (lo + (hi - lo) * (bottom - y) / (bottom - top))


def read(mistuned):
    """Two online figures. Tuned excludes feedback, mistuned includes it."""
    curve, bars, frame, sector = (27, 28, 18, 10) if mistuned else (21, 22, 17, None)
    return Reference(
        frequency(mistuned),
        _envelope(_image(curve), mistuned),
        _bars(_image(bars), mistuned),
        frame,
        sector,
    )


def compare(ref, freq, tip):
    """Compare UZ [m] on the original frequency × blade grid, without fitting or relabelling."""
    freq, tip = np.asarray(freq), np.asarray(tip)
    if freq.shape != (50,) or not np.allclose(freq, ref.frequency, atol=1e-8, rtol=0):
        raise ValueError("Use all 50 original frequencies in Hz and in the original order")
    if tip.shape != (50, 22) or not np.isfinite(tip).all():
        raise ValueError("Expected finite UZ [m] with shape (50, 22)")
    amplitude = np.abs(tip)
    envelope, blades = amplitude.max(axis=1), amplitude[ref.frame]
    i, b = np.unravel_index(amplitude.argmax(), amplitude.shape)
    norm = np.linalg.norm
    return {
        "envelope_l2": float(norm(envelope - ref.envelope) / norm(ref.envelope)),
        "blades_l2": float(norm(blades - ref.blades) / norm(ref.blades)),
        "peak_error": float(envelope[i] / ref.envelope.max() - 1),
        "peak_shift_hz": float(freq[i] - freq[ref.envelope.argmax()]),
        "peak_sector": int(b + 1),
        "frame_error": float(blades.max() / ref.blades.max() - 1),
        "frame_sector": int(blades.argmax() + 1),
        "worst_frame_sector": int(abs(blades - ref.blades).argmax() + 1),
    }


if __name__ == "__main__":
    for case in (False, True):
        result = read(case)
        print("Mistuned with feedback" if case else "Tuned without feedback")
        print(
            "Band maximum [Hz, µm, sector]",
            result.frequency[result.envelope.argmax()],
            1e6 * result.envelope.max(),
            result.sector,
        )
        print("Frame [Hz]", result.frequency[result.frame])
        print("Envelope at frame [µm]", 1e6 * result.envelope[result.frame])
        print("Blade amplitudes [µm]", np.round(1e6 * result.blades, 2))
