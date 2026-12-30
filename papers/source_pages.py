"""为本机对照页提取指定页 / Optional local PDF pages, never included in the public reader."""

import argparse
import csv
import subprocess
from pathlib import Path

from .comparison import ROOT, STUDIES


def _render(folder, pdf, number):
    command = [
        "pdftoppm",
        "-singlefile",
        "-jpeg",
        "-scale-to",
        "1900",
        "-f",
        str(number),
        "-l",
        str(number),
        str(pdf),
    ]
    try:
        data = subprocess.check_output(command)
    except subprocess.CalledProcessError as exc:
        raise ValueError(
            f"Cannot render PDF page {number} for {folder} (Poppler exit {exc.returncode})"
        ) from exc
    if not data.startswith(b"\xff\xd8") or not data.endswith(b"\xff\xd9"):
        raise ValueError(f"Missing or incomplete PDF page {number} for {folder}")
    return data


def extract(folder, pdf):
    """Render the requested file pages locally. Page numbering starts at one.

    Finish rendering the small set of distinct pages before publishing any.
    A missing last page must not mix new images with an older local report.
    The individual filesystem writes are not a multi-file transaction.
    """
    paper = ROOT / folder
    with (paper / "comparison.csv").open(encoding="utf-8-sig", newline="") as stream:
        pages = {int(n) for row in csv.DictReader(stream) for n in row["page"].split()}
    if any(n < 1 for n in pages):
        raise ValueError(f"Expected positive PDF page numbers for {folder}")
    rendered = {n: _render(folder, pdf, n) for n in sorted(pages)}
    output = paper / "results/fem/source"
    output.mkdir(parents=True, exist_ok=True)
    for n, data in rendered.items():
        (output / f"{n}.jpg").write_bytes(data)
    return len(rendered)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", choices=[s.folder for s in STUDIES])
    parser.add_argument("pdf", type=Path)
    args = parser.parse_args()
    print(
        f"Rendered {extract(args.folder, args.pdf)} pages. Run python -m papers.fem --report --paper {args.folder}"
    )
