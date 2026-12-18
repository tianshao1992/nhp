"""为本机对照页提取指定页 / Optional local PDF pages, never included in the public reader."""

import argparse
import csv
import subprocess
from pathlib import Path

from .comparison import ROOT, STUDIES


def extract(folder, pdf):
    """Page numbers refer to the PDF file, starting at one. Requires Poppler."""
    paper = ROOT / folder
    with (paper / "comparison.csv").open(encoding="utf-8-sig", newline="") as stream:
        pages = {int(n) for row in csv.DictReader(stream) for n in row["page"].split()}
    output = paper / "results/fem/source"
    output.mkdir(parents=True, exist_ok=True)
    for number in sorted(pages):
        data = subprocess.check_output(
            [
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
        )
        if not data.startswith(b"\xff\xd8"):
            raise ValueError(f"Missing PDF page {number} for {folder}")
        (output / f"{number}.jpg").write_bytes(data)
    return len(pages)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", choices=[s.folder for s in STUDIES])
    parser.add_argument("pdf", type=Path)
    args = parser.parse_args()
    print(
        f"Rendered {extract(args.folder, args.pdf)} pages. Run python -m papers.fem --report --paper {args.folder}"
    )
