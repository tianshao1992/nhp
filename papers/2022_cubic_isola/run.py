"""Wang et al. (2022), §4.1. Compare Figs. 6–10 and the solution counts in Table 2."""

from argparse import ArgumentParser
from csv import DictReader
from math import tau
from pathlib import Path

import torch

from demo.cubic_isola import build
from demo.cubic_isola import run as solve
from nhp import CubicSearch
from nhp.tools.Results import write_csv

RESULTS = Path(__file__).resolve().parent / "results"
# 第 613 页给出两个多解区间 / Printed intervals, ordered by connected component.
INTERVALS = {"isola": (63.49, 73.88), "main": (77.90, 82.25)}


def compare_folds(rows):
    """Match the H=1 endpoints by branch before comparing frequencies in Hz."""
    comparison = []
    for branch, printed in INTERVALS.items():
        computed = sorted(
            float(r["Hz"]) for r in rows if int(r["H"]) == 1 and r["branch"] == branch
        )
        for paper, hz in zip(printed, computed, strict=True):
            comparison.append(
                dict(branch=branch, paper_Hz=paper, nhp_Hz=hz, difference_Hz=hz - paper)
            )
    return comparison


def run(derivatives="analytic"):
    """Recompute from the model, including all four truncations in Table 2."""
    solve(RESULTS, derivatives)
    with (RESULTS / "folds.csv").open(encoding="utf8", newline="") as stream:
        comparison = compare_folds(list(DictReader(stream)))
    write_csv(RESULTS / "comparison.csv", comparison)
    difference = max(abs(row["difference_Hz"]) for row in comparison)
    print(f"Fig. 6, max endpoint difference = {difference:.6g} Hz")

    counts = []
    for h in range(1, 5):
        roots = CubicSearch(build(h, derivatives)).roots(70 * tau)
        counts.append(dict(H=h, paper_roots=3, nhp_roots=len(roots)))
    write_csv(RESULTS / "table2.csv", counts)
    print("Table 2, roots at 70 Hz for H=1...4:", [row["nhp_roots"] for row in counts])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--derivatives", choices=("analytic", "ad"), default="analytic")
    torch.set_num_threads(1)
    run(parser.parse_args().derivatives)
