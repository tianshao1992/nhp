"""标准算例的解析微分与自动微分 / Compare derivatives at matched HB states."""

from argparse import ArgumentParser
from math import sqrt
from pathlib import Path

import torch

from nhp import HarmonicLoad, Model, UnbalanceLoad
from nhp.forces import Cubic, Friction, Gap, Rub
from nhp.tools.DerivativeCheck import compare
from nhp.tools.Display import plot_derivatives
from nhp.tools.Experiment import result_dir
from nhp.tools.Results import write_csv


def cases():
    """名称、模型、外载、力律、频率、谐波阶数、采样数 / Same physical inputs for both backends."""
    model = Model(K=40, C=0.1 * sqrt(40), M=1)
    fl = HarmonicLoad((0,), sine=100)
    yield "Cubic", model, fl, Cubic((0,), k=10), 11, 7, 2048

    model = Model(K=40, C=0.4, M=1)
    for k, w in [(10, 6.5), (100_000_000, 5.5)]:
        gap = Gap((0,), g=10, k=k, integration="event")
        yield f"Gap {k:g}", model, fl, gap, w, 4, 1024
    for name, amplitude, w in [("Stick-slip", 0, 8), ("Separation", 400, 6)]:
        fn = Friction((0,), kx=30, ky=0, n0=300, mu=0.3, a0=amplitude, integration="event")
        yield name, model, fl, fn, w, 4, 1024

    model = Model(K=[[40, 0], [0, 80]], C=[[0.4, 0], [0, 0.4]], M=[[1, 0], [0, 1]])
    fl = HarmonicLoad((0, 1), sine=100)
    fn = Friction((0, 1), kx=30, ky=40, n0=300, mu=0.3, integration="event")
    yield "Friction 2D", model, fl, fn, 11, 6, 512

    model = Model(K=[[6e4, 0], [0, 6e4]], C=[[80, 0], [0, 80]], M=[[2, 0], [0, 2]])
    fl = UnbalanceLoad((0, 1), cosine=(8e-5, 0), sine=(0, 8e-5))
    yield "Rub 2D", model, fl, Rub((0, 1), g=1e-4, k=8e4, miu=0.7), 180, 6, 4096


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=11)
    parser.add_argument("--output", type=Path, default=result_dir(__file__))
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")

    torch.set_num_threads(1)
    rows, timings = [], []
    for case in cases():
        row, samples = compare(*case, repeat=args.repeat)
        rows.append(row)
        timings.extend(samples)
        print(
            f"{row['case']:14} ΔJ={row['rel_J']:.2e}  "
            f"AD/analytic  F+J {row['speedup_J']:.2f}x  Newton {row['speedup_solve']:.2f}x",
            flush=True,
        )

    write_csv(args.output / "summary.csv", rows)
    write_csv(args.output / "timings.csv", timings)
    plot_derivatives(rows, path=args.output / "comparison.png", show=not args.no_show)


if __name__ == "__main__":
    main()
