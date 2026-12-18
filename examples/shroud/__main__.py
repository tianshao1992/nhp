"""八叶盘叶冠摩擦 / Recompute the studies and assemble a self-contained figure reader."""

import argparse
import os
from importlib import import_module
from time import perf_counter

from .report import STUDIES, build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download", action="store_true", help="Fetch the verified H8 mesh if absent"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--report", action="store_true", help="Read existing figures and CSV only")
    group.add_argument("--paper", choices=[s.folder for s in STUDIES], help="Run one study only")
    args = parser.parse_args()
    if not args.report:
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[key] = "1"
        os.environ["MPLBACKEND"] = "Agg"
        from nhp.models.ndcsi4 import simple

        from .geometry import MESH

        try:
            simple(MESH.parent, download=args.download)
        except FileNotFoundError as error:
            parser.error(f"{error}. Run with --download to obtain the mesh.")
        runs = dict.fromkeys(s.module for s in STUDIES if not args.paper or args.paper == s.folder)
        for i, module in enumerate(runs, 1):
            print(f"[{i}/{len(runs)}] {module}", flush=True)
            start = perf_counter()
            import_module(module).main()
            print(f"    {perf_counter() - start:.1f} s", flush=True)
    if not args.paper:
        try:
            build()
        except FileNotFoundError as error:
            parser.error(f"{error}. Run python -m examples.shroud to generate all results.")


if __name__ == "__main__":
    main()
