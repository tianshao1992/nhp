"""运行单个基础算例并导出数据 / Export one numbered notebook without a Jupyter kernel."""

from argparse import ArgumentParser
from math import isfinite
from pathlib import Path

from nhp.tools.Experiment import Run, argument_parser, profile
from nhp.tools.notebooks import cases, run_cells

HERE = Path(__file__).resolve().parent
INTEGRATION = {"05": "event", "09": "aft", "10": "aft", "11": "event", "12": "aft"}


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="number", required=True)
    books = cases(HERE)
    for number, (source, _) in books.items():
        common = argument_parser(source.stem, integration=INTEGRATION.get(number))
        cmd = commands.add_parser(number, parents=[common], add_help=False, help=source.stem)
        cmd.add_argument("--output", type=Path)
        if number in ("05", "11"):
            cmd.add_argument(
                "--harmonics",
                type=int,
                choices=range(1, 512 if number == "05" else 256),
                metavar="H",
            )
        if number == "05":
            cmd.add_argument("--stiffness", type=float, dest="stiffnesses", nargs="+")
        if number in ("06", "11"):
            cmd.add_argument("--peaks-only", action="store_true")
        if number == "06":
            cmd.add_argument("--max-stiffness", dest="k_stop", type=float)
        if number == "11":
            cmd.add_argument("--max-preload", type=float)
    args = parser.parse_args()
    source, name = books[args.number]
    settings = vars(args)
    if any(not isfinite(k) or k <= 0 for k in settings.get("stiffnesses") or []):
        parser.error("stiffness must be finite and positive")
    for field, lower in (("k_stop", 1), ("max_preload", 20)):
        value = settings.get(field)
        if value is not None and (not isfinite(value) or value < lower):
            parser.error(f"{field} must be finite and at least {lower}")

    output = args.output
    if output is None:
        output = HERE.parent / "results" / name / args.derivatives
        if "integration" in settings:
            output /= args.integration
    parameters = {
        key: value
        for key, value in settings.items()
        if value is not None and key not in {"number", "output", "profile", "no_show", "peaks_only"}
    }
    with profile(args.profile) as timer:
        run = Run(output, not args.no_show, timer, settings.get("peaks_only", False))
        run_cells(source, run=run, **parameters)


if __name__ == "__main__":
    main()
