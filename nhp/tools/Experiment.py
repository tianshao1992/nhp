"""算例公共选项和可选计时 / Demo CLI and optional stage timings."""

from argparse import ArgumentParser
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from nhp.timing import Timings


@dataclass(frozen=True)
class Run:
    """交互时只显示图。Batch runs opt into exports and solver timing."""

    output: Path | None = None
    show: bool = True
    timer: Timings | None = None
    peaks_only: bool = False

    def path(self, name):
        return self.output / name if self.output is not None else None


def result_dir(script, backend=None):
    """与当前工作目录无关 / Keep results next to the demo and isolate derivative backends."""
    script = Path(script).resolve()
    root = script.parent / "results" / script.stem
    return root / backend if backend else root


def parse_demo(parser, script):
    """每个 demo 均可定向输出 / Explicit --output takes precedence over the demo default."""
    parser.add_argument("--output", type=Path, help="计算结果目录 / Output directory")
    args = parser.parse_args()
    if args.output is None:
        args.output = result_dir(script, args.derivatives)
        if hasattr(args, "integration"):
            args.output /= args.integration
    return args


def argument_parser(description, *, integration=None):
    """Only offer event integration for contact laws that implement it."""
    parser = ArgumentParser(description=description)
    parser.add_argument(
        "--derivatives",
        choices=("ad", "analytic"),
        default="ad",
        help="ad 自动微分 / PyTorch autograd, analytic 解析微分 / hand-derived",
    )
    if integration is not None:
        parser.add_argument(
            "--integration",
            choices=("aft", "event"),
            default=integration,
            help=f"aft 相位采样 / sampling, event 事件积分 / event integration (default {integration})",
        )
    parser.add_argument("--no-show", action="store_true", help="关闭交互窗口 / no GUI")
    parser.add_argument("--profile", action="store_true", help="输出各计算阶段耗时 / stage timings")
    return parser


@contextmanager
def profile(enabled):
    """一次扫参共用计时器 / Share one optional timer across all parameter values."""
    timer = Timings() if enabled else None
    yield timer
    if timer is not None:
        print(timer)
