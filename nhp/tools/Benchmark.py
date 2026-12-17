"""Run the original demos under both derivative backends and audit their outputs."""

import csv
import json
import os
import runpy
import subprocess
import sys
import traceback
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime
from functools import wraps
from html import escape
from inspect import signature
from math import sqrt
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from weakref import WeakKeyDictionary

import numpy as np

from nhp.models.rotor import ROTOR_MODEL
from nhp.timing import Timings

from .Results import write_csv

PROJECT = Path(__file__).resolve().parents[2]
if not (PROJECT / "demo").is_dir():
    PROJECT = Path.cwd()
DEMOS = tuple(sorted(p.stem for p in (PROJECT / "demo").glob("[0-9]*.py")))
BACKENDS = ("ad", "analytic")


def _json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _number(value):
    return float(value.detach().item() if hasattr(value, "detach") else value)


def _settings(force):
    settings = {"DOF": np.atleast_1d(force.DOF).tolist()}
    for name in ("integration", "k", "g", "miu", "kx", "ky", "n0", "mu", "a0", "phase"):
        if hasattr(force, name):
            value = getattr(force, name)
            settings[name] = value.detach().cpu().tolist() if hasattr(value, "detach") else value
    return json.dumps(settings, sort_keys=True, default=str)


class _Run:
    def __init__(self, name, mode):
        self.name, self.mode = name, mode
        self.timing = Timings()
        self.figures = []
        self.rows, self.coefficients = [], []
        self.solvers = WeakKeyDictionary()
        self.solver_count = 0

    def _append(self, solver, kind, omega, parameter, info, elapsed, coefficients=None):
        if solver not in self.solvers:
            self.solver_count += 1
            self.solvers[solver] = self.solver_count
        array_index = ""
        if coefficients is not None:
            array_index = len(self.coefficients)
            self.coefficients.append(coefficients.detach().cpu().numpy().reshape(-1).copy())
        self.rows.append(
            dict(
                solver=self.solvers[solver],
                kind=kind,
                omega=omega,
                parameter=parameter,
                coefficient_row=array_index,
                accepted=info.converged,
                iterations=info.iterations,
                attempts=info.attempts,
                residual_inf=info.residual_norm,
                scaled_residual=info.scaled_residual,
                constraint_error=info.constraint_error,
                seconds=elapsed,
                message=info.message,
                settings=_settings(solver.balance.fn),
            )
        )

    def _track_solver(self, method, action, continuation, error_type):
        inputs = signature(method)
        kind = ("arc_" if continuation else "newton_") + action

        @wraps(method)
        def solve(solver, *args, **kwargs):
            start = perf_counter()
            try:
                result = method(solver, *args, **kwargs)
            except error_type as error:
                elapsed = perf_counter() - start
                self._append(solver, kind, "", "", error.info, elapsed)
                raise
            elapsed = perf_counter() - start
            values = inputs.bind(solver, *args, **kwargs).arguments
            if action == "frequency":
                omega, q = result if continuation else (values["w"], result)
                parameter = None
            elif action == "parameter":
                parameter, q = result
                omega = values["w0"]
            elif continuation:
                parameter, omega, q = result
            else:
                omega, q = result
                parameter = values["p"]
            self._append(
                solver,
                kind,
                _number(omega),
                _number(parameter) if parameter is not None else "",
                solver.last_info,
                elapsed,
                q,
            )
            return result

        return solve

    def _instrument(self, stack):
        from nhp import solver as Solver
        from nhp.forces.projection import HarmonicProjection

        from . import Display

        base_init = HarmonicProjection.__init__

        @wraps(base_init)
        def use_timer(projection, *args, **kwargs):
            kwargs["timing_hook"] = self.timing
            base_init(projection, *args, **kwargs)

        def capture(draw):
            @wraps(draw)
            def wrapped(*args, **kwargs):
                figure = draw(*args, **kwargs)
                self.figures.append(figure)
                return figure

            return wrapped

        stack.enter_context(patch.object(HarmonicProjection, "__init__", use_timer))
        stack.enter_context(patch.object(Display.plt, "show", lambda **_: None))
        for name in ("plot_panels", "plot_convergence", "plot_resonance"):
            stack.enter_context(patch.object(Display, name, capture(getattr(Display, name))))
        for cls, continuation in ((Solver.NewtonSolver, False), (Solver.ArcLengthSolver, True)):
            methods = [("solve_w_X", "frequency"), ("solve_w_p_X", "peak")]
            if continuation:
                methods.append(("solve_p_X", "parameter"))
            for method, action in methods:
                tracked = self._track_solver(
                    getattr(cls, method), action, continuation, Solver.SolverError
                )
                stack.enter_context(patch.object(cls, method, tracked))

    def _finish_figures(self, folder):
        from . import Display

        folder.mkdir(exist_ok=True)
        panels = []
        for index, fig in enumerate(self.figures, 1):
            fig.savefig(folder / f"{index:02}.png", dpi=135)
            panels.append(
                [
                    dict(
                        title=ax.get_title(),
                        xlabel=ax.get_xlabel(),
                        ylabel=ax.get_ylabel(),
                        xscale=ax.get_xscale(),
                        yscale=ax.get_yscale(),
                        curves=[
                            dict(
                                label=line.get_label(),
                                x=line.get_xdata(orig=False).tolist(),
                                y=line.get_ydata(orig=False).tolist(),
                                marker=line.get_marker(),
                            )
                            for line in ax.lines
                        ],
                    )
                    for ax in fig.axes
                ]
            )
            Display.plt.close(fig)
        return panels

    def _unfinished(self):
        if self.name.endswith("_1d_r"):
            return []
        terminal = {}
        for row in self.rows:
            if row["accepted"] and row["kind"].startswith("arc_"):
                terminal[row["solver"]] = row
        unfinished = []
        for row in terminal.values():
            if row["kind"] in ("arc_peak", "arc_parameter"):
                reached = row["parameter"] >= 2000
            elif self.name == "1_rub_2d":
                reached = row["omega"] >= 1.5 * sqrt(60000 / 2)
            else:
                lower = 10 if self.name == "1_cubic_2d" else 0.5
                reached = row["omega"] <= lower or (
                    self.name == "1_rub_40d" and row["omega"] >= 1000
                )
            if not reached:
                unfinished.append(row["solver"])
        return unfinished

    def execute(self, model):
        folder = Path.cwd()
        # Isolate each worker even when several backends run concurrently.
        (folder / "results").mkdir(exist_ok=True)
        sys.argv = [self.name, "--derivatives", self.mode, "--output", str(folder / "results")]
        if self.name == "1_rub_40d":
            sys.argv.extend(("--model", str(model)))

        problem = ""
        with ExitStack() as stack:
            self._instrument(stack)
            started = perf_counter()
            try:
                runpy.run_module(f"demo.{self.name}", run_name="__main__")
            except Exception as error:
                traceback.print_exc()
                problem = f"{type(error).__name__}: {error}"
            duration = perf_counter() - started

        write_csv(folder / "solves.csv", self.rows)
        if self.coefficients:
            np.savez_compressed(folder / "coefficients.npz", X=np.stack(self.coefficients))
        stages = [
            dict(stage=stage, calls=n, total_seconds=total, max_seconds=longest)
            for stage, (n, total, longest) in sorted(self.timing.summary().items())
        ]
        write_csv(folder / "stages.csv", stages)
        _json(folder / "curves.json", self._finish_figures(folder / "figures"))
        accepted = [row for row in self.rows if row["accepted"]]
        failed = [row for row in self.rows if not row["accepted"]]
        unfinished = self._unfinished()
        if problem:
            status, reason = "error", problem
        elif failed:
            status, reason = "partial", failed[0]["message"]
        elif unfinished:
            status, reason = "partial", f"Configured endpoint not reached by solvers {unfinished}"
        elif accepted and self.figures:
            status, reason = "complete", ""
        else:
            status, reason = "partial", "No accepted solutions or response figures"
        return dict(
            demo=self.name,
            backend=self.mode,
            status=status,
            reason=reason,
            accepted=len(accepted),
            failed=len(failed),
            figures=len(self.figures),
            max_residual=max((row["residual_inf"] for row in accepted), default=None),
            solver_seconds=sum(row["seconds"] for row in self.rows),
            demo_seconds=duration,
        )


def _run_pair(root, demo, model):
    rows = []
    for backend in BACKENDS:
        folder = root / demo / backend
        summary = folder / "summary.json"
        if summary.is_file():
            previous = json.loads(summary.read_text(encoding="utf-8"))
            if previous["status"] != "blocked":
                rows.append(previous)
                continue
        folder.mkdir(parents=True, exist_ok=True)
        if demo == "1_rub_40d" and not model.is_file():
            result = dict(
                demo=demo,
                backend=backend,
                status="blocked",
                reason=f"Missing original model: {model}",
                accepted=0,
                failed=0,
                figures=0,
                max_residual=None,
                solver_seconds=None,
                demo_seconds=None,
            )
            _json(summary, result)
        else:
            print(f"Running {demo} [{backend}]", flush=True)
            env = dict(
                os.environ,
                MPLBACKEND="Agg",
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                PYTHONUTF8="1",
            )
            env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(PROJECT), env.get("PYTHONPATH"))))
            with (folder / "run.log").open("w", encoding="utf-8") as log:
                completed = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        "-m",
                        "nhp.tools.Benchmark",
                        "--worker",
                        demo,
                        backend,
                        "--model",
                        str(model),
                    ],
                    cwd=folder,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            if not summary.is_file():
                result = dict(
                    demo=demo,
                    backend=backend,
                    status="error",
                    reason=f"Worker exit {completed.returncode}. See run.log.",
                    accepted=0,
                    failed=0,
                    figures=0,
                    max_residual=None,
                    solver_seconds=None,
                    demo_seconds=None,
                )
                _json(summary, result)
        result = json.loads(summary.read_text(encoding="utf-8"))
        rows.append(result)
        print(f"{demo} [{backend}] {result['status']}  accepted={result['accepted']}", flush=True)
    return rows


def _comparison(root, demos):
    from . import Display

    rows, series = [], []
    for demo in demos:
        paths = [root / demo / mode / "curves.json" for mode in BACKENDS]
        if not all(path.is_file() for path in paths):
            continue
        histories = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
        for f, figures in enumerate(zip(*histories), 1):
            panels = []
            for a, (automatic, analytic) in enumerate(zip(*figures), 1):
                curves, markers = [], []
                for backend, data in zip(BACKENDS, (automatic, analytic)):
                    for index, line in enumerate(data["curves"], 1):
                        if not len(line["x"]):
                            continue
                        label = line["label"]
                        label = f"Curve {index}" if not label or label.startswith("_") else label
                        curves.append((line["x"], line["y"], label, backend))
                        markers.append(line["marker"])
                if curves:
                    panels.append((automatic, curves, markers))
                    rows.append(
                        dict(
                            demo=demo,
                            figure=f,
                            panel=a,
                            quantity=automatic["ylabel"],
                            ad_points=sum(len(line["x"]) for line in automatic["curves"]),
                            analytic_points=sum(len(line["x"]) for line in analytic["curves"]),
                        )
                    )
                    for left, right in zip(automatic["curves"], analytic["curves"]):
                        if left["label"] != right["label"] or not left["x"] or not right["x"]:
                            continue
                        x_ad, x_hand = np.array(left["x"]), np.array(right["x"])
                        y_ad, y_hand = np.array(left["y"]), np.array(right["y"])
                        same = x_ad.shape == x_hand.shape and np.allclose(
                            x_ad, x_hand, rtol=1e-10, atol=1e-12
                        )
                        series.append(
                            dict(
                                demo=demo,
                                figure=f,
                                panel=a,
                                label=left["label"],
                                quantity=automatic["ylabel"],
                                ad_points=x_ad.size,
                                analytic_points=x_hand.size,
                                matched_x_grid=same,
                                ad_final_x=x_ad[-1],
                                analytic_final_x=x_hand[-1],
                                ad_max_abs_y=np.abs(y_ad).max(),
                                analytic_max_abs_y=np.abs(y_hand).max(),
                                max_abs_y_difference=np.abs(y_ad - y_hand).max() if same else "",
                            )
                        )
            if panels:
                Display.plot_backend_overlay(panels, path=root / demo / f"comparison_{f:02}.png")
    write_csv(root / "curve_coverage.csv", rows)
    write_csv(root / "curve_comparison.csv", series)


def _case_summary(root, results):
    cases = []
    for result in results:
        path = root / result["demo"] / result["backend"] / "solves.csv"
        if not path.is_file():
            continue
        groups = {}
        with path.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                groups.setdefault((row["solver"], row["kind"]), []).append(row)
        for (solver, kind), states in groups.items():
            accepted = [state for state in states if state["accepted"] == "True"]
            first, last = (accepted[0], accepted[-1]) if accepted else ({}, {})
            cases.append(
                dict(
                    demo=result["demo"],
                    backend=result["backend"],
                    solver=solver,
                    kind=kind,
                    accepted=len(accepted),
                    failed=len(states) - len(accepted),
                    initial_omega=first.get("omega", ""),
                    final_omega=last.get("omega", ""),
                    initial_parameter=first.get("parameter", ""),
                    final_parameter=last.get("parameter", ""),
                    max_residual=max((float(row["residual_inf"]) for row in accepted), default=""),
                    solver_seconds=sum(float(row["seconds"]) for row in states),
                    settings=first.get("settings", ""),
                    final_message=states[-1]["message"],
                )
            )
    write_csv(root / "cases.csv", cases)


def _timing_summary(root, results):
    runs = {(row["demo"], row["backend"]): row for row in results}
    rows = []
    for demo in dict.fromkeys(row["demo"] for row in results):
        ad, analytic = (runs[demo, backend] for backend in BACKENDS)
        complete = ad["status"] == analytic["status"] == "complete"
        times = ad["solver_seconds"], analytic["solver_seconds"]
        rows.append(
            dict(
                demo=demo,
                ad_status=ad["status"],
                analytic_status=analytic["status"],
                ad_points=ad["accepted"],
                analytic_points=analytic["accepted"],
                ad_solver_seconds=times[0],
                analytic_solver_seconds=times[1],
                ad_over_analytic=times[0] / times[1] if complete and times[1] else "",
                ad_demo_seconds=ad["demo_seconds"],
                analytic_demo_seconds=analytic["demo_seconds"],
            )
        )
    write_csv(root / "timing_comparison.csv", rows)


def _report(root, rows):
    from . import Display

    def display(value):
        return "—" if value is None else f"{value:.4g}"

    write_csv(root / "summary.csv", rows)
    _case_summary(root, rows)
    _timing_summary(root, rows)
    Display.plot_backend_times(rows, path=root / "timing.png")
    files = (
        ("Summary CSV", "summary.csv"),
        ("Per-case CSV", "cases.csv"),
        ("Timing comparisons CSV", "timing_comparison.csv"),
        ("Curve coverage CSV", "curve_coverage.csv"),
        ("Curve comparisons CSV", "curve_comparison.csv"),
    )
    tables = [f'<a href="{name}">{label}</a>' for label, name in files if (root / name).is_file()]
    output = [
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>nhp · 自动微分与解析微分算例对照</title>",
        "<style>body{font:16px system-ui;max-width:1250px;margin:2rem auto;padding:0 1rem;color:#172439}"
        "table{display:block;overflow:auto;border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #dfe5ed;padding:.6rem;text-align:left}"
        "img{max-width:100%}p{line-height:1.5}a{color:#175ea3}</style>",
        "<h1>nhp · 自动微分与解析微分算例对照</h1>",
        (
            '<p><a href="guide.html">算法与图文教程</a></p>'
            if (root / "guide.html").is_file()
            else ""
        ),
        "<p>两种后端以相同设置独立运行，单个求解进程使用一个计算线程。求解耗时为 Newton 与弧长调用的累计墙钟时间。"
        "算例耗时还含日志与原有绘图和输出。两个后端可接受不同的弧长步，叠图保留各自的点序。"
        "启用并行执行时，墙钟时间包含系统资源竞争。Incomplete curves and timings are shown for diagnosis.</p>",
        "<p>" + " · ".join(tables) + "</p>",
        '<img src="timing.png" alt="每个算例的求解耗时对照">',
        "<table><thead><tr><th>Demo</th><th>Backend</th><th>Status</th><th>Accepted</th>"
        "<th>Max residual</th><th>Solver (s)</th><th>Outputs</th></tr></thead><tbody>",
    ]
    for row in rows:
        demo, backend = row["demo"], row["backend"]
        base = f"{demo}/{backend}"
        files = (
            ("stage times", "stages.csv"),
            ("solves", "solves.csv"),
            ("coefficients", "coefficients.npz"),
            ("curves", "curves.json"),
            ("log", "run.log"),
        )
        links = [
            f'<a href="{base}/{file}">{label}</a>'
            for label, file in files
            if (root / base / file).is_file()
        ]
        links += [
            f'<a href="{base}/figures/{i:02}.png">figure {i}</a>'
            for i in range(1, row["figures"] + 1)
        ]
        if (root / base / "results").is_dir():
            links.append(f'<a href="{base}/results/">native outputs</a>')
        if backend == "ad":
            links += [
                f'<a href="{demo}/{path.name}">overlay {i}</a>'
                for i, path in enumerate(sorted((root / demo).glob("comparison_*.png")), 1)
            ]
        note = f"{row['status']} {row['reason']}".strip()
        output.append(
            f"<tr><td>{demo}</td><td>{backend}</td><td>{escape(note)}</td>"
            f"<td>{row['accepted']}</td><td>{display(row['max_residual'])}</td>"
            f"<td>{display(row['solver_seconds'])}</td><td>{' · '.join(links)}</td></tr>"
        )
    output.append("</tbody></table>")
    if (root / "guide.html").is_file():
        output.append('<p><a href="guide.html">数值计算教程与实验 / Numerical experiments</a></p>')
    if (root / "blade/full_check.csv").is_file():
        output.append(
            "<h2>叶片环 · 8 档预载独立复算</h2>"
            "<p>按预载并行求解的完整频响单独核对，耗时未并入上表。"
            '<a href="blade/full_check.csv">逐档比较频率和 Fourier 系数</a></p>'
        )
        if (root / "blade/comparison.png").is_file():
            output.append('<img src="blade/comparison.png" alt="两种微分的第一叶片基频响应">')
    if (root / "audit.md").is_file():
        output.append('<p><a href="audit.md">逐例核对说明 / Numerical audit</a></p>')
    history = "1_rub_40d/history_check"
    if (root / history / "track_summary.csv").is_file():
        output.append(
            "<h2>40 自由度历史轨道抽查</h2>"
            "<p>用保存的 Fourier 系数核对碰摩力及切线。矩阵文件用于完整求解，历史轨道校对的耗时不计入求解时间图。 "
            f'<a href="{history}/track_summary.csv">逐轨汇总</a> · '
            f'<a href="{history}/sample_details.csv">逐点明细</a></p>'
        )
    output.append("</html>")
    (root / "index.html").write_text("\n".join(output), encoding="utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--demo", nargs="+", choices=DEMOS, default=DEMOS)
    parser.add_argument("--model", type=Path, default=PROJECT / ROTOR_MODEL.name)
    parser.add_argument(
        "--jobs", type=int, default=1, help="number of independent demo pairs to run concurrently"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT / "demo" / "results" / f"backend_comparison_{datetime.now():%Y%m%d_%H%M%S}",
    )
    parser.add_argument("--worker", nargs=2, metavar=("DEMO", "BACKEND"), help="internal worker")
    args = parser.parse_args()
    model = args.model.resolve()
    if args.worker:
        demo, backend = args.worker
        if demo not in DEMOS or backend not in BACKENDS:
            parser.error("invalid worker demo or derivative backend")
        _json(Path("summary.json"), _Run(demo, backend).execute(model))
        return
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        pairs = pool.map(lambda demo: _run_pair(root, demo, model), dict.fromkeys(args.demo))
        rows = [row for pair in pairs for row in pair]
    _comparison(root, args.demo)
    _report(root, rows)
    print(root / "index.html")


if __name__ == "__main__":
    main()
