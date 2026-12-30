"""Build the teaching figure and Python symbol index. Run from the repository root."""

import ast
import json
from pathlib import Path

import numpy as np
import torch

from demo.workflow import build
from nhp import FrequencySweep

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def diagram(k):
    """Only the two coordinates of the plotted curve, rounded for display."""
    problem = build().with_parameters(k=k)
    curve = FrequencySweep(start=4, stop=8, arc_len=0.10, endpoints=True).solve(problem)
    if curve.failure:
        raise RuntimeError(curve.failure)
    amplitudes = curve.harmonic_amplitude()
    errors = []
    for w, q in zip(curve.values, curve.coefficients):
        r, _ = problem.equilibrium(problem.coefficients(q), problem.scalar(w), False)
        errors.append(float(torch.linalg.vector_norm(r)))
    if not np.isfinite(errors).all() or max(errors) > 1e-8:
        raise ArithmeticError("H3 equilibrium residual failed")
    print(k, "points", len(errors), "peak sample", max(amplitudes), "max residual", max(errors))
    return np.column_stack((curve.values, amplitudes)).round(7).tolist()


def symbols():
    index = {}
    for path in sorted((ROOT / "nhp").rglob("*.py")):
        if path.stem == "__init__" or "__pycache__" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        names = []
        for item in tree.body:
            if not isinstance(item, (ast.FunctionDef, ast.ClassDef)):
                continue
            names.append([item.name, item.lineno, item.end_lineno])
            if isinstance(item, ast.ClassDef):
                for child in item.body:
                    if isinstance(child, ast.FunctionDef) and not child.name.startswith("_"):
                        names.append([item.name + "." + child.name, child.lineno, child.end_lineno])
        doc = (ast.get_docstring(tree) or path.stem).splitlines()[0]
        index[path.relative_to(ROOT).as_posix()] = [doc, names]
    return index


def main():
    torch.set_num_threads(1)
    for name, data in (("FRF", {k: diagram(k) for k in [2, 4]}), ("SYMBOLS", symbols())):
        text = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        (HERE / f"{name.lower()}.js").write_text(
            f"window.{name}={text};\n", encoding="utf8", newline="\n"
        )


if __name__ == "__main__":
    main()
