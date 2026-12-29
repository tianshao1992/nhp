"""Check clean-run receipts and calculate per-study quantities from measured CSVs."""

import csv
import json
import math
import re
import statistics
from datetime import datetime
from pathlib import Path

from .atlas_cases import FEM, RUN
from .atlas_run import MESH, PIN, digest, inventory, require


def load(p):
    return json.loads(p.read_text(encoding="utf8"))


def read_csv(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        keys = reader.fieldnames
    require(
        rows and all(key.strip() for key in keys) and len(keys) == len(set(keys)),
        f"Empty or ambiguous CSV: {p}",
    )
    require(all(None not in row and None not in row.values() for row in rows), f"Ragged CSV: {p}")
    invalid = {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}
    require(
        not any(value.strip().lower() in invalid for row in rows for value in row.values()),
        f"Nonfinite CSV value: {p}",
    )
    return rows


def number(v):
    a = float(v)
    require(math.isfinite(a), f"non-finite value {v!r}")
    return a


def fmt(a, precision=7):
    return f"{a:.{precision}g}" if isinstance(a, float) else str(a)


def metric(rows, op, *keys):
    """Empty derivative check cells denote unsampled rows, never zero derivatives."""
    raw = [tuple(row[k] for k in keys) for row in rows]
    if op == "within":
        require(
            all(a in ("True", "False") and b in ("True", "False") for a, b in raw),
            "Unexpected peak comparison flags",
        )
        for row in rows:
            ok = True
            for field, reference in (("omega", "paper_omega"), ("amplitude", "paper_amplitude")):
                delta = number(row[field]) - number(row[reference])
                tolerance = number(row[f"{field}_read_tolerance"])
                require(
                    tolerance >= 0
                    and math.isclose(
                        delta, number(row[f"delta_{field}"]), rel_tol=1e-12, abs_tol=1e-12
                    ),
                    "Peak comparison difference or tolerance mismatch",
                )
                ok &= abs(delta) <= tolerance
            require(
                str(ok) == row["within_tolerance"],
                "Peak comparison flag disagrees with measured values",
            )
        flags = [b for a, b in raw if a == "True"]
        require(flags, "No selected references")
        return f"{flags.count('True')} / {len(flags)}"
    if op == "nonempty":
        return sum(bool(x.strip()) for (x,) in raw)
    if op == "false_count":
        require(all(x in ("True", "False") for (x,) in raw), "Unexpected convergence flag")
        return sum(x == "False" for (x,) in raw)
    if op in ("printed", "diagnostic"):
        return max(abs(number(a)) for a, b in raw if b == op)
    if op in ("diff", "scaled"):
        require(all(a != "" for a, b in raw), "Missing primary observation")
        data = [(number(a), number(b)) for a, b in raw if b != ""]
        require(data, "No paired observations")
        return max(abs(a - b) / (1 + abs(a) if op == "scaled" else 1) for a, b in data)
    data = [tuple(number(x) for x in item) for item in raw]
    if op == "rho17":
        return max(abs(math.exp(math.tau * max(x, y) / 17.0) - r) for x, y, r in data)
    if op == "partition":
        return max(abs(sum(t) - 1) for t in data)
    if op == "balance":
        return max(abs(x - y - z) for x, y, z in data)
    if op in ("atmin", "atmax"):
        return (min if op == "atmin" else max)(data, key=lambda xy: xy[0])[1]
    values = [x for (x,) in data]
    return {
        "abs": lambda: max(map(abs, values)),
        "from_one": lambda: max(abs(x - 1.0) for x in values),
        "max": lambda: max(values),
        "min": lambda: min(values),
        "span": lambda: max(values) - min(values),
        "mean_pct": lambda: 100 * statistics.fmean(values),
    }[op]()


def inspect_sample(rows, columns):
    headers = [c.split(" ", 1) for c in columns.split("|")]
    cols, labels = zip(*headers, strict=True)
    count = len(rows)
    indices = list(range(count)) if count <= 9 else [round(i * (count - 1) / 8) for i in range(9)]

    def cell(raw):
        if raw == "":
            return "—"
        if raw in ("True", "False"):
            return "是" if raw == "True" else "否"
        try:
            value = float(raw)
        except ValueError:
            return raw
        return fmt(number(value))

    lines = [[str(i + 1), *(cell(rows[i][key]) for key in cols)] for i in indices]
    return ["行", *labels], lines


def quantities(folder, example):
    tables = {}

    def get(key):
        if key not in tables:
            tables[key] = read_csv(folder / f"{key}.csv")
        return tables[key]

    rows = get(example.table)
    header, sample = inspect_sample(rows, example.columns)
    metrics = []
    for label, table, op, *keys in example.metrics:
        value = metric(get(table), op, *keys)
        if isinstance(value, float):
            number(value)
        metrics.append({"label": label, "table": table, "op": op, "columns": keys, "value": value})
    return {"metrics": metrics, "header": header, "sample": sample, "count": len(rows)}


def validate_stage(root, name, mode, args, revision):
    key = f"{name}.{mode}"
    receipt = root / "logs" / f"{key}.json"
    data = load(receipt)
    require(
        data["case"] == name
        and data["mode"] == mode
        and data["revision"] == revision
        and data["args"] == args
        and data["log_sha256"] == digest(receipt.with_suffix(".log")),
        f"Receipt mismatch: {key}",
    )
    t0, t1 = (datetime.fromisoformat(data[k]) for k in ("utc", "finished"))
    require(t1 >= t0 and number(data["seconds"]) > 0, f"Invalid duration: {key}")
    base = root / "src/papers" / name / "results"
    if mode == "fem":
        base /= "fem"
    evidence = {}
    for path in base.glob("*"):
        if path.is_file():
            require(
                path.resolve().parent == base.resolve()
                and path.suffix in (".csv", ".png", ".html", ".npz"),
                f"Unexpected result {path}",
            )
            evidence[path.name] = digest(path)
    require(evidence == data["files"], f"Outputs changed: {key}")
    data["ok"] = data["exit_code"] == 0 and bool(evidence)
    if data["ok"]:
        example = (FEM if mode == "fem" else RUN)[name]
        require(example.figure + ".png" in evidence, f"Missing figure: {key}")
        for p in base.glob("*.png"):
            with p.open("rb") as stream:
                require(stream.read(8) == b"\x89PNG\r\n\x1a\n", f"Invalid PNG {p}")
        data.update(quantities(base, example))
    return data


def verify(root):
    root = Path(root).resolve()
    meta = load(root / "plan.json")
    revision = meta["revision"]
    require(re.fullmatch("[0-9a-f]{40}", revision), "Unexpected commit")
    src = root / "src"
    require(meta["sources"][MESH] == PIN, "Mesh mismatch")
    for path, sha in meta["sources"].items():
        file = src / path
        require(
            file.resolve().is_relative_to(src)
            and (
                path == MESH
                or (
                    "results" not in Path(path).parts
                    and file.suffix in (".py", ".md", ".in", ".csv")
                )
            )
            and digest(file) == sha,
            f"Source mismatch: {path}",
        )
    require(
        {p.relative_to(src).as_posix() for p in src.rglob("*.py")}
        == {p for p in meta["sources"] if p.endswith(".py")},
        "Unexpected source file",
    )
    require(
        not list(src.rglob("*.pdf")) and not list(src.glob("papers/*/results/fem/source")),
        "Keep paper reproductions outside this atlas",
    )
    plan = inventory(src)
    require(
        set(FEM) == {name for name, mode, _ in plan if mode == "fem"}
        and set(RUN) == {name for name, mode, _ in plan if mode == "run"},
        "Case definitions need review",
    )
    scope = meta.get("scope", "all")
    require(scope in ("all", "run", "fem"), "Unrecognized scope")
    cases = [list(t) for t in plan if scope in ("all", t[1])]
    require(cases == meta["plan"], "Plan differs from catalog")
    platform = load(root / "platform.json")
    require(
        platform["cuda_visible"] == "-1"
        and platform["threads"]
        and all(n == 1 for _, n in platform["threads"]),
        "Expected single-thread CPU preflight",
    )
    data = {}
    for name, mode, args in cases:
        data[name, mode] = validate_stage(root, name, mode, args, revision)
    expected = set(meta["sources"])
    for (name, mode), item in data.items():
        prefix = f"papers/{name}/results/" + ("fem/" if mode == "fem" else "")
        expected.update(prefix + k for k in item["files"])
    # The optional study overview is used by the disk-contact notebook only.
    top = "papers/results/index.html"
    if (src / top).is_file():
        expected.add(top)
    observed = set()
    for file in src.rglob("*"):
        require(
            not file.is_symlink() and file.resolve().is_relative_to(src), f"Nonlocal source {file}"
        )
        if file.is_file():
            observed.add(file.relative_to(src).as_posix())
    require(observed == expected, "Untracked input or output in source snapshot")
    expected_logs = {
        f"{name}.{mode}{suffix}" for name, mode in data for suffix in (".log", ".json")
    }
    require(
        {p.name for p in (root / "logs").iterdir()} == expected_logs, "Unexpected log inventory"
    )
    status = load(root / "status.json")
    failed = {f"{n}.{m}" for (n, m), d in data.items() if not d["ok"]}
    require(
        status["revision"] == revision
        and status["count"] == len(data)
        and len(status["errors"]) == len(failed)
        and set(status["errors"]) == failed,
        "Completion does not match receipts",
    )
    return {"revision": revision, "platform": platform, "data": data, "scope": scope, "root": root}


def compare_tables(new, other):
    """Compare cells in output order. Never truncate unequal tables to the shorter length."""
    return compare_rows(read_csv(new), read_csv(other), new.name)


def compare_rows(a, b, name):
    """Compare non-empty rectangular tables with the same columns and row order."""
    require(list(a[0]) == list(b[0]) and len(a) == len(b), f"Incompatible table {name}")
    large = labels = 0
    difference = (0.0, 0, "", "", "")
    texts = []
    for i, (left, right) in enumerate(zip(a, b, strict=True), 1):
        for key, x in left.items():
            y = right[key]
            if x == y:
                continue
            try:
                p, q = float(x), float(y)
            except ValueError:
                labels += 1
                if len(texts) < 8:
                    texts.append([name, i, key, x, y])
                continue
            require(math.isfinite(p) and math.isfinite(q), f"Nonfinite comparison {name}")
            delta = abs(p - q) / (1 + max(abs(p), abs(q)))
            if delta > difference[0]:
                difference = delta, i, key, x, y
            large += delta > 1e-7
    return difference, large, labels, texts, len(a)


def compare_fem(active, old, case):
    key = (case, "fem")
    for run in [active, old]:
        require(key in run["data"] and run["data"][key]["ok"], f"Unverified FEM run {case}")
    csvs = [{p for p in run["data"][key]["files"] if p.endswith(".csv")} for run in (active, old)]
    require(csvs[0] == csvs[1] and csvs[0], f"Mismatched FEM inventory {case}")
    report = {
        "revision": old["revision"],
        "tables": len(csvs[0]),
        "rows": 0,
        "large": 0,
        "labels": 0,
        "worst": [0.0, "", 0, "", "", ""],
        "events": [],
    }
    for f in sorted(csvs[0]):
        delta, large, labels, events, nrows = compare_tables(
            *(run["root"] / "src/papers" / case / "results/fem" / f for run in (active, old))
        )
        if delta[0] > report["worst"][0]:
            report["worst"] = [delta[0], f, *delta[1:]]
        report["large"] += large
        report["labels"] += labels
        report["events"] += events
        report["rows"] += nrows
    return report
