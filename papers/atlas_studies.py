"""Validate the local study batch, parse six textual demos and build one report per entry point."""

import csv
import re
from collections import Counter, defaultdict
from datetime import datetime
from fnmatch import fnmatch
from math import tau

from .atlas_audit import fmt, load, number
from .atlas_experiments import FOLDERS, STDOUT, outputs, plan
from .atlas_run import digest, require, save
from .atlas_scatter import (
    COUNT_PANELS,
    count_panel,
    figure_data,
    label,
    observation,
    scatter,
    value,
)
from .atlas_study_notes import STUDIES

PAIRS = re.compile(r"(?:^|\s)([A-Za-z][A-Za-z0-9_]*)=([^\s]+)")
STATUS = {"failed", "unresolved", "repeated", "failure", "invalid", "rejected", "false_stick"}


def parse_values(line):
    pairs = PAIRS.findall(line)
    require(len(dict(pairs)) == len(pairs), "Duplicate field in stdout")
    return dict(pairs)


def printed(k, log):
    """Read only the documented stdout formats. Do not substitute old CSVs."""
    lines = [x.strip() for x in log.splitlines() if x.strip()]
    rows = []
    failures = []
    for i, line in enumerate(lines):
        head = line.split()[0]
        if k == "jenkins_feedback" and line.startswith("k, gain "):
            words = line.split()
            require(
                words[4:6] == ["structural", "radius"] and i + 1 < len(lines),
                "Truncated feedback result",
            )
            nxt = lines[i + 1].split()
            require(
                nxt[:2] == ["return", "error"] and nxt[3:5] == ["FD", "error"],
                "Missing return audit",
            )
            coupling, gain = words[2:4]
            name = (
                "去耦合" if number(coupling) == 0 else ("关反馈" if number(gain) == 0 else "含反馈")
            )
            rows.append(
                dict(
                    case=name,
                    coupling=coupling,
                    gain=gain,
                    rho=words[6],
                    return_error=nxt[2],
                    fd_error=nxt[5],
                )
            )
        elif k == "jenkins_modes" and line.startswith("hz="):
            rows.append(parse_values(line))
        elif k == "jenkins_budget" and head in ("peak", "frozen", "zero", "zero_opt"):
            rows.append(dict(case=head, **parse_values(line)))
        elif k == "jenkins_jumps" and value(head) is not None:
            if "unresolved" in line:
                rows.append(
                    dict(
                        relative=head,
                        **{x: "" for x in STUDIES[k].columns.split()[1:]},
                        failure=line,
                    )
                )
                failures.append(line)
            else:
                rows.append(dict(relative=head, **parse_values(line), failure=""))
        elif k in ("jenkins_ring", "jenkins_impulse"):
            wanted = "rho=" if k == "jenkins_ring" else "highest_sample="
            if wanted in line:
                (pair,) = re.findall(r"(?<!\S)[0-3]/[4-7](?!\S)", line)
                rows.append(dict(pair=pair, **parse_values(line)))
    expected = {
        "jenkins_feedback": 3,
        "jenkins_modes": 2,
        "jenkins_budget": 4,
        "jenkins_jumps": 5,
        "jenkins_ring": 4,
        "jenkins_impulse": 4,
    }
    require(len(rows) == expected[k], f"Unexpected observation count for {k}")
    if k in ("jenkins_ring", "jenkins_impulse"):
        require(
            {r["pair"] for r in rows} == {"0/4", "1/5", "2/6", "3/7"}, "Incomplete spatial orders"
        )
    require(len({r[STUDIES[k].x] for r in rows}) == len(rows), f"Duplicate stdout case {k}")
    for row in rows:
        if row.get("failure"):
            continue
        for key in STUDIES[k].columns.split():
            if key not in ("case", "pair"):
                number(row[key])
    return rows


def csv_rows(file):
    """Explicit failures may leave blanks or a literal NaN. Never plot them as zero."""
    with file.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        fields = reader.fieldnames
    require(
        rows and len(fields) == len(set(fields)) and all(fields), f"Missing observations in {file}"
    )
    require(all(None not in r and None not in r.values() for r in rows), f"Ragged table {file}")
    return rows


def chart_spec(k, receipt):
    study = STUDIES[k]
    if (
        k == "symmetry_arcs"
        and not receipt["ok"]
        and "full_symmetry_grazing.csv" in receipt["files"]
    ):
        # This table is saved only after all checks at a given order have completed.
        return study._replace(
            table="full_symmetry_grazing",
            x="Hz",
            y="slope_um_Hz",
            columns="H Hz phase slope_um_Hz acceleration_um_rad2 singular residual field_N jump_um",
        )
    return study


def observations(k, base, receipt):
    study = chart_spec(k, receipt)
    if k in STDOUT:
        return printed(k, (base / "stdout.log").read_text(encoding="utf8")), ["stdout.log"]
    prefix = base / "src/papers" / FOLDERS[k] / "results/fem"
    files = sorted(
        (f for f in receipt["files"] if fnmatch(f, study.table + ".csv")),
        key=lambda x: (not x.endswith("_seed.csv"), x),
    )
    require(len(files) == (2 if k == "continuous" else 1), f"Ambiguous table for {k}: {files}")
    data = []
    for f in files:
        rows = csv_rows(prefix / f)
        if k == "continuous":
            require(len(rows) == 1, "Unexpected continuous peak count")
            rows[0]["stage"] = "采样" if f.endswith("_seed.csv") else "连续"
        if k == "work_sensitivity":
            rows = [r for r in rows if r["parameter"] == "preload"]
            require(rows and all(r["unit"] == "uJ/N" for r in rows), "Mixed work derivative units")
        data.extend(rows)
    if k == "pressure":
        primary = files[0].replace("_neighbors.csv", ".csv")
        require(primary in receipt["files"], "Missing pressure design")
        (center,) = [r for r in csv_rows(prefix / primary) if number(r["tilt_N"]) != 0]
        center["setting"] = "最优点"
        for r in data:
            dp = number(r["preload_N"]) - number(center["preload_N"])
            dt = number(r["tilt_N"]) - number(center["tilt_N"])
            require((abs(dp) > 1e-10) ^ (abs(dt) > 1e-10), "Two pressure changes")
            r["setting"] = ("预压" if abs(dp) > abs(dt) else "偏载") + (
                "＋" if dp + dt > 0 else "−"
            )
        require(
            len({r["setting"] for r in data}) == len(data) == 4, "Missing or repeated neighbors"
        )
        data.insert(0, center)
        files.append(primary)
    if k == "mesh_folds":
        for r in data:
            r["lane"] = r["split"] + " / " + r["side"]
    return data, files


def audit_record(root, k, meta, argv):
    base = root / k
    rec = load(base / "receipt.json")
    require(
        rec["revision"] == meta["revision"]
        and rec["study"] == k
        and rec["paper"] == FOLDERS[k]
        and rec["args"] == argv
        and rec["log_sha256"] == digest(base / "stdout.log")
        and number(rec["seconds"]) > 0
        and datetime.fromisoformat(rec["finished"]) >= datetime.fromisoformat(rec["utc"]),
        f"Study receipt mismatch {k}",
    )
    files = outputs(base / "src", k, meta)
    require(files == rec["files"], f"Modified study output {k}")
    ok = rec["exit_code"] == 0 and (
        (base / "stdout.log").stat().st_size > 0
        if k in STDOUT
        else any(f.endswith(".csv") for f in files)
    )
    require(rec["ok"] is ok, f"Unverified study status {k}")
    return rec


def audit_batch(root, active):
    meta = load(root / "inputs/plan.json")
    measured = load(root / "jobs.json")
    expected = plan(list(measured))
    require(measured == expected and set(STUDIES) == set(FOLDERS), "Study list or command changed")
    require(
        meta["revision"] == active["revision"]
        and meta["sources"] == load(active["root"] / "plan.json")["sources"]
        and load(root / "platform.json") == active["platform"],
        "Study source or CPU configuration differs",
    )
    records = {k: audit_record(root, k, meta, args) for k, args in measured.items()}
    status = load(root / "status.json")
    require(
        status["count"] == len(records)
        and status["revision"] == meta["revision"]
        and status["errors"] == [k for k, v in records.items() if not v["ok"]],
        "Studies not completed",
    )
    return records


def status_rows(rows):
    counts = Counter()
    for row in rows:
        if any(row.get(col, "").strip() for col in ("failure", "failures", "neglected_failure")):
            counts["带失败信息"] += 1
        elif row.get("status", "").strip().lower() in STATUS:
            counts[row["status"].strip().lower()] += 1
        elif row.get("passed", "") == "False":
            counts["判据未通过"] += 1
        elif row.get("flags", "").strip().lower() not in ("", "none"):
            counts[row["flags"]] += 1
        elif row.get("duplicate_of", "").strip():
            counts["重复轨道"] += 1
        elif row.get("first_failure", "").strip():
            counts["首轮未通过"] += 1
        elif "seed" in row and "status" in row:
            expected = row["seed"]
            if expected in ("small", "middle", "large"):
                expected = "both"
            patterns = ("alternating", "even", "odd", "both")
            if expected in patterns:
                if row["status"] not in patterns:
                    counts["未确认目标轨道"] += 1
                elif row["status"] != expected:
                    counts["收敛至其他对称模式"] += 1
    return counts


def excerpt(study, rows):
    pts, _ = figure_data(study, rows)
    names = study.columns.split()
    if len(rows) <= 12:
        indices = range(len(rows))
    else:
        chosen = {round((len(rows) - 1) * i / 8) for i in range(9)}
        chosen.add(min(pts, key=lambda x: x[1])[3])
        chosen.add(max(pts, key=lambda x: x[1])[3])
        for i, r in enumerate(rows):
            if status_rows([r]):
                chosen.add(i)
                break
        indices = sorted(chosen)

    def display(s):
        if s == "":
            return "—"
        if s in ("True", "False"):
            return "是" if s == "True" else "否"
        y = value(s)
        return fmt(y, 9) if y is not None else s

    headers = [label(key) for key in names]
    if "fixed" in names:
        headers[names.index("fixed")] = "固定记忆增益" if study.x == "pair" else "固定位移偏导"
    return ["行", *headers], [[i + 1, *[display(rows[i][c]) for c in names]] for i in indices]


def write_rows(file, rows):
    with file.open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def findings(k, rows, results, files):
    """Compare matched physical cases. All values are read from this study's receipt."""
    from .atlas_readout import point, select

    def source(pattern):
        (filename,) = [f for f in files if fnmatch(f, pattern)]
        return csv_rows(results / filename)

    def n(row, key):
        return number(row[key])

    def values(items, key):
        return "、".join(fmt(n(r, key), 6) for r in items)

    if k == "friction_replay":
        failed = [r for r in rows if r.get("failure")]
        count = len(rows) - len(failed)
        conditions = sorted({n(r, "kn") for r in failed})
        text = (
            f"含失败的刚度为 {('、'.join(fmt(a) for a in conditions))} N/µm。" if conditions else ""
        )
        return (
            f"{len(rows)} 个组合中，{count} 个未记录失败，{len(failed)} 个回放未达标。"
            + text
            + "相同刚度仍可能有不同初值、分离截面和冲量处理，图上的同色散点不能直接视为同一解支。"
        )
    if k == "friction_boundary":
        fold = point(rows, kind="fold")
        flip = point(rows, kind="flip")
        return (
            f"kₙ={n(fold, 'kn'):.6g} N/µm 处的乘子距 +1 约为 {n(fold, 'near_plus'):.4g}。"
            f"另一个翻转点在 {n(flip, 'kn'):.6g} N/µm，乘子距 −1 约为 {n(flip, 'near_minus'):.4g}。"
            "两处谱半径均接近 1，仅凭半径无法区分这两类事件。"
        )
    if k == "friction_shooting":
        seed = point(rows, kn=10000.0, source="HB")
        followed = point(rows, kn=10000.0, source="path")
        if seed["failure"] and not followed["failure"]:
            return (
                f"kₙ=10⁴ N/µm 的 H{seed['H']} 初值未完成校正（{seed['failure']}）。"
                f"沿刚度路径到达同一工况时，法向幅值为 {n(followed, 'normal_um'):.7g} µm，"
                f"乘子半径为 {n(followed, 'radius'):.7g}。这只能确认延拓所得轨道，未把它当作原初值收敛。"
            )
    if k == "distributed_folds":
        chosen = sorted(select(rows, H=7), key=lambda r: n(r, "rank"))
        return (
            f"在 {n(chosen[0], 'Hz'):.6f} Hz 保留 H7，三个根的法向幅值为 {values(chosen, 'normal_um')} µm，"
            f"周期功分别为 {values(chosen, 'work_uJ')} µJ。只按轴向响应排序会改变前两个根的次序。"
        )
    if k == "mesh_folds":

        def span(level):
            return n(point(rows, split=level, p_N=0.31, side="upper"), "Hz") - n(
                point(rows, split=level, p_N=0.31, side="lower"), "Hz"
            )

        return (
            f"在 0.31 N 预压下，细分数 1、2 的上下折点频率间隔分别为 {span(1):.5f} 与 "
            f"{span(2):.5f} Hz。图中上下限同时移动，不能只用折点间隔判断峰位已收敛。"
        )
    if k == "port_folds":
        (shared,) = {r["rhs_shared"] for r in rows}
        diff = max(n(r, "tangent_delta_um") for r in rows)
        return (
            f"三个根共用的右端数为 {shared}。在相同根序号下，切线方向校正相对逐列参照的"
            f"最大位移差为 {diff:.5g} µm。该比较没有给出计算加速比。"
        )
    if k == "symmetry":
        checks = source("symmetry_checks.csv")
        coexist = source("symmetry_coexistence.csv")
        a, b = [point(checks, modes=22, p_N=0.16, pattern=pattern) for pattern in ("even", "both")]
        nearby = select(coexist, modes=22, side="short")
        return (
            f"每阶 22 模态、预压 0.16 N 时，偶数组分裂与两组同时分裂的乘子半径分别为 "
            f"{n(a, 'rho'):.7g}、{n(b, 'rho'):.7g}。在 {n(nearby[0], 'p_N'):.9f} N，"
            f"两条短支的乘子半径为 {values(nearby, 'rho')}。分裂方式相同也可能共存不同稳定性的轨道。"
        )
    if k == "full_symmetry":
        low, high = sorted({int(r["H"]) for r in rows})[-2:]
        a, b = [sorted(select(rows, H=h), key=lambda r: n(r, "p_N")) for h in (low, high)]
        shift = max(abs(n(i, "p_N") - n(j, "p_N")) for i, j in zip(a, b, strict=True))
        return (
            f"H{high} 的两个横向穿越预压分别为 {values(b, 'p_N')} N。由 H{low} 加到 H{high}，"
            f"两点的最大漂移为 {shift:.4g} N。全部记录中整场力残差最大为 "
            f"{max(n(r, 'field_N') for r in rows):.4g} N。"
        )
    if k == "symmetry_arcs":
        folds = source("full_symmetry_fold.csv")
        grazing = source("full_symmetry_grazing.csv")
        order = max(int(r["H"]) for r in folds)
        left, right = sorted(n(r, "Hz") for r in select(folds, H=order))
        touch = max(n(r, "Hz") for r in select(grazing, H=order))
        return (
            f"H{order} 时，频率折点分别为 {left:.7f} Hz 和 {right:.7f} Hz。"
            f"较高频率的擦碰临界点与右侧折点相隔 {abs(right - touch):.6g} Hz，"
            "需要分别检查接触闭合状态与平衡切线的奇异值。"
        )
    if k == "winding":
        mismatches = sum((r["even"], r["odd"]) != (r["coarse_even"], r["coarse_odd"]) for r in rows)
        h = max(int(r["H"]) for r in rows)
        trio = [
            point(rows, H=h, p_N=0.16, pattern=mode) for mode in ("alternating", "even", "both")
        ]
        pairs = "、".join(f"({r['even']}, {r['odd']})" for r in trio)
        return (
            f"共 {len(rows)} 组工况，粗采样绕数在 {mismatches} 组中与受控分段不一致。"
            f"H{h}、预压 0.16 N 时，交替、偶数组分裂和两组同时分裂的增长根数依次为 "
            f"{pairs}，每对按偶、奇子空间排序。负的粗采样计数表示相角漏绕。"
        )
    if k == "mesh_symmetry":
        low, high = [point(rows, H=7, split=i, kind="upper_N") for i in (1, 2)]
        a, b = [point(rows, H=7, split=i, kind="lower_Hz") for i in (1, 2)]
        return (
            f"H7、保持相对 EO4 开口固有频率的失谐量不变时，扇区自由度 {low['dofs_sector']}→"
            f"{high['dofs_sector']}，预压上边界从 {n(low, 'value'):.7g} 变到 {n(high, 'value'):.7g} N。"
            f"另一组定预压扫描的频率下边界从 {n(a, 'value'):.6f} 变到 {n(b, 'value'):.6f} Hz。"
        )
    if k == "projected_winding":
        reports = []
        for size in sorted({int(r["size"]) for r in rows}):
            group = select(rows, size=size)
            count = sum(r["status"] == "accepted" for r in group)
            reports.append(
                f"{size} 维基底通过 {count}/{len(group)} 组，最大柔度误差 "
                f"{max(n(r, 'transfer_error_um_N') for r in group):.4g} µm/N"
            )
        return "。".join(reports) + "。同一维数下柔度误差与轨道无关。未决行中的根数保持空白。"
    if k == "critical_winding":
        lines = []
        for h in sorted({int(r["H"]) for r in rows}):
            batch = select(rows, H=h)
            eight = point(batch, size=8)
            a, b = n(eight, "lower_z"), n(eight, "upper_z")
            require(
                0 < a < b and n(eight, "lower_det") < 0 < n(eight, "upper_det"),
                "No real growth bracket",
            )
            certified = [r for r in batch if r["status"] == "accepted"]

            distance = (n(eight, "pressure_N") - n(eight, "critical_N")) * 1e9
            message = (
                f"H{h} 在本阶临界预压偏移 {distance:+.5g} nN 处，8 维计算沿半围道取 "
                f"{eight['raw_points']} 点，最大相角变化 {n(eight, 'raw_phase'):.5g} rad，"
                f"未校核绕数为 ({eight['raw_even']}, {eight['raw_odd']})。"
                f"稀疏直接计算把正实根括在 ({a:.6g}, {b:.6g}) 内。"
                f"按 exp(2πz) 换算，该根对应扰动放大到 e 倍约需 "
                f"{1 / (tau * b):.4g} 至 {1 / (tau * a):.4g} 个驱动周期。"
            )
            if certified:
                first = min(certified, key=lambda r: n(r, "size"))
                message += f"已列维数中，首次通过误差判据的是 {first['size']} 维，计数 ({first['even']}, {first['odd']})。"
            else:
                message += "本组所有投影绕数均未决。"
            lines.append(message)
        return "".join(lines)
    if k == "fit_sensitivity":
        worst = max(rows, key=lambda r: abs(n(r, "full") - n(r, "pressure_only")))
        gap = max(abs(n(r, "full") - n(r, "central")) for r in rows)
        return (
            f"在配合量 {n(worst, 'mean_um'):.5g} µm、方向 {worst['direction']}，"
            f"只计预压项得 {n(worst, 'pressure_only'):+.6g}，完整方向导数为 {n(worst, 'full'):+.6g}。"
            f"完整导数与中心差分的最大绝对差为 {gap:.5g}。"
        )
    if k == "bloch":
        frequencies = [min(n(r, "Hz") for r in select(rows, order=str(i))) for i in range(3)]
        text = "、".join(fmt(f) for f in frequencies)
        return (
            f"表中 0/4、1/5 和 2/6 三组空间阶对出现边界的最低采样频率依次为 {text} Hz。"
            "这只比较当前边界表的覆盖范围，不能作为全局最低失稳频率。"
        )
    if k == "installation":
        available = [r for r in rows if value(r["neglected_work_uJ"]) is not None]
        row = max(available, key=lambda r: abs(n(r, "work_uJ") - n(r, "neglected_work_uJ")))
        return (
            f"配合量 {fmt(n(row, 'mean_um'))} µm、斜率参数 {fmt(n(row, 'slope_um'))} µm 时，"
            f"保留初始间隙的周期功为 {fmt(n(row, 'work_uJ'))} µJ，忽略间隙时为 "
            f"{fmt(n(row, 'neglected_work_uJ'))} µJ。这个工况的两种处理差别最大。"
        )
    if k == "stiffness":
        points = select(rows, kn=192.0)
        return (
            f"在 kₙ=192 N/µm 的 {len(points)} 个校正位置上，轴向位移分别为 "
            f"{values(points, 'axial_um')} µm，摩擦功分别为 {values(points, 'work_uJ')} µJ。"
            "只看位移会低估这些轨道在耗散上的差别。"
        )
    if k == "mixed":
        kn = max(n(r, "kn") for r in rows)
        target = select(rows, kn=kn)
        if len(target) == 1 and target[0]["status"] == "unresolved" and not target[0]["transfer"]:
            return f"最大试算刚度 {fmt(kn)} N/µm 未决，缺少可配对的反力，详见原表。"
        original = point(target, transfer="replay")
        mixed = point(target, transfer="mixed")
        require(len(target) == 2, "Unexpected mixed reaction rows")
        a, b = (n(r, "field_bound_N") for r in (original, mixed))
        u, v = (n(r, "reaction_N") for r in (original, mixed))
        detail = (
            f"最大试算刚度 {fmt(kn)} N/µm 下，直接回放为 {original['status']}，"
            f"混合表示为 {mixed['status']}。反力回代差分别为 {u:.4g} N、{v:.4g} N，"
            f"整场残差界分别为 {a:.4g} N、{b:.4g} N。"
        )
        if original["status"] != "passed" or mixed["status"] != "passed":
            return detail + "两种表示未同时通过。反力和整场残差须分别满足判据。"
        if b > 0:
            detail += f"两界之比为 {a / b:.4g}，未据此推算位移误差或求解速度。"
        return detail
    if k == "normal_shooting":
        pair = sorted(n(r, "kn") for r in select(rows, method="shooting", event="fold"))
        estimate = sorted(n(r, "kn") for r in select(rows, method="H41", event="fold"))
        diff = max(abs(a - b) for a, b in zip(pair, estimate, strict=True))
        return (
            f"物理坐标射击的两个折点在 {pair[0]:.6g}、{pair[1]:.6g} N/µm，"
            f"H41 对应折点的最大偏差为 {diff:.4g} N/µm。"
        )
    if k == "period_doubling":
        roots = select(rows, method="shooting", branch="A", kn=10.8)
        return (
            f"支 A 在 kₙ=10.8 N/µm 时有 {len(roots)} 个射击根，"
            f"乘子半径分别为 {values(roots, 'radius')}。这里保留所有命中的解支。"
        )
    if k == "period_four":
        shots = select(rows, side="forward")
        points = [point(shots, kn=q) for q in (11.75, 11.865, 12.0)]
        hb = source("period_four_hb.csv")
        checks = select(hb, kn=29.2)
        record = point(checks, order=60)
        high_order = ""
        if record["status"] == "4T" and n(record, "quarter_ref_um"):
            error = 100 * abs(n(record, "quarter_um") / n(record, "quarter_ref_um") - 1)
            high_order = f"H60 的四分频幅值相对射击结果仍差 {error:.3f}%。"
        states = "、".join(f"H{r['order']} {r['status']}" for r in checks)
        return (
            f"kₙ 依次为 11.75、11.865、12 N/µm 时，正向射击的乘子半径为 "
            f"{values(points, 'radius')}。在 29.2 N/µm，另做的谐波校正依次为 {states}。{high_order}"
        )
    if k == "distributed":
        best = source("axial_*_minimum_check.csv")
        (center,) = best
        trial = point(rows, preload_N=3.0)
        return (
            f"从 3 N 对应的 {n(trial, 'axial_um'):.6f} µm 出发，另对局部低谷校正，"
            f"在 {n(center, 'preload_N'):.6f} N 得到 {n(center, 'axial_um'):.6f} µm。"
            "下表给出的网格最小值与这个连续参数校正结果需区分。"
        )
    if k == "refinement":
        levels = sorted(rows, key=lambda r: n(r, "sector_dofs"))
        delta = 100 * (n(levels[-1], "Hz") / n(levels[0], "Hz") - 1)
        return (
            f"扇区自由度由 {levels[0]['sector_dofs']} 增到 {levels[-1]['sector_dofs']}，"
            f"峰频由 {n(levels[0], 'Hz'):.3f} Hz 变到 {n(levels[-1], 'Hz'):.3f} Hz（{delta:+.3f}%）。"
            "单层网格内的方程残差小，仍可能伴随明显的网格频移。"
        )
    if k == "pressure":
        candidates = source("pressure_s1_h7.csv")
        uniform = point(candidates, tilt_N=0.0)
        center = point(rows, setting="最优点")
        diff = 100 * (n(center, "axial_um") / n(uniform, "axial_um") - 1)
        neighbor = min(
            n(r, "axial_um") - n(center, "axial_um") for r in rows if r["setting"] != "最优点"
        )
        return (
            f"均匀预压的峰高为 {n(uniform, 'axial_um'):.7g} µm。允许径向偏载并重新优化平均预压后，"
            f"局部最低峰为 {n(center, 'axial_um'):.7g} µm（{diff:+.3f}%）。预压或偏载单独改变 ±0.01 N，"
            f"四个邻点重新定位后的最小峰高增量为 {neighbor:.5g} µm。"
        )
    if k == "work_sensitivity":
        low = min(rows, key=lambda r: n(r, "samples"))
        high = max(rows, key=lambda r: n(r, "samples"))
        return (
            f"每周期 {low['samples']} 点时，总导数为 {n(low, 'total'):.7g} µJ/N，中心差分为 {n(low, 'central'):.7g} µJ/N。"
            f"原表将该点标为 {low['flags']}。加密至 {high['samples']} 点时，固定位移偏导 "
            f"{n(high, 'fixed'):+.6g} 与隐式项 {n(high, 'implicit'):+.6g} 相加，得到总导数 "
            f"{n(high, 'total'):+.7g} µJ/N。差分吻合只复核当前离散方程。"
        )
    if k == "branch_resolution":
        flagged = [r for r in rows if r["flags"] != "none"]
        if flagged:
            worst = min(flagged, key=lambda r: n(r, "residual_um"))
            return (
                f"共 {len(flagged)} 行出现接触诊断标记。在 H={worst['H']}、{worst['samples']} 个采样点、"
                f"解 {worst['point']} 上，离散残差仅 {n(worst, 'residual_um'):.5g} µm，"
                f"仍被标为 {worst['flags']}。需另行提高时间或谐波分辨率，不能由残差判定接触时序。"
            )
    if k == "patches":
        a, b = min(rows, key=lambda r: n(r, "samples")), max(rows, key=lambda r: n(r, "samples"))
        shift = abs(n(a, "axial_um") - n(b, "axial_um"))
        passed = [r for r in rows if r["passed"] == "True"]
        result = (
            f"首次满足判据的采样数为 {passed[0]['samples']}。" if passed else "未满足时间加密判据。"
        )
        return (
            f"从 {a['samples']} 到 {b['samples']} 点，轴向位移仅相差 {shift:.4g} µm，"
            f"周期内曾滑移的面积占比却从 {100 * n(a, 'slip_area'):.4g}% 变到 {100 * n(b, 'slip_area'):.4g}%。"
            + result
            + (
                "最粗采样的微小负耗散在舍入量级，不能据此认定存在能量输入。"
                if -1e-12 < n(a, "work_uJ") < 0
                else ""
            )
        )
    if k == "jenkins_feedback":
        on = point(rows, case="含反馈")
        off = point(rows, case="关反馈")
        return (
            f"相同结构耦合下，关闭与保留反馈的结构周期谱半径分别为 "
            f"{n(off, 'rho'):.6g}、{n(on, 'rho'):.6g}。有限差分与变分传播的最大绝对差为 "
            f"{max(n(r, 'fd_error') for r in rows):.3g}。"
        )
    if k == "continuous":
        sample = point(rows, stage="采样")
        continuous = point(rows, stage="连续")
        return (
            f"连续滑移重新校正后，峰频变化 {n(continuous, 'hz') - n(sample, 'hz'):+.5g} Hz，"
            f"轴向幅值变化 {n(continuous, 'axial_um') - n(sample, 'axial_um'):+.5g} µm。"
        )
    if k == "jenkins_budget":
        best = point(rows, case="peak")
        frozen = point(rows, case="frozen")
        return (
            f"固定同一速度扰动方向，保留与冻结法向压力反馈时的归一化能量变化"
            f"分别为 {n(best, 'change'):+.5g}、{n(frozen, 'change'):+.5g}。"
            f"逐项收支的最大残差为 {max(abs(n(r, 'residual')) for r in rows):.4g}。"
        )
    if k == "jenkins_ring":
        radius = max(n(r, "rho") for r in rows)
        gain = max(n(r, "one") for r in rows)
        return (
            f"四个空间阶对的最大谱半径为 {radius:.7g}，最大单周期增益为 {gain:.7g}。"
            "前者检查长期增长，后者允许初始状态在有限时间内放大。"
        )
    if k == "jenkins_modes":
        ordered = sorted(rows, key=lambda r: n(r, "modes"))
        return (
            f"每阶保留模态数为 {values(ordered, 'modes')} 时，"
            f"轴向幅值分别为 {values(ordered, 'axial_um')} µm，乘子半径为 {values(ordered, 'rho')}。"
        )
    if k == "jenkins_impulse":
        best = max(rows, key=lambda r: n(r, "highest_sample"))
        return (
            f"最强的已采样增益来自空间阶对 {best['pair']}，其起始相位增益为 {n(best, 'start'):.7g}，"
            f"在相位 {n(best, 'phase'):.6g} rad 达到 {n(best, 'highest_sample'):.7g}。"
        )
    if k == "jenkins_jumps":
        matched = sorted((r for r in rows if not r.get("failure")), key=lambda r: -n(r, "relative"))
        return (
            f"可匹配扰动从 {n(matched[0], 'relative'):.4g} 减小到 {n(matched[-1], 'relative'):.4g}，"
            f"最大跳变量误差由 {n(matched[0], 'point_error'):.5g} 变为 {n(matched[-1], 'point_error'):.5g}。"
        )
    return ""


def render(out, root, k, rec, index, count, previous, nxt, comparison=None):
    from .atlas import esc, html_table, link, markdown_table, rel, website

    paper = FOLDERS[k]
    base = root / k
    spec = chart_spec(k, rec)
    source = base / "src/papers" / paper
    results = source / "results/fem"
    overview = f"../pages/{paper}.html"
    script = rel(out, source / f"{k}.py")
    receipt = rel(out, base / "receipt.json")
    stdout = rel(out, base / "stdout.log")
    seconds = f"{rec['seconds']:.3f} s"
    intro = f"{rec['revision'][:7]}　·　{seconds}　·　" + ("进程完成" if rec["ok"] else "运行异常")
    head = (
        f"<b>NHP　/　延伸研究　{index:02d} / {count}</b><nav>"
        + link("index.html", "研究目录")
        + link(overview, "母案例")
        + link(k + ".md", "Markdown")
        + "</nav>"
    )
    body = f"""<article><p class="sub">{esc(intro)}</p><h1>{esc(spec.title)}</h1>
    <p>{esc(spec.method)}</p><nav>{link(script, "源码")}{link(receipt, "运行回执")}{link(stdout, "原始日志")}</nav>"""
    md = [
        f"# {spec.title}",
        intro,
        spec.method,
        f"[母案例]({overview}) · [源码]({script}) · [运行回执]({receipt}) · [原始日志]({stdout})",
    ]
    nrows = nchart = 0
    insight = ""
    counts = {}
    partial = spec != STUDIES[k]
    if rec["ok"] or partial:
        data, tables = observations(k, base, rec)
        nrows = len(data)
        nchart = len(figure_data(spec, data)[0])
        counts = status_rows(data)
        svg = k + ".svg"
        csv_name = k + ".csv"
        visual = count_panel(k, data) if k in COUNT_PANELS else scatter(spec, data)
        (out / svg).write_text(visual, encoding="utf8")
        write_rows(out / csv_name, data)
        if partial:
            hmax = max(int(r["H"]) for r in data)
            message = (
                f"运行在完成 H{hmax} 后中断，退出码 {rec['exit_code']}。"
                "下图只取中断前实际写出的擦碰点，不代表完整的弧长追踪结果。"
            )
            if "ArithmeticError: unresolved grazing point" in (base / "stdout.log").read_text(
                encoding="utf8"
            ):
                message += "擦碰点校正未达到原判据，失败位置见日志。"
            body += f'<p class="warn">{esc(message)}</p>'
            md.append(message)
        else:
            insight = findings(k, data, results, rec["files"])
        result = insight or observation(spec, data)
        body += f'<p class="note">{esc(result)}</p>'
        md.append("**本次观察**　" + result)
        caption = "每点代表表中一行，同一横坐标可对应不同解支或设置。"
        if k in COUNT_PANELS:
            caption = "每格展示原表一行，括号内依次为偶、奇子空间的增长根数。"
        if nchart != nrows:
            caption += f"横纵坐标缺值或非有限的 {nrows - nchart} 行不参与绘图。"
        body += f'<figure><a href="{svg}"><img alt="{esc(spec.title)}" src="{svg}"></a><figcaption>{esc(caption)}</figcaption></figure>'
        md.extend([f"![{spec.title}]({svg})", caption])
        if counts:
            alert = "本表还包含" + "、".join(f"{v} 行 {key}" for key, v in counts.items()) + "。"
            body += f'<p class="warn">{esc(alert)}</p>'
            md.append(alert)
        if k == "work_sensitivity":
            skipped = [r for r in csv_rows(results / tables[0]) if r["parameter"] != "preload"]
            other = status_rows(skipped)
            if other:
                counts.update(other)
                caution = (
                    "同一原表的其他参数另含 "
                    + "、".join(f"{v} 行 {key}" for key, v in other.items())
                    + "。"
                )
                body += f'<p class="warn">{esc(caution)}</p>'
                md.append(caution)
        for file in sorted(rec["files"]):
            if not file.endswith(".csv") or file in tables:
                continue
            flags = status_rows(csv_rows(results / file))
            if flags:
                counts.update(flags)
                caution = (
                    f"{file} 另列 " + "、".join(f"{v} 行 {key}" for key, v in flags.items()) + "。"
                )
                body += f'<p class="warn">{esc(caution)}</p>'
                md.append(caution)
        columns, subset = excerpt(spec, data)
        detail = f"共 {nrows} 行。"
        if nrows != len(subset):
            detail += f"选取 {len(subset)} 行展示，含纵坐标极值。"
        detail += "行号从本页整理表的第一行数据算起，空值显示为破折号。"
        body += f"<h2>工况与结果</h2><p>{esc(detail)}</p>" + html_table(columns, subset)
        body += f"<p>{link(csv_name, '完整整理表')}　取自 {esc('、'.join(tables))}</p>"
        md.extend(
            [
                "## 工况与结果",
                detail,
                markdown_table(columns, subset),
                f"[完整整理表]({csv_name})　取自 " + "、".join(tables),
            ]
        )
        images = sorted(x for x in rec["files"] if x.endswith(".png"))
        if images:
            body += "<details><summary>原脚本生成的计算图</summary>"
            for name in images:
                url = rel(out, results / name)
                body += f'<figure><a href="{url}"><img loading="lazy" src="{url}" alt="{esc(name)}"></a></figure>'
                md.append(f"![{name}]({url})")
            body += "</details>"
        csvs = sorted(x for x in rec["files"] if x.endswith(".csv"))
        if csvs:
            body += (
                '<h3>原始数据表</h3><div class="filelist">'
                + "".join(link(rel(out, results / x), x) for x in csvs)
                + "</div>"
            )
            md.append("原始表格　" + " · ".join(f"[{x}]({rel(out, results / x)})" for x in csvs))
    else:
        message = f"进程退出码 {rec['exit_code']}。本次结果不完整，已保留异常日志，不进行数值汇总。"
        body += f'<p class="warn">{message}</p>'
        md.append(message)
    if comparison:
        href = "compare.html#" + k
        body += "<h2>同一扩展入口的跨版本结果</h2>"
        body += html_table(comparison["headers"], comparison["rows"])
        body += "<nav>" + link(href, "筛查定义与各版回执") + "</nav>"
        md += [
            "## 跨版本结果",
            markdown_table(comparison["headers"], comparison["rows"]),
            f"[筛查定义与各版回执]({href})",
        ]
    command = "python -m " + " ".join(rec["args"])
    note = (
        "在本版本仓库根目录运行。数值库各设为单线程，CUDA 不可见。单次时间含进程启动、计算和输出。"
    )
    body += f'<p class="note">{esc(spec.scope)}</p><h2>复算</h2><p>{note}</p><pre><code>{esc(command)}</code></pre></article>'
    md.extend(["**范围与局限**　" + spec.scope, "## 复算", note, f"~~~bash\n{command}\n~~~"])
    foot = (
        link(previous + ".html", "← 上一项")
        + link("../index.html", "全部论文")
        + link(nxt + ".html", "下一项 →")
    )
    (out / (k + ".html")).write_text(website(spec.title, head, body, foot), encoding="utf8")
    (out / (k + ".md")).write_text("\n\n".join(md) + "\n", encoding="utf8")
    return dict(
        study=k,
        paper=paper,
        title=spec.title,
        ok=rec["ok"],
        revision=rec["revision"],
        seconds=rec["seconds"],
        rows=nrows,
        plotted=nchart,
        x=spec.x,
        y=("谐波阶与预压" if k == "critical_winding" else "轨道与预压")
        if k in COUNT_PANELS
        else spec.y,
        partial=partial,
        flags=dict(counts),
        reading=insight,
        page=k + ".html",
        receipt=receipt,
    )


def cross_check(folder, records):
    """Place independently generated time and event solutions beside one another."""
    from .atlas import html_table, link
    from .atlas_readout import point, select

    names = ("friction_shooting", "friction_replay")
    if not all(records.get(k, {}).get("ok") for k in names):
        return ""
    shooting, replay = (csv_rows(folder / (k + ".csv")) for k in names)
    reference = point(shooting, kn=1e4, source="path")
    if reference["failure"]:
        return ""
    matched = [
        r for r in select(replay, kn=1e4, aligned="True", impulse="True") if not r["failure"]
    ]
    if not matched:
        return ""
    results = []
    for title, r in [("事件延拓", reference), *((r["steps"] + " 步", r) for r in matched)]:
        amp, radius = (number(r[key]) for key in ("normal_um", "radius"))
        diff = 100 * abs(amp / number(reference["normal_um"]) - 1)
        error = abs(radius - number(reference["radius"]))
        results.append(
            [
                title,
                fmt(amp, 9),
                fmt(diff, 5),
                fmt(radius, 9),
                fmt(error, 5),
                fmt(number(r["closure_um"]), 4),
            ]
        )
    body = "<section><h2>同一刚度下，两种时域求解是否一致？</h2>"
    body += "<p>在 kₙ=10⁴ N/µm，取沿刚度延拓的事件射击结果作参照。另列完成闭合的对齐、带冲量修正的离散回放。其余试探保留在对应案例中。</p>"
    body += html_table(
        ["方法", "法向幅值/µm", "幅值相对差/%", "乘子半径", "半径绝对差", "闭合差/µm"], results
    )
    body += "<p class='sub'>该表比较相同参数下的数值接近程度。解支身份仍需结合轨道相位与接触时序复核。</p>"
    return (
        body
        + "<nav>"
        + "".join(link(k + ".html", STUDIES[k].title) for k in names)
        + "</nav></section>"
    )


def winding_check(folder, records):
    """Compare on matching pressure, branch and finite harmonic space only."""
    from .atlas import html_table, link
    from .atlas_readout import point

    names = ("winding", "projected_winding")
    if not all(records.get(k, {}).get("ok") for k in names):
        return ""
    direct, reduced = (csv_rows(folder / (k + ".csv")) for k in names)
    results = []
    for r in reduced:
        if r["status"] != "accepted":
            continue
        require(number(r["split"]) == 1 and number(r["Hz"]) == 3140, "Different mesh or frequency")
        ref = point(direct, H=number(r["H"]), pattern=r["pattern"], p_N=number(r["p_N"]))

        def counts(row, prefix=""):
            return f"({row[prefix + 'even']}, {row[prefix + 'odd']})"

        results.append(
            [
                r["H"],
                fmt(number(r["p_N"]), 10),
                r["pattern"],
                counts(ref, "coarse_"),
                counts(ref),
                r["size"],
                counts(r),
                "相同" if counts(r) == counts(ref) else "不符",
            ]
        )
    if not results:
        return ""
    body = "<section><h2>相角分辨率和投影维数分别怎样影响根计数？</h2>"
    body += "<p>未细分网格、3140 Hz，按有限谐波阶、预压和分裂方式逐组配对。各对数值依次为偶、奇子空间的增长根数。右列只比较通过误差判据的投影结果，完整未决记录另见原表。</p>"
    body += html_table(
        ["H", "预压/N", "轨道", "粗采样", "受控步长", "维数", "投影", "投影与受控步长"], results
    )
    return (
        body
        + "<nav>"
        + "".join(link(k + ".html", STUDIES[k].title) for k in names)
        + "</nav></section>"
    )


def port_check(folder, records):
    from .atlas import html_table, link
    from .atlas_readout import point, select

    names = ("distributed_folds", "port_folds")
    if not all(records.get(k, {}).get("ok") for k in names):
        return ""
    complete, ports = (csv_rows(folder / (k + ".csv")) for k in names)
    full = select(complete, H=7, samples=128)
    require(len(full) == len(ports) == 3, "Expected three branch roots")
    for collection in (full, ports):
        require({r["rank"] for r in collection} == {"1", "2", "3"}, "Repeated branch rank")
        collection.sort(key=lambda r: int(r["rank"]))
        a, b, c = [number(r["normal_um"]) for r in collection]
        require(a < b < c, "Unordered branch amplitudes")
    results = []
    for r in ports:
        ref = point(full, split=number(r["split"]), Hz=number(r["Hz"]), rank=number(r["rank"]))
        errors = [
            abs(number(ref[key]) - number(r[key])) for key in ("normal_um", "axial_um", "work_uJ")
        ]
        results.append(
            [
                r["rank"],
                fmt(number(r["Hz"]), 10),
                fmt(number(ref["normal_um"])),
                fmt(number(ref["work_uJ"])),
                *[fmt(x, 4) for x in errors],
            ]
        )
    body = "<section><h2>同频三根在两条计算路径上能否配对？</h2>"
    body += "<p>按细分数、频率和法向幅值次序逐根配对。取 H=7、每周期 128 点，比较逐节点动态柔度和端口方向校正。同一频率下的不同根分开列出。</p>"
    body += html_table(
        ["序号", "频率/Hz", "法向幅/µm", "接触功/µJ", "法向差/µm", "轴向差/µm", "接触功差/µJ"],
        results,
    )
    body += (
        "<p class='sub'>前两项物理量取逐节点参照。末三列为两法的绝对差，仅复核已匹配的平衡解。</p>"
    )
    return (
        body
        + "<nav>"
        + "".join(link(k + ".html", STUDIES[k].title) for k in names)
        + "</nav></section>"
    )


def studies(out, active, root, *, references=()):
    from .atlas import esc, link, rel, website

    require(root.is_relative_to(out) and root != out, "Experiment output must be inside the atlas")
    records = audit_batch(root, active)
    folder = out / "extensions"
    folder.mkdir(exist_ok=True)
    comparisons = {}
    if references:
        from .atlas_study_compare import compare_batches

        comparisons = compare_batches(folder, root, records, references)
    names = [k for k in FOLDERS if k in records]
    groups = defaultdict(list)
    entries = []
    for i, k in enumerate(names):
        groups[FOLDERS[k]].append((k, STUDIES[k].title))
        entries.append(
            render(
                folder,
                root,
                k,
                records[k],
                i + 1,
                len(names),
                names[i - 1],
                names[(i + 1) % len(names)],
                comparison=comparisons.get(k),
            )
        )
    save(folder / "studies.json", entries)
    write_rows(
        folder / "studies.csv",
        [{**r, "flags": " | ".join(f"{k}={v}" for k, v in r["flags"].items())} for r in entries],
    )
    done = sum(bool(x["ok"]) for x in entries)
    title = "从接触分离到叶盘失稳"
    head = f"<b>NHP　/　扩展研究</b><nav>{link('../index.html', '全部论文')}{link('studies.csv', '算例清单')}{link(rel(folder, root / 'status.json'), '批次回执')}</nav>"
    body = f"""<article><p class="sub">CPU　·　{active["revision"][:7]}　·　{len(groups)} 个母案例</p>
    <h1>{title}</h1><p>共 {len(names)} 个独立模块，完成 {done} 个。逐模块隔离计算输出，保留失败、重复根与未决状态。
    每页的图、整理表和原始记录来自同一次运行。本页只汇总当前快照。</p>
    <p class="note">“另查”计入含失败信息、未决、重复根或未通过判据的原表行，包含加密过程的中间状态。它们用于检查接触假设、求解路径和离散敏感性，不增加原论文的复现数量。</p></article>"""
    from .atlas_study_compare import flags, tables

    warnings = [r for k, rec in records.items() for r in flags(k, rec, tables(root, k, rec))]
    if warnings:
        write_rows(folder / "warnings.csv", warnings)
        body += (
            "<nav>" + link("warnings.csv", f"当前快照需另查的 {len(warnings)} 条记录") + "</nav>"
        )
    if comparisons:
        body += "<nav>" + link("compare.html", "扩展实验的跨版本对照") + "</nav>"
    lookup = {r["study"]: r for r in entries}
    featured = ["patches", "period_four", "mixed", "jenkins_ring", "jenkins_budget"]
    cards = []
    for k in featured:
        if k in lookup and lookup[k]["reading"]:
            cards.append(
                f"<p><b>{link(k + '.html', STUDIES[k].title)}</b>　{esc(lookup[k]['reading'])}</p>"
            )
    if cards:
        body += "<section><h2>值得单独核对的现象</h2>" + "".join(cards) + "</section>"
    body += cross_check(folder, records)
    body += port_check(folder, records)
    body += winding_check(folder, records)
    for family, items in groups.items():
        body += f'<section id="{esc(family)}"><h2>{link("../pages/" + family + ".html", family)}</h2><div class="scroller"><table><thead><tr><th>研究问题</th><th>图中横坐标</th><th>图中纵坐标</th><th>进程</th><th>时间 (s)</th></tr></thead><tbody>'
        for k, label_text in items:
            rec = records[k]
            status = "完成" if rec["ok"] else "异常"
            if lookup[k]["flags"]:
                n = sum(lookup[k]["flags"].values())
                status += f' <span class="warn">另查 {n} 行</span>'
            body += f"<tr><td>{link(k + '.html', label_text)}</td><td>{esc(label(lookup[k]['x']))}</td><td>{esc(label(lookup[k]['y']))}</td><td>{status}</td><td>{rec['seconds']:.2f}</td></tr>"
        body += "</tbody></table></div></section>"
    bottom = link("studies.json", "数据清单") + link("../index.html", "返回论文目录")
    (folder / "index.html").write_text(website(title, head, body, bottom), encoding="utf8")
    return groups
