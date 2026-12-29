"""Repeatable cross-version checks for extended paper studies, including interrupted runs."""

from collections import Counter

from .atlas_audit import compare_rows, fmt
from .atlas_experiments import FOLDERS, STDOUT
from .atlas_run import require, save
from .atlas_studies import audit_batch, csv_rows, printed, status_rows, write_rows
from .atlas_study_notes import STUDIES


def tables(root, k, receipt):
    """Use all raw CSVs. For stdout-only jobs restrict comparison to documented fields."""
    if k in STDOUT:
        if not receipt["ok"]:
            return {}
        rows = printed(k, (root / k / "stdout.log").read_text(encoding="utf8"))
        fields = STUDIES[k].columns.split()
        if k == "jenkins_jumps":
            fields.append("failure")
        return {"stdout.log": [{name: r.get(name, "") for name in fields} for r in rows]}
    directory = root / k / "src/papers" / FOLDERS[k] / "results/fem"
    return {
        name: csv_rows(directory / name)
        for name in sorted(receipt["files"])
        if name.endswith(".csv")
    }


def flags(k, receipt, data):
    rows = []
    for name, items in data.items():
        for i, r in enumerate(items, 1):
            messages = status_rows([r])
            if messages:
                rows.append(
                    dict(
                        revision=receipt["revision"],
                        study=k,
                        table=name,
                        row=i,
                        flag=next(iter(messages)),
                        case=" ".join(
                            f"{field}={r[field]}"
                            for field in (
                                "H",
                                "order",
                                "Hz",
                                "hz",
                                "kn",
                                "p_N",
                                "size",
                                "phase",
                                "samples",
                                "steps",
                                "pattern",
                                "point",
                                "source",
                                "seed",
                            )
                            if r.get(field)
                        ),
                        detail=" ".join(
                            r[key]
                            for key in (
                                "status",
                                "passed",
                                "failure",
                                "flags",
                                "neglected_failure",
                                "failures",
                                "first_failure",
                                "duplicate_of",
                            )
                            if r.get(key)
                        ),
                    )
                )
    return rows


def paired(k, left, right, current, reference):
    """An interrupted file is never part of the numeric agreement denominator."""
    require(left["args"] == right["args"], f"Study settings differ for {k}")
    common = sorted(set(current) & set(reference))
    same_tables = bool(common and current.keys() == reference.keys())
    data = dict(
        study=k,
        revision=left["revision"],
        reference=right["revision"],
        completed=left["ok"],
        reference_completed=right["ok"],
        missing=sorted(reference.keys() - current.keys()),
        added=sorted(current.keys() - reference.keys()),
        columns_changed=[],
        files=len(common),
        rows=0,
        large=0,
        labels=0,
        worst=[0.0, "", 0, "", "", ""],
        changes=[],
    )
    if left["ok"] and right["ok"] and same_tables:
        for name in common:
            a, b = current[name], reference[name]
            if len(a) != len(b) or list(a[0]) != list(b[0]):
                data["columns_changed"].append(name)
    data["paired"] = bool(
        left["ok"] and right["ok"] and same_tables and not data["columns_changed"]
    )
    if data["paired"]:
        for name in common:
            worst, large, labels, changes, n = compare_rows(current[name], reference[name], name)
            data["rows"] += n
            data["large"] += large
            data["labels"] += labels
            data["changes"] += changes
            if worst[0] > data["worst"][0]:
                data["worst"] = [worst[0], name, *worst[1:]]
    return data


def compare_batches(folder, root, records, refs):
    from .atlas import esc, html_table, link, rel, website

    references = []
    for source, verified in refs:
        entries = audit_batch(source, verified)
        require(list(entries) == list(records), "Expected an identical ordered set of experiments")
        references.append((source, entries))
    items = []
    warnings = []
    details = {}
    for k, current in records.items():
        run = tables(root, k, current)
        rows = flags(k, current, run)
        warnings.extend(rows)
        labels = Counter(row["flag"] for row in rows)
        links = []
        samples = []
        for source, entries in references:
            rec = entries[k]
            previous = tables(source, k, rec)
            a = paired(k, current, rec, run, previous)
            earlier = flags(k, rec, previous)
            warnings.extend(earlier)
            a.update(flags=dict(labels), reference_flags=dict(Counter(r["flag"] for r in earlier)))
            items.append(a)
            rev = a["reference"][:7]
            receipt = rel(folder, source / k / "receipt.json")
            stdout = rel(folder, source / k / "stdout.log")
            links.extend([link(receipt, f"{rev} 回执"), link(stdout, f"{rev} 日志")])
            if not a["paired"]:
                reason = (
                    "运行中断"
                    if not a["completed"] or not a["reference_completed"]
                    else "表结构不同"
                )
                samples.append([rev, reason, len(earlier), "—", "—", "—", "—"])
                continue
            samples.append(
                [rev, "可比", len(earlier), a["rows"], fmt(a["worst"][0]), a["large"], a["labels"]]
            )
        details[k] = dict(
            headers=[
                "参照提交",
                "两版配对",
                "参照需另查",
                "数据行",
                "最大缩放差",
                "超限",
                "文本变化",
            ],
            rows=samples,
            links=links,
        )
    save(folder / "study-comparison.json", items)
    write_rows(
        folder / "study-comparison.csv",
        [
            dict(
                study=a["study"],
                revision=a["revision"],
                reference=a["reference"],
                completed=a["completed"],
                reference_completed=a["reference_completed"],
                paired=a["paired"],
                current_flags=sum(a["flags"].values()),
                reference_flags=sum(a["reference_flags"].values()),
                tables=a["files"],
                rows=a["rows"],
                large=a["large"],
                labels=a["labels"],
                maximum=a["worst"][0] if a["paired"] else "",
                worst_table=a["worst"][1],
                worst_row=a["worst"][2] or "",
                worst_column=a["worst"][3],
                current_value=a["worst"][4],
                reference_value=a["worst"][5],
            )
            for a in items
        ],
    )
    nav = [
        link("index.html", "扩展目录"),
        link("study-comparison.csv", "逐项对照表"),
        link("study-comparison.json", "详细差异"),
    ]
    if warnings:
        write_rows(folder / "study-warnings.csv", warnings)
        nav.append(link("study-warnings.csv", "各版需复核的记录"))
    title = "扩展实验的逐版本核对"
    head = "<b>NHP　/　跨版本</b><nav>" + "".join(nav) + "</nav>"
    rev = next(iter(records.values()))["revision"][:7]
    body = f"""<article><p class="sub">合并快照 {rev}　·　单线程 CPU</p><h1>{title}</h1>
    <p>每版使用各自提交中的完整数值实现、同一公开网格、相同参数与软件环境。每个脚本在空结果目录重新执行。
    仅两侧均完成且全部结果表结构一致的入口参与数值筛查。中断的入口即使保留部分表格，也不计入可比数。</p>
    <p class="note">数值筛查量为 |a − b| / (1 + max(|a|, |b|))，超过 10⁻⁷ 时单列检查。
    按原行列顺序核对数值、空项与文本标签。行顺序变化须按工况和解支重新判读。
    仅打印日志的模块对照案例页声明的字段。需另查的记录包括中间加密、未决、跳支、重复轨道与失败。</p>"""
    summaries = []
    for _, entries in references:
        revision = next(iter(entries.values()))["revision"]
        pairs = [a for a in items if a["reference"] == revision and a["paired"]]
        example = max((a["worst"][0] for a in pairs), default=None)
        summaries.append(
            [
                revision[:7],
                sum(r["ok"] for r in entries.values()),
                len(pairs),
                sum(a["rows"] for a in pairs),
                fmt(example) if example is not None else "—",
                sum(a["large"] for a in pairs),
                sum(a["labels"] for a in pairs),
            ]
        )
    body += (
        html_table(
            ["参照提交", "进程完成", "配对入口", "合计行数", "最大缩放差", "超限", "文本变化"],
            summaries,
        )
        + "</article>"
    )
    for k, d in details.items():
        body += f'<section id="{esc(k)}"><h2>{link(k + ".html", STUDIES[k].title)}</h2>'
        body += html_table(d["headers"], d["rows"])
        body += "<nav>" + "".join(d["links"]) + "</nav></section>"
    (folder / "compare.html").write_text(
        website(title, head, body, link("index.html", "扩展研究")), encoding="utf8"
    )
    return details
