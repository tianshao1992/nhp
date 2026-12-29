"""Compare a complete earlier replay with the current run, preserving failed attempts."""

import math

from .atlas_audit import compare_tables, fmt, number, read_csv
from .atlas_run import require, save


def compare_entry(active, older, key):
    folder, mode = key
    pair = [active, older]
    records = [r["data"][key] for r in pair]
    sets = [{k for k in rec["files"] if k.endswith(".csv")} for rec in records]
    base = [r["root"] / "src/papers" / folder / "results" for r in pair]
    if mode == "fem":
        base = [p / "fem" for p in base]
    common = sets[0] & sets[1]
    only_current = sorted(sets[0] - sets[1])
    only_previous = sorted(sets[1] - sets[0])
    data = dict(
        name=folder,
        mode=mode,
        new_ok=records[0]["ok"],
        old_ok=records[1]["ok"],
        common=len(common),
        only_current=only_current,
        only_previous=only_previous,
        large=0,
        labels=0,
        rows=0,
        worst=[0.0, "", 0, "", "", ""],
        incompatible=[],
    )
    for k in sorted(common):
        try:
            worst, large, labels, _, rows = compare_tables(base[0] / k, base[1] / k)
        except ValueError as err:
            if not str(err).startswith("Incompatible table"):
                raise
            data["incompatible"].append(k)
            continue
        data["rows"] += rows
        data["large"] += large
        data["labels"] += labels
        if worst[0] > data["worst"][0]:
            data["worst"] = [worst[0], k, *worst[1:]]
    data["comparable"] = bool(
        common and all(d["ok"] for d in records) and sets[0] == sets[1] and not data["incompatible"]
    )
    return data


def rubbing(active, older):
    """Independent check at the formerly failed one-way sliding point."""
    folder = "2019_high_energy_rubbing"
    key = folder, "run"
    first = older["data"].get(key)
    last = active["data"].get(key)
    if not (
        first
        and last
        and not first["ok"]
        and last["ok"]
        and "cos20.csv" not in first["files"]
        and "cos20.csv" in last["files"]
    ):
        return ""
    out = active["root"] / "src/papers" / folder / "results"
    files = [k for k in last["files"] if k.endswith(".csv") and k != "comparison.csv"]
    before = [k for k in files if k in first["files"]]
    differences = []
    for file in before:
        new = read_csv(out / file)
        old = read_csv(older["root"] / "src/papers" / folder / "results" / file)
        require(
            len(new) == len(old) == 361 and list(new[0]) == list(old[0]), "Changed rubbing grid"
        )
        for a, b in zip(new, old, strict=True):
            require(number(a["omega"]) == number(b["omega"]), "Rubbing frequency mismatch")
            differences.append(abs(number(a["amplitude"]) - number(b["amplitude"])))
    w = 14.0
    (row,) = [r for r in read_csv(out / "cos20.csv") if number(r["omega"]) == w]
    response = 100 / complex(40 - w * w, 0.4 * w)
    gap = 20 / w - abs(2 + response)
    error = abs(complex(number(row["a1"]), -number(row["b1"])) - response)
    require(
        gap > 0
        and error < 1e-10
        and abs(number(row["mean"]) + 6) < 1e-10
        and number(row["residual"]) < 1e-6,
        "Independent sliding response mismatch",
    )
    return f"""<section id="rubbing"><h2>2019 年高能碰摩的缺失曲线</h2>
    <p>前次运行留下 {len(before)} 条完整曲线。此次生成 {len(files)} 条曲线，每条 361 个频点。
    延续下来的 {len(differences):,} 个共同频点上，动态振幅最大绝对变化为 {fmt(max(differences))}。
    这些共同点只用于定位差异，未将前次失败计作完整复算。</p>
    <p>新增的 cos20 取 v=20、B=2、同相余弦激振和 c=0.4。取 ω=14 rad/s，
    用固定滑动方向的线性解独立检查数值结果。</p>
    <p class="formula">X = 100 / (40 − ω² + 0.4iω)　　x̄ = −240 / 40<br>
    |20 / ω| − |2 + X| = {gap:.7g} &gt; 0</p>
    <p>在此点，向前漂移的速度严格大于振动速度幅值，故接触力恒为 +240。
    数值直流为 {number(row["mean"]):.8g}，一阶复系数的绝对差为 {fmt(error)}，
    原方程残差为 {fmt(number(row["residual"]))}。解析验证仅覆盖单向全滑点。</p></section>"""


def history(out, active, older):
    from .atlas import esc, link, rel, website

    require(
        set(active["data"]) == set(older["data"])
        and older["scope"] == "all"
        and active["platform"] == older["platform"]
        and active["revision"] != older["revision"]
        and older["root"].is_relative_to(out)
        and older["root"] != out,
        "Incompatible previous replay",
    )
    report = [compare_entry(active, older, k) for k in sorted(active["data"])]
    common = [r for r in report if r["comparable"]]
    title = "完整回归的前后对照"
    old, new = older["revision"], active["revision"]
    head = f"<b>NHP　/　复算记录</b><nav>{link('index.html', '论文目录')}{link('history.json', '逐表摘要')}</nav>"
    body = f"""<article><p class="sub">{old[:7]} → {new[:7]}　·　同一台机器和软件环境</p><h1>{title}</h1>
    <p>{len(report)} 个入口逐个重跑。其中 {len(common)} 个两次都完整生成了相同结构的 CSV，
    共 {sum(r["rows"] for r in common):,} 行。以原始单元格按顺序对照，数值差用
    |a−b| / (1 + max(|a|,|b|)) 筛查。文本和空值变化另计。</p>
    <p class="note">筛查量超过 10⁻⁷ 的单元格共 {sum(r["large"] for r in common)} 个，
    文本变化 {sum(r["labels"] for r in common)} 个。上述统计只来自完整的成对结果。
    对于失败入口，表中列出尚可比对的共同文件，保留失败日志。</p>
    <div class="scroller"><table><thead><tr><th>案例</th><th>前次</th><th>本次</th><th>同名表</th>
    <th>可读行</th><th>最大缩放差</th><th>超过阈值</th><th>文本变化</th></tr></thead><tbody>"""
    for row in report:
        name, mode = row["name"], row["mode"]
        labels = []
        for run, ok in ((older, row["old_ok"]), (active, row["new_ok"])):
            receipt = run["root"] / "logs" / f"{name}.{mode}.json"
            labels.append(link(rel(out, receipt), "完成" if ok else "失败"))
        page = link(f"pages/{name}.html#{mode}", name + "." + mode)
        mark = "" if row["comparable"] else "　局部"
        cells = [
            page + mark,
            *labels,
            str(row["common"]),
            str(row["rows"]),
            fmt(row["worst"][0]) if row["rows"] else "—",
            str(row["large"]),
            str(row["labels"]),
        ]
        body += f'<tr id="{esc(name)}-{mode}">' + "".join(f"<td>{x}</td>" for x in cells) + "</tr>"
    body += "</tbody></table></div></article>" + rubbing(active, older)
    foot = link(rel(out, older["root"] / "plan.json"), old[:7] + " 输入清单") + link(
        rel(out, active["root"] / "plan.json"), new[:7] + " 输入清单"
    )
    save(out / "history.json", {"previous": old, "active": new, "results": report})
    (out / "history.html").write_text(website(title, head, body, foot), encoding="utf8")


def branch_chart(out, active, refs, catalog, comparisons):
    """Keep text-only path changes visible even when the numeric columns agree."""
    from .atlas import esc, fmt, html_table, link, rel

    titles = {x["folder"]: x["title"] for x in catalog}
    rows = [
        (key, rep)
        for key, items in comparisons.items()
        for rep in items
        if rep["worst"][0] or rep["labels"]
    ]
    rows.sort(key=lambda t: -t[1]["worst"][0])
    if not rows:
        return (
            "<p>已比较的数据行在数值和文本上均一致。</p>"
            if comparisons
            else "<p>没有可比的完整结果。</p>"
        )
    values = [v["worst"][0] for k, v in rows if v["worst"][0] > 0]
    height = 112 + 40 * len(rows)
    x0, x1 = 445, 914
    lo = min(-9, math.floor(math.log10(min(values))) if values else -10)
    hi = max(-6, math.ceil(math.log10(max(values))) if values else -6)

    def x(log):
        return x0 + (log - lo) / (hi - lo) * (x1 - x0)

    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 {height}" role="img">',
        "<title>按案例比较各版 CSV 的最大缩放差，横坐标为对数</title>",
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="Segoe UI,Microsoft YaHei,sans-serif" fill="#143852" font-size="15">',
        '<text x="18" y="28">有差异的案例</text><text x="340" y="28">参照提交</text>',
        '<text x="680" y="28" text-anchor="middle">最大缩放差 e（对数）</text>',
        '<text x="1020" y="28" text-anchor="middle">数值差 / 文本格数</text>',
    ]
    step = math.ceil((hi - lo) / 6)
    for power in range(lo, hi + 1, step):
        xpos = x(power)
        elements.append(
            f'<line x1="{xpos:.2f}" x2="{xpos:.2f}" y1="60" y2="{height - 16}" stroke="#d7e1e5"/>'
        )
        elements.append(f'<text x="{xpos:.2f}" y="51" text-anchor="middle">1e{power}</text>')
    limit = x(-7)
    elements.append(
        f'<line x1="{limit:.2f}" x2="{limit:.2f}" y1="60" y2="{height - 16}" stroke="#b34a31" stroke-dasharray="5 4"/>'
    )
    for i, (key, rep) in enumerate(rows):
        name = titles[key]
        short = name[:18] + ("…" if len(name) > 18 else "")
        y = 91 + 40 * i
        elements.append(f'<text x="18" y="{y}">{key[:4]}  {esc(short)}</text>')
        elements.append(f'<text x="340" y="{y}">{rep["revision"][:7]}</text>')
        error = rep["worst"][0]
        if error:
            xpos = x(math.log10(error))
            color = "#a94729" if error > 1e-7 else "#087769"
            elements.append(
                f'<line x1="{x0}" x2="{xpos:.2f}" y1="{y - 5}" y2="{y - 5}" stroke="{color}" stroke-width="3"/>'
            )
            elements.append(f'<circle cx="{xpos:.2f}" cy="{y - 5}" r="5" fill="{color}"/>')
        elements.append(
            f'<text x="1020" y="{y}" text-anchor="middle">{fmt(error, 4)} / {rep["labels"]}</text>'
        )
    elements.append("</g></svg>")
    (out / "branches.svg").write_text("\n".join(elements), encoding="utf8")
    html = '<figure><a href="branches.svg"><img src="branches.svg" alt="逐例最大缩放差及文本变化"/></a><figcaption>仅列有差别的组合。虚线为 10⁻⁷，表中每个字段的量纲和工程容差另行判断。</figcaption></figure>'
    links = [
        link(f"pages/{name}.html#parents", titles[name])
        for name in dict.fromkeys(k for k, v in rows)
    ]
    html += '<div class="filelist">' + "".join(links) + "</div>"
    name = "2020_blade_root_joint"
    changed = sorted(
        {
            event[1]
            for item in comparisons.get(name, [])
            for event in item["events"]
            if event[0] == "discretization.csv"
        }
    )
    if changed:
        table = []
        links = []
        for run in (active, *refs):
            if not run["data"][name, "fem"]["ok"]:
                continue
            path = run["root"] / "src/papers" / name / "results/fem/discretization.csv"
            original = read_csv(path)
            links.append(link(rel(out, path), run["revision"][:7]))
            for no in changed:
                row = original[no - 1]
                trial = row["first_failure"] or "—"
                table.append(
                    [
                        row["frequency_Hz"],
                        row["points"],
                        row["H"],
                        row["samples"],
                        run["revision"][:7],
                        row["iteration"],
                        trial,
                        fmt(number(row["axial_um"]), 13),
                        fmt(number(row["fe_error_N"]), 4),
                        fmt(number(row["energy_error_uJ"]), 4),
                    ]
                )
        table.sort(key=lambda t: (float(t[0]), int(t[1])))
        html += (
            "<h3>迭代路径变化后，最终响应如何？</h3><p>在分区接触计算中，Anderson 首轮停滞会触发 Newton 重试。"
            + "首轮残差与最终整场力残差的量纲不同。以下只列出日志或求解方法变化的行。</p>"
        )
        html += html_table(
            [
                "频率/Hz",
                "分区",
                "H",
                "采样数",
                "提交",
                "最终方法",
                "首轮失败说明",
                "轴向幅/µm",
                "场残差/N",
                "能量差/µJ",
            ],
            table,
        )
        html += '<p class="sub">逐版原始表格　' + "　".join(links) + "</p>"
    return html
