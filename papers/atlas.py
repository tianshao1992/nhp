"""Generate offline Chinese case pages from verified local replay receipts."""

import csv
import os
from argparse import ArgumentParser
from html import escape
from pathlib import Path
from urllib.parse import quote

from .atlas_audit import compare_fem, fmt, read_csv, verify
from .atlas_cases import FEM, RUN
from .atlas_readout import readout
from .atlas_run import require, save

KINDS = {"复算": "部分原模型", "方法": "方法核验", "待输入": "原模型缺输入"}
CSS = """
:root{--ink:#122b40;--gray:#506477;--main:#08685c;--rule:#dce2e7;--paper:#fff;
--soft:#edf5f2;--warn:#954517;--hot:#faeee2}
*{box-sizing:border-box}body{margin:0;background:#f7f8f9;color:var(--ink);
font:16px/1.75 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1170px;margin:auto;padding:28px 4% 64px}header,nav,footer,.filelist,.filters{
display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,footer{justify-content:space-between;border-block:1px solid var(--rule);padding:12px 0}
header{border-top:4px solid var(--ink)}
a{color:var(--main);text-decoration-thickness:1px;text-underline-offset:4px}
a:hover{color:#8f4114}a:focus-visible,input:focus-visible,select:focus-visible{
outline:3px solid #c07731;outline-offset:3px}
h1,h2,h3{line-height:1.36;letter-spacing:-.02em;margin:0 0 .55em}
h1{font-size:clamp(1.75rem,4vw,2.8rem);font-weight:660}h2{font-size:clamp(1.4rem,2.5vw,1.88rem)}
h3{font-size:1.1rem;margin-top:1.65em}p{margin:.8em 0}small,.sub,figcaption,footer{font-size:.9rem;color:var(--gray)}
article{margin:28px 0 0}section{background:var(--paper);padding:26px 3%;margin:22px 0;
border:1px solid var(--rule);border-top:3px solid var(--main);scroll-margin-top:16px}
#fem{border-top-color:#2862a3}section>p{max-width:62em}.label{display:inline-block;padding:2px 9px;
border-radius:3px;font-size:.84rem;background:var(--soft);color:var(--main);font-weight:600}
#fem .label{background:#e7eef9;color:#224c86}.kind-待输入,.warn{background:var(--hot);color:var(--warn)}
.warn,.note,.formula{padding:12px 16px}.note{border-left:3px solid var(--main);background:var(--soft)}
.formula{background:#f3f5f7;font-size:1.14rem;text-align:center;
font-family:Cambria,"Microsoft YaHei",serif;overflow-wrap:anywhere}
.numbers{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:1px;
background:var(--rule);border:1px solid var(--rule);margin:1.5em 0}
.cell{display:flex;flex-direction:column;justify-content:space-between;padding:14px 18px;
background:white;line-height:1.5;color:var(--gray);font-size:.9rem}
.cell b{font-size:1.6rem;line-height:1.5;letter-spacing:-.03em;font-weight:600;color:var(--ink)}
.cell a{font-size:.86rem;overflow-wrap:anywhere}
figure{margin:15px 0}img{width:100%;display:block;background:white}
figcaption{text-align:center;margin:8px 0 20px}
details{margin:1em 0}summary{cursor:pointer;font-weight:600;color:var(--main)}
.scroller{max-width:100%;overflow:auto;border:1px solid var(--rule)}
table{border-collapse:collapse;width:100%;font-size:.9rem;background:white;line-height:1.5}
th,td{padding:10px 11px;white-space:nowrap;text-align:right;border-bottom:1px solid var(--rule)}
th:first-child,td:first-child,.left td,.left th{text-align:left}
th{background:#eaf0f4;color:#233d54;font-weight:600}
tr:nth-child(even) td{background:#f9fafb}tr:hover td{background:#f1f6f5}
pre{white-space:pre-wrap;word-break:break-all;line-height:1.6;background:var(--ink);color:white;padding:12px 15px}
code{font-family:Consolas,monospace;font-size:.95em;overflow-wrap:anywhere}
.filelist{line-height:1.7;font-size:.89rem;margin:.65em 0}
input,select{padding:9px 12px;font:inherit;background:white;border:1px solid #9db3bf;max-width:100%}
input{flex:1;min-width:160px}.filters{margin:20px 0 14px}
.tiny{font-size:.82rem;color:var(--gray)}
@media(max-width:560px){main{padding:14px 3.5% 48px}body{font-size:15px}
section{padding:18px 4%}.numbers{grid-template-columns:1fr 1fr}.cell{padding:10px}.cell b{font-size:1.18rem}}
@media print{body,section{background:white}main{padding:0}.filters{display:none}
figure,table,.numbers,.formula{break-inside:avoid}a{color:inherit}pre{color:#111;background:#eee}.scroller{overflow:visible}}
"""
LOOKUP = """
const q=document.getElementById('find'), s=document.getElementById('kind');
function refresh(){
  const term=q.value.toLowerCase().trim();
  let n=0;
  for (const row of document.querySelectorAll('#catalog tbody tr')){
    row.hidden=!(row.textContent.toLowerCase().includes(term) && (!s.value||row.dataset.kind===s.value));
    if (!row.hidden) n++;
  }
  document.getElementById('count').textContent='显示 '+n+' 篇';
}
q.addEventListener('input',refresh);s.addEventListener('change',refresh);
"""


def esc(text):
    return escape(str(text))


def link(href, label):
    return f'<a href="{esc(href)}">{esc(label)}</a>'


def rel(base, path):
    return quote(Path(os.path.relpath(path, base)).as_posix(), safe="/-._")


def website(title, head, body, foot):
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(title)} · NHP 数值实验</title><style>{CSS}</style></head>
<body><main><header>{head}</header>{body}<footer>{foot}</footer></main></body></html>
"""


def html_table(headers, rows, style=""):
    heading = "".join(f'<th scope="col">{esc(x)}</th>' for x in headers)
    body = "".join("<tr>" + "".join(f"<td>{esc(x)}</td>" for x in row) + "</tr>" for row in rows)
    return (
        f'<div class="scroller"><table class="{style}"><thead><tr>{heading}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>"
    )


def markdown_table(headers, rows):
    def line(row):
        return "| " + " | ".join(str(x).replace("|", r"\|") for x in row) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *map(line, rows)])


def cell(caption, value, source=""):
    return f'<div class="cell"><span>{esc(caption)}</span><b>{esc(value)}</b>{source}</div>'


def role(paper, mode):
    return KINDS[paper["kind"]] if mode == "run" else "独立八叶盘类比"


def stage(root, base, paper, mode, item):
    """Produce both formats from the same verified sample and statistics."""
    name = paper["folder"]
    tag = role(paper, mode)
    note = (RUN if mode == "run" else FEM)[name]
    path = root / "src/papers" / name
    results = path / "results"
    if mode == "fem":
        results /= "fem"
    command = "python -m " + " ".join(item["args"])
    script = rel(base, path / f"{mode}.py")
    evidence = rel(base, root / "logs" / f"{name}.{mode}.json")
    log = rel(base, root / "logs" / f"{name}.{mode}.log")
    secs = f"{item['seconds']:.3f} s"
    status = "运行完成" if item["ok"] else "运行异常"
    html = f"""<section id="{mode}"><p><span class="label">{tag}</span>
    <span class="sub">　{status} · {secs} · {link(script, "源码")} ·
    {link(evidence, "回执")} · {link(log, "日志")}</span></p>
    <h2>{esc(note.question)}</h2>
    <p>{esc(note.experiment)}</p><p class="formula">{esc(note.formula)}</p>"""
    md = [
        f"## {tag} · {note.question}",
        f"{status}，{secs}。[源码]({script}) · [回执]({evidence}) · [日志]({log})",
        note.experiment,
        note.formula,
    ]
    if item["ok"]:
        result, sources = readout(name, mode, results)
        html += (
            f'<p class="note"><b>本次观察　</b>{esc(result)}</p><p class="tiny">取数　'
            + "　".join(link(rel(base, results / x), x) for x in sources)
            + "</p>"
        )
        md.append(
            "**本次观察**　"
            + result
            + "　"
            + " · ".join(f"[{x}]({rel(base, results / x)})" for x in sources)
        )
        cells = []
        metrics = []
        for m in item["metrics"]:
            file = m["table"] + ".csv"
            href = rel(base, results / file)
            value = fmt(m["value"])
            cells.append(cell(m["label"], value, link(href, file)))
            metrics.append([m["label"], value, f"[{file}]({href})"])
        html += '<div class="numbers">' + "".join(cells) + "</div>"
        md.append(markdown_table(["本次核对量", "数值", "来源"], metrics))

        def picture(filename):
            return rel(base, results / filename)

        figure = note.figure + ".png"
        href = picture(figure)
        description = f"{paper['title']} · {tag} · {figure}"
        html += f"""<figure><a href="{href}"><img src="{href}" alt="{esc(description)}"></a>
        <figcaption>{esc(description)}　点击查看原尺寸计算图</figcaption></figure>"""
        md.append(f"![{description}]({href})")
        others = sorted(x for x in item["files"] if x.endswith(".png") and x != figure)
        if others:
            html += f"<details><summary>其余 {len(others)} 张本次计算图</summary>"
            for image in others:
                src = picture(image)
                html += (
                    f'<figure><a href="{src}"><img loading="lazy" src="{src}" '
                    f'alt="{esc(tag + " · " + image)}"></a><figcaption>{esc(image)}</figcaption></figure>'
                )
            html += "</details>"
            md.append("补充图　" + " · ".join(f"[{x}]({picture(x)})" for x in others))
        summary = note.table + ".csv"
        how = f"共 {item['count']:,} 行"
        if len(item["sample"]) < item["count"]:
            how += f"，按文件顺序等距展示 {len(item['sample'])} 行"
        how += "。行号从首条数据算起。"
        html += f'<h3>数值对照</h3><p class="sub">{link(rel(base, results / summary), summary)}　{how}</p>'
        html += html_table(item["header"], item["sample"])
        md += [
            f"### 数值对照　[{summary}]({rel(base, results / summary)})",
            how,
            markdown_table(item["header"], item["sample"]),
        ]
        notes = []
        if any(m["op"] == "scaled" for m in item["metrics"]):
            notes.append("差分缩放差取 |解析 − 差分| / (1 + |解析|) 的最大值，只计成对复核的行。")
        if any("—" in row for row in item["sample"]):
            notes.append("破折号表示原表未给该量，未填零。")
        if mode == "run":
            notes.append("无单位的力和位移数值沿用原算例的量纲约定，不与八叶盘的 µm 和 N 混算。")
        html += f'<p class="sub">{esc("".join(notes))}</p>'
        md += notes
        tables = sorted(f for f in item["files"] if f.endswith(".csv"))
        html += '<details><summary>本次计算表 · CSV</summary><div class="filelist">'
        html += "".join(link(rel(base, results / x), x) for x in tables)
        html += "</div></details>"
        md.append("全部表格　" + " · ".join(f"[{x}]({rel(base, results / x)})" for x in tables))
    else:
        warning = f"进程退出码 {item['exit_code']}。未将不完整结果计入定量对照。"
        html += f'<p class="warn">{esc(warning)}</p>'
        md.append(warning)
    html += f'<p class="note">{esc(note.boundary)}</p><h3>复算命令</h3><pre><code>{esc(command)}</code></pre>'
    md += ["**范围与误差**　" + note.boundary, f"~~~bash\n{command}\n~~~"]
    if mode == "fem":
        prerequisite = (
            "需先在本地准备经 SHA-256 校验的 NDCSI4-2018 公开 H8 网格。"
            "若尚未缓存且允许联网，可在本条命令末尾加 --download。"
        )
        html += f'<p class="sub">{prerequisite}</p>'
        md.append(prerequisite)
    return html + "</section>", "\n\n".join(md)


def parent_block(details):
    if not details:
        return "", ""
    heading = (
        "同一八叶盘算例在两个父版本上的复核" if len(details) == 2 else "同一八叶盘算例的跨版本复核"
    )
    headers = ["参照提交", "CSV 数", "数据行", "最大缩放差", "超过 10⁻⁷", "文本差异"]
    rows = []
    changes = []
    excerpts = []
    for item in details:
        rev = item["revision"][:7]
        worst = item["worst"]
        rows.append(
            [rev, item["tables"], f"{item['rows']:,}", fmt(worst[0]), item["large"], item["labels"]]
        )
        if worst[1]:
            excerpts.append(
                f"{rev} 的最大差异位于 {worst[1]} 第 {worst[2]} 条的 "
                f"{worst[3]}，合并版 {worst[4]}，参照版 {worst[5]}。"
            )
        changes += [[rev, *x] for x in item["events"]]
    method = (
        "逐个文件按行号、列名比较两个版本的原始 CSV。数值筛查量为 "
        "|a − b| / (1 + max(|a|, |b|))。10⁻⁷ 用于定位需复查的单元，对应的物理误差需按各列单位和量级分别判断。"
        "表中行数包含同工况的不同观测，只有各版都运行的八叶盘部分参与比较。"
    )
    html = f'<section id="parents"><h2>{heading}</h2><p>{method}</p>' + html_table(headers, rows)
    md = [f"## {heading}", method, markdown_table(headers, rows)]
    for x in excerpts:
        html += f'<p class="sub">{esc(x)}</p>'
        md.append(x)
    if changes:
        names = ["参照", "文件", "数据行", "列", "合并版", "参照版"]
        html += "<h3>文本变化示例</h3>" + html_table(names, changes, "left")
        md.append(markdown_table(names, changes))
    return html + "</section>", "\n\n".join(md)


def article(base, papers, i, active, details):
    row = papers[i]
    name = row["folder"]
    rev = active["revision"]
    kind = KINDS[row["kind"]]
    title = f"{name[:4]} · {row['title']}"
    doi = "https://doi.org/" + row["doi"]
    nav = "<nav>" + link("../index.html", "全部论文") + link(name + ".md", "Markdown") + "</nav>"
    head = f"<b>NHP　/　论文算例　{i + 1:02d} / {len(papers)}</b>{nav}"
    warning = (
        "原模型尚缺必要输入。以下独立实验仅检验其中一个物理问题。"
        if row["kind"] == "待输入"
        else "本例检验求解方法，尺度与结构输入沿用自设模型。"
        if row["kind"] == "方法"
        else "复算仅覆盖列出的方程、参数和图表。"
    )
    topic = ("仍需补齐" if row["kind"] == "待输入" else "对照范围") + "　" + row["scope"]
    html = f"""<article><span class="label kind-{row["kind"]}">{kind}</span>
        <p class="sub">{esc(row["key"])}　·　{link(doi, "文献 DOI")}　·　{link(rel(base, active["root"] / "plan.json"), "代码版本 " + rev[:7])}</p>
        <h1>{esc(title)}</h1><p>{esc(topic)}</p><p class="sub">{warning}</p>"""
    navlinks = []
    md = [f"# {title}", f"**{kind}**　[{row['key']}]({doi})　·　合并版 {rev[:7]}", topic, warning]
    if active.get("previous"):
        anchor = "run" if (name, "run") in active["data"] else "fem"
        navlinks.append(link(f"../history.html#{name}-{anchor}", "前后回归"))
        md.append(f"[前后回归](../history.html#{name}-{anchor})")
    bodies = []
    for mode in ("run", "fem"):
        item = active["data"].get((name, mode))
        if item is None:
            continue
        navlinks.append(link("#" + mode, role(row, mode)))
        section, text = stage(active["root"], base, row, mode, item)
        bodies.append(section)
        md.append(text)
    studies = active.get("studies", {}).get(name, [])
    if studies:
        navlinks.append(link("#studies", "扩展研究"))
        navigation = "".join(link("../extensions/" + k + ".html", label) for k, label in studies)
        bodies.append(
            '<section id="studies"><h2>延伸问题</h2><div class="filelist">'
            + navigation
            + "</div></section>"
        )
        md.append(
            "## 延伸问题\n\n"
            + "\n".join(f"- [{label}](../extensions/{k}.html)" for k, label in studies)
        )
    if details:
        navlinks.append(link("#parents", "父版本对照"))
        section, text = parent_block(details)
        bodies.append(section)
        md.append(text)
    html += "<nav>" + "".join(navlinks) + "</nav>" + "".join(bodies) + "</article>"
    prev = papers[i - 1]["folder"] + ".html"
    nxt = papers[(i + 1) % len(papers)]["folder"] + ".html"
    foot = link(prev, "← 上一篇") + link("../index.html", "完整目录与环境") + link(nxt, "下一篇 →")
    provenance = (
        "在对应版本的仓库根目录执行命令。各进程数值库设为单线程，未启用 CUDA。"
        "单次进程时间包含解释器、计算与绘图，不能据此做硬件排名。"
    )
    html += f'<p class="sub">{provenance}</p>'
    md += [provenance, "[返回论文目录](../index.html)"]
    (base / f"{name}.html").write_text(website(title, head, html, foot), encoding="utf8")
    (base / f"{name}.md").write_text("\n\n".join(md) + "\n", encoding="utf8")


def primary_page(out, papers, active, refs, comparisons):
    records = active["data"]
    rev = active["revision"]
    done = sum(r["ok"] for r in records.values())

    def computed(mode):
        return sum(r["ok"] for (_, m), r in records.items() if m == mode)

    plots = sum(
        k.endswith(".png") for value in records.values() if value["ok"] for k in value["files"]
    )
    stats = (
        ("论文记录", len(papers)),
        ("完成的计算入口", f"{done} / {len(records)}"),
        ("八叶盘类比", computed("fem")),
        ("本次计算图", plots),
    )
    title = "从文献方程到叶盘响应"
    menu = f"""<b>NHP　/　论文实验室</b>
    <nav>{link("coverage.csv", "入口清单")}{link(rel(out, active["root"] / "plan.json"), "固定输入")}
    {link(rel(out, active["root"] / "platform.json"), "运行环境")}</nav>"""
    html = f"""<article><p class="sub">CPU　·　合并快照 {esc(rev[:7])}　·　离线图文</p>
    <h1>{title}</h1>
    <p>逐篇保留文献可核查的输入，再用独立八叶盘研究其中一个问题。可以从给定参数、图号和误差定义追到每次运行的图、数据与日志。</p>
    <div class="numbers">{"".join(cell(x, y) for x, y in stats)}</div>"""
    extra_links = []
    if active.get("previous"):
        extra_links.append(link("history.html", "修复前后逐案例对照"))
    if active.get("studies"):
        n_studies = sum(len(x) for x in active["studies"].values())
        extra_links.append(link("extensions/index.html", f"扩展研究 · {n_studies} 项"))
    if extra_links:
        html += "<nav>" + "".join(extra_links) + "</nav>"
    counts = {k: sum(r["kind"] == k for r in papers) for k in KINDS}
    html += f"""<p class="note">按现有输入，{counts["复算"]} 篇可部分复算原模型，{counts["方法"]} 篇验证方法，
    {counts["待输入"]} 篇仍缺原始结构或测量数据。后者仅列出类比实验。相互关联的会议稿和期刊版不能当成两份独立试验证据。</p>
    <div class="filters"><input id="find" type="search" placeholder="按年份、中文题名或英文目录搜索" aria-label="筛选论文">
    <select id="kind" aria-label="按证据类型筛选"><option value="">全部范围</option>
    {"".join(f'<option value="{k}">{v}</option>' for k, v in KINDS.items())}</select>
    <span id="count" aria-live="polite" class="sub">显示 {len(papers)} 篇</span></div>
    <div class="scroller"><table class="left" id="catalog"><thead>
    <tr><th scope="col">年份与主题</th><th scope="col">原模型范围</th><th scope="col">专项入口</th>
    <th scope="col">叶盘实验</th><th scope="col">Markdown</th></tr></thead><tbody>"""
    for row in papers:
        name = row["folder"]
        page = f"pages/{name}.html"

        def stage_link(mode):
            rec = records.get((name, mode))
            if not rec:
                return "—"
            return link(page + "#" + mode, "图表与数据" if rec["ok"] else "查看失败")

        html += (
            f'<tr data-kind="{row["kind"]}"><td>{link(page, name[:4] + " · " + row["title"])}'
            f'<br><span class="tiny">{esc(name)}</span></td>'
            f'<td><span class="label kind-{row["kind"]}">{KINDS[row["kind"]]}</span></td>'
            f"<td>{stage_link('run')}</td><td>{stage_link('fem')}</td>"
            f"<td>{link('pages/' + name + '.md', '技术笔记')}</td></tr>"
        )
    html += "</tbody></table></div>"
    if refs:
        sums = []
        for ref in refs:
            recs = [
                v
                for items in comparisons.values()
                for v in items
                if v["revision"] == ref["revision"]
            ]
            fields = [sum(r[k] for r in recs) for k in ("tables", "rows", "large", "labels")]
            sums.append(
                [
                    link(rel(out, ref["root"] / "plan.json"), ref["revision"][:7]),
                    len(recs),
                    *fields,
                    fmt(max((r["worst"][0] for r in recs), default=0)),
                ]
            )
        html += '<section id="parents"><h2>同一输入跨版本复核</h2>'
        html += (
            "<p>每个版本从空输出目录重算八叶盘算例，再按行列对比。跨版本只比较重新生成的 CSV，"
            "不把计时变化、图像像素或解支顺序直接当作精度结论。</p>"
        )
        html += html_table(
            ["参照提交", "共同算例", "CSV", "行数", "数值筛查超限", "文本差异", "最大缩放差"],
            [[r["revision"][:7], *x[1:]] for r, x in zip(refs, sums, strict=True)],
        )
        html += (
            f'<p class="sub">筛查量 |a − b| / (1 + max(|a|, |b|))，阈值 10⁻⁷。'
            f"各版输入　{'　'.join(x[0] for x in sums)}　·　{link('comparisons.json', '逐例差异摘要')}</p>"
        )
        from .atlas_history import branch_chart

        html += branch_chart(out, active, refs, papers, comparisons)
        html += "</section>"
    env = active["platform"]
    versions = "　·　".join(f"{esc(k)} {esc(v)}" for k, v in env["versions"].items())
    html += f"""<section><h2>怎样复核</h2><p>在仓库根目录按各篇命令重算。八叶盘统一使用
    NDCSI4-2018 公开 H8 输入。图表从本次隔离目录读取，逐个核对源码、输入、日志和输出摘要。
    脚本完成只表示进程成功且产生了输出。误差、分支稳定性和与文献的一致程度须查看每一篇。</p>
    <p>每项时间来自一次新启动的进程，包含解释器初始化、求解、写表和绘图。运行前核对数值库的单线程设置，隐藏 CUDA 设备。计时未做重复统计。</p>
    <p class="sub">{esc(env["os"])}　·　Python {esc(env["python"].split()[0])}<br>{versions}</p>
    <p class="tiny"><code>{rev}</code></p></section></article><script>{LOOKUP}</script>"""
    return website(title, menu, html, link("metrics.json", "逐项统计与字段定义"))


def build(out, run, references=(), *, previous=None, experiments=None, experiment_references=()):
    out = Path(out).resolve()
    active = verify(run)
    refs = [verify(p) for p in references]
    require(active["scope"] == "all", "The main atlas requires the complete run")
    require(
        len({r["revision"] for r in [active, *refs]}) == len(refs) + 1,
        "Duplicate baseline revision",
    )
    for r in refs:
        require(
            r["scope"] in ("fem", "all") and r["platform"] == active["platform"],
            "Reference needs the same single-thread environment and FEM inputs",
        )
    for r in [active, *refs]:
        require(
            r["root"].is_relative_to(out) and r["root"] != out,
            "All runs must be children of the atlas directory",
        )
    if previous:
        from .atlas_history import history

        earlier = verify(previous)
        history(out, active, earlier)
        active["previous"] = True
    require(experiments or not experiment_references, "Missing active experiments")
    if experiments:
        from .atlas_audit import load
        from .atlas_studies import studies

        checked = {r["revision"]: r for r in refs}
        if previous:
            checked[earlier["revision"]] = earlier
        pairs = []
        for candidate in experiment_references:
            directory = Path(candidate).resolve()
            require(
                directory.is_relative_to(out) and directory != out,
                "Reference batch must be inside atlas",
            )
            revision = load(directory / "inputs/plan.json")["revision"]
            require(
                revision in checked and revision != active["revision"],
                "Missing or duplicate reference run",
            )
            pairs.append((directory, checked.pop(revision)))
        active["studies"] = studies(out, active, Path(experiments).resolve(), references=pairs)
    pages = out / "pages"
    pages.mkdir(exist_ok=True)
    catalog = read_csv(active["root"] / "src/papers/catalog.csv")
    coverage = []
    quantities = {}
    comparisons = {}
    for i, paper in enumerate(catalog):
        name = paper["folder"]
        items = []
        for mode in ("run", "fem"):
            key = (name, mode)
            item = active["data"].get(key)
            if not item:
                continue
            url = f"pages/{name}.html#{mode}"
            receipt = rel(out, active["root"] / "logs" / f"{name}.{mode}.json")
            coverage.append(
                [
                    name,
                    paper["title"],
                    role(paper, mode),
                    mode,
                    "ok" if item["ok"] else "failed",
                    f"{item['seconds']:.3f}",
                    active["revision"],
                    url,
                    receipt,
                ]
            )
            quantities[f"{name}.{mode}"] = item.get("metrics", [])
            if mode == "fem" and item["ok"]:
                for ref in refs:
                    if ref["data"][key]["ok"]:
                        items.append(compare_fem(active, ref, name))
        if items:
            comparisons[name] = items
        article(pages, catalog, i, active, items)
    with (out / "coverage.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "folder",
                "title",
                "scope",
                "mode",
                "process",
                "seconds",
                "revision",
                "page",
                "receipt",
            ]
        )
        writer.writerows(coverage)
    save(out / "metrics.json", {"revision": active["revision"], "cases": quantities})
    if refs:
        save(out / "comparisons.json", comparisons)
    (out / "index.html").write_text(
        primary_page(out, catalog, active, refs, comparisons), encoding="utf8"
    )
    print(f"{len(catalog)} papers, {len(coverage)} entry points, {len(comparisons)} compared")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument(
        "--output", type=Path, required=True, help="Dedicated directory containing the clean runs"
    )
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--reference", action="append", default=[], type=Path)
    p.add_argument("--previous", type=Path, help="A complete earlier replay, including failures")
    p.add_argument("--experiments", type=Path, help="A completed atlas_experiments directory")
    p.add_argument(
        "--experiment-reference",
        type=Path,
        action="append",
        default=[],
        help="Completed peer experiments with the same jobs and a matching --reference or --previous",
    )
    opts = p.parse_args()
    build(
        opts.output,
        opts.run,
        opts.reference,
        previous=opts.previous,
        experiments=opts.experiments,
        experiment_references=opts.experiment_reference,
    )


if __name__ == "__main__":
    main()
