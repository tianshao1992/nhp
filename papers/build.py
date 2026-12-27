"""Rebuild the local reader and executed notebooks from each paper's README and results.

Run python -m papers.build after installing pandoc and the notebooks extras.
This step reads existing results. Run the individual paper modules to recompute them.
"""

import argparse
import csv
import re
from html import escape
from pathlib import Path

import nbformat as nb
from nbclient import NotebookClient

from nhp.tools.pages import fragment
from papers.comparison import STUDIES, comparison_notes

ROOT = Path(__file__).resolve().parent
IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)]+\.png)\)")
LABELS = {"复算": "原模型部分复算", "方法": "方法验证", "待输入": "待补输入"}


# Small, inspectable numerical checks, separate from the full (occasionally slow) HB run.
CHECKS = {
    "2003_friction_interface": (
        "comparison",
        """chosen = [r for r in rows if r['selected'] == 'True']
print('读图容差内', sum(r['within_tolerance'] == 'True' for r in chosen), '/', len(chosen))""",
    ),
    "2003_time_domain_friction": (
        "checks",
        """print('最大力界比', max(float(r['max_ratio']) for r in rows))
print('最大网格差', max(float(r['max_abs_difference_1024_4096']) for r in rows))""",
    ),
    "2004_direct_parameters": (
        "parameters",
        "print('最大复解差', max(abs(float(r['difference'])) for r in rows))",
    ),
    "2005_response_sensitivity": (
        "comparison",
        """for r in rows:
    print(r['metric'], '论文', r['paper'], '复算', r['calculated'])""",
    ),
    "2006_direct_resonance": (
        "fig1_optimum",
        """optimum = rows[0]
print('最优预载相对偏差', f"{float(optimum['preload'])/float(optimum['paper']) - 1:.2%}")
with (results / 'fig4_backbone.csv').open(encoding='utf8') as stream:
    peaks = list(csv.DictReader(stream))
for p in peaks:
    assert float(p['amplitude']) > max(float(p['left_amplitude']), float(p['right_amplitude']))
    if float(p['drive']) == 100 and p['order'] == '1':
        print(p['observable'], '主峰', round(float(p['omega']), 6), round(float(p['amplitude']), 6))
print('两侧复核通过', len(peaks), '尖峰候选', sum(p['kind']=='corner' for p in peaks))""",
    ),
    "2007_stochastic_response": (
        "moments",
        """for key in ('mean1', 'mean2'):
    print(key, '最大均值差', max(abs(float(r[key])-float(r['mean_hb'])) for r in rows))""",
    ),
    "2008_peak_sensitivity": (
        "checks",
        "print('峰频导数最大绝对差', max(abs(float(r['domega_dp'])-float(r['fd_w'])) for r in rows))",
    ),
    "2009_peak_sensitivity": (
        "peak_sensitivity",
        "print('峰值导数最大绝对差', max(abs(float(r['dpeak_dp'])-float(r['fd_x'])) for r in rows))",
    ),
    "2009_response_robustness": (
        "derivatives",
        """for order in ('1','2'):
    errors = [float(r['g_error_scaled']) for r in rows if r['order'] == order]
    print(order, '阶导数最大缩放误差', max(errors))""",
    ),
    "2010_reduced_frf": (
        "errors",
        """for r in rows:
    if int(r['modes']) == 12 and float(r['k']) == 1e10:
        print(r['method'], '频响误差', f"{float(r['frf_relative_l2']):.2%}")""",
    ),
    "2011_flutter_energy": (
        "energy",
        "print('环面积最大偏差', max(abs(float(r['projection'])-float(r['exact'])) for r in rows))",
    ),
    "2015_symmetry_breaking": (
        "bifurcations",
        """freq = [float(r['frequency_Hz']) for r in rows]
print('最接近 13.6 Hz 的分岔点', min(freq, key=lambda x: abs(x-13.6)))""",
    ),
    "2016_periodic_stability": (
        "omega17",
        """for r in rows:
    print('c =', r['c'], '支', r['branch'], '时域谱半径', r['rho_time'])""",
    ),
    "2017_stability_sensitivity": (
        "omega17",
        "print('最大导数误差', max(float(r['max_error']) for r in rows))",
    ),
    "2018_instability_boundary": (
        "cubic_boundaries",
        """for r in rows:
    if r['branch'] == 'cusp':
        print('尖点 k₃ =', r['k3'], 'ω =', r['omega'])""",
    ),
    "2019_high_energy_rubbing": (
        "v250",
        """from math import hypot

def error(r):
    w = float(r['omega'])
    return abs(float(r['amplitude']) - 100 / hypot(40 - w*w, 0.4*w))

print('动态幅值的最大误差', max(map(error, rows)))
print('平均位移的最大误差', max(abs(float(r['mean'])+6) for r in rows))""",
    ),
}


def notebook(folder, source, kernel):
    """One numerical entry point shared by the command line and notebook."""
    first, body = source.split("\n", 1)
    setup = f"""import csv
import subprocess
import sys
from pathlib import Path

from IPython.display import Image, display

root = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / 'nhp/__init__.py').is_file())
paper = root / 'papers' / '{folder}'
results = paper / 'results'
recompute = False  # True 会重新计算并更新本篇 results，长分支可能需要数分钟
if recompute:
    subprocess.run([sys.executable, '-m', 'papers.{folder}.run'], cwd=root, check=True)"""
    cells = [
        nb.v4.new_markdown_cell(
            first + "\n\n默认读取随文计算结果。将下方开关改为 True 后从头求解。"
        ),
        nb.v4.new_code_cell(setup),
    ]
    filename, exercise = CHECKS[folder]
    cells.append(
        nb.v4.new_markdown_cell("## 读表核验\n\n以下计算使用随文保存的数值表，可在重算后重复执行。")
    )
    cells.append(
        nb.v4.new_code_cell(f"""with (results / '{filename}.csv').open(encoding='utf-8-sig', newline='') as stream:
    rows = list(csv.DictReader(stream))
print('{filename}.csv', len(rows), '行')
{exercise}""")
    )
    offset = 0
    for match in IMAGE.finditer(body):
        text = body[offset : match.start()].strip()
        if text:
            cells.append(nb.v4.new_markdown_cell(text))
        cells.append(
            nb.v4.new_code_cell(f"display(Image(filename=str(paper / '{match[2]}'), width=950))")
        )
        offset = match.end()
    if body[offset:].strip():
        cells.append(nb.v4.new_markdown_cell(body[offset:].strip()))
    book = nb.v4.new_notebook(cells=cells)
    for i, cell in enumerate(cells):
        cell.id = f"section-{i:02}"
    client = NotebookClient(
        book,
        kernel_name=kernel,
        timeout=180,
        record_timing=False,
        resources={"metadata": {"path": str(ROOT / folder)}},
    )
    client.execute()
    book.metadata.kernelspec = {
        "display_name": "Python 3 (ipykernel)",
        "name": "python3",
        "language": "python",
    }
    nb.validate(book)
    nb.write(book, ROOT / folder / "notebook.ipynb")


def render(folder, markdown):
    """Local MathML keeps formulae readable without a CDN or a running server."""

    def link(match):
        attr, url = match.groups()
        if not url.startswith(("http:", "https:", "#")):
            url = folder + "/" + url
        return f'{attr}="{url}"'

    html = re.sub(r'(src|href)="([^"]+)"', link, fragment(markdown))
    # Pandoc IDs are only unique within a given paper. Remove their empty
    # line-number links as well, so they cannot switch the selected article.
    html = re.sub(r'<a href="#cb\d+-\d+" aria-hidden="true" tabindex="-1"></a>', "", html)
    return re.sub(r' id="[^"]+"', "", html)


def build(*, books=False, kernel="python3"):
    with (ROOT / "catalog.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    cases = {s.folder: s for s in STUDIES}
    index = [
        f"""# 论文复算与逐图对照 / Papers

[按图号阅读](index.html) · [文献与 DOI 索引](catalog.csv) · [Petrov 理论导读](../docs/petrov.md) · [八叶盘模型与单位](../docs/disk_contact.md) · [返回项目](../README.md)

共 31 条文献记录，包括 30 条 Petrov 系列和 [Wang 等（2022）四自由度孤立环](2022_cubic_isola/README.md)。10 项部分复算原模型，7 项核验方法，14 项列出缺失输入。会议和期刊的重复内容只计一次证据。

**从一篇论文开始。** [2006 共振峰](2006_direct_resonance/README.md)的 @run.py@ 复算论文小模型，@fem.py@ 用独立八叶盘检验受迫峰轨迹。全部 {len(cases)} 篇 Petrov 文献都有独立有限元入口，@comparison.csv@ 逐项列出原图号、本例子图、观测量、趋势和差别。即使替代模型完成，原模型缺少输入时仍标为「待输入」。图号与页码采用本地文献版本。2018 年微滑、2019 年静力统计及高能碰摩、2022 年 ContaDyn 的定位依据全文缓存，未逐页目视核对。

~~~bash
python -m pip install -e ".[fem,demo,notebooks]"
python -m papers.2022_cubic_isola.run
python -m papers.2006_direct_resonance.run
python -m papers.fem --download --paper 2006_direct_resonance
~~~

在仓库根目录运行。最后一条校验并缓存公开网格，只算选定论文的有限元替代算例。打开该篇 @results/fem/index.html@ 查看本机图表。把命令中的 @--paper 2006_direct_resonance@ 去掉即独立运行全部 {len(cases)} 篇，另生成汇总页 @papers/results/index.html@。原模型数据在各篇 @results/@。新生成的计算结果和原文页均保留在本机。

**并排查看原图。** 如持有对应版本的 PDF，可安装 Poppler，运行 @python -m papers.source_pages 2006_direct_resonance path/to/paper.pdf@，再执行 @python -m papers.fem --report --paper 2006_direct_resonance@。页码从 PDF 文件第一页起计。比较前请核对版本，页序不同时以图号为准。没有 PDF 时仍可阅读图号、趋势与计算图。

@python -m papers.build@ 刷新公开索引和网页，不运行数值求解。加 @--books@ 可由已有原模型数据重建 Petrov 计算笔记。Wang 算例的 Notebook 手写并直接执行求解。@python -m docs.build_pages@ 生成与 Markdown 相邻的 HTML。

| 论文与说明 | 原模型范围 | 图号或所需输入 | 计算与对照 |
|---|---|---|---|""".replace("@", chr(96))
    ]
    links, articles = [], []
    for row in rows:
        folder, title, kind = row["folder"], row["title"], row["kind"]
        year = folder[:4]
        key = row["key"]
        source = (ROOT / folder / "README.md").read_text(encoding="utf-8-sig")
        actions = f'<a href="https://doi.org/{row["doi"]}">原文 DOI ↗</a>'
        docs = []
        if kind != "待输入":
            if books and folder in CHECKS:
                print("Notebook", folder, flush=True)
                notebook(folder, source, kernel)
            docs.extend([("原算例", "run.py"), ("Notebook", "notebook.ipynb")])
            if folder in CHECKS:
                docs.append(("数据", "results/"))
        extra = ""
        if folder in cases:
            docs.extend([("叶冠", "fem.py"), ("逐图对照", "comparison.csv")])
            extra = comparison_notes(cases[folder])
        entry = " · ".join(f"[{name}]({folder}/{file})" for name, file in docs) or "—"
        actions += "".join(f'<a href="{folder}/{file}">{name}</a>' for name, file in docs)
        index.append(
            f"| [{year} {title}]({folder}/README.md) | {kind} | {row['scope']} | {entry} |"
        )
        links.append(
            f'<a href="#{key}" data-kind="{kind}" data-fem="{int(folder in cases)}" data-search="{folder} {key} {row["doi"]}">'
            f"<small>{year}</small><span>{escape(title)}</span><b>{kind}</b></a>"
        )
        articles.append(
            f'<article hidden id="{key}"><header>{year} · {LABELS[kind]} · {key}</header>'
            f'<div class="actions">{actions}</div>{render(folder, source)}{extra}</article>'
        )
    page = (ROOT / "reader.html.in").read_text(encoding="utf8")
    page = page.replace("{{papers}}", "\n".join(links)).replace("{{content}}", "\n".join(articles))
    (ROOT / "index.html").write_text(page, encoding="utf8")
    (ROOT / "README.md").write_text("\n".join(index) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--books", action="store_true", help="Regenerate the Petrov notebooks")
    build(books=parser.parse_args().books)
