"""Rebuild the local reader and executed notebooks from each paper's README and results.

Run python -m examples.build after installing pandoc and the notebooks extras.
This step reads existing results. Run the individual paper modules to recompute them.
"""

import csv
import re
import subprocess
from html import escape
from pathlib import Path

import nbformat as nb
from nbclient import NotebookClient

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
paper = root / 'examples' / '{folder}'
results = paper / 'results'
recompute = False  # True 会重新计算并更新本篇 results，长分支可能需要数分钟
if recompute:
    subprocess.run([sys.executable, '-m', 'examples.{folder}.run'], cwd=root, check=True)"""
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
    html = subprocess.run(
        ["pandoc", "--from=gfm+tex_math_dollars", "--to=html5", "--mathml", "--wrap=none"],
        input=markdown,
        encoding="utf8",
        capture_output=True,
        check=True,
    )
    if html.stderr:
        print(folder, html.stderr)

    def link(match):
        attr, url = match.groups()
        if not url.startswith(("http:", "https:", "#")):
            url = folder + "/" + url
        return f'{attr}="{url}"'

    fragment = re.sub(r'(src|href)="([^"]+)"', link, html.stdout)
    # Pandoc IDs are only unique within a given paper.
    return re.sub(r' id="[^"]+"', "", fragment)


def build(*, books=True, kernel="python3"):
    with (ROOT / "catalog.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    index = [
        """# Petrov 论文复算

[离线阅读全部结果](index.html) · [文献与 DOI 索引](catalog.csv) · [理论导读](../docs/petrov.md) · [返回项目](../README.md)

**[八叶盘叶冠摩擦专题](shroud/README.md)** · [Notebook](shroud/notebook.ipynb)　18 篇论文共用一个独立有限元模型，按接触、共振、稳定性、失谐和分布接触逐项对照。专题只作定性比较，原模型的复算范围保持不变。

收录 30 条文献记录，其中 9 项部分复算原模型、7 项核验方法、14 项列出待补输入。会议和期刊的重复内容不作为独立证据。**复算**表示原模型至少有一项可计算，范围见每篇说明。**方法**使用独立小模型或只核验一个物理分量。**待输入**列出原文算例、核验关系及缺失的原始数据。

在仓库根目录执行 §python -m examples.2003_friction_interface.run --jobs 4§，其他论文将目录名代入 §python -m examples.<目录名>.run§。重新计算会更新本篇的 §results/§，与 §demo/results/§ 分开。Notebook 默认查看已算数据，将 §recompute§ 设为 §True§ 可完整复算。个别分支耗时较长，建议限制 BLAS 和 OpenMP 线程数。

网页与 Notebook 共用各目录的 README。需要刷新时安装 Pandoc 和 §pip install -e ".[demo,notebooks]"§，执行 §python -m examples.build§，该命令只读取已有数值结果。

| 论文与说明 | 范围 | 图号或所需输入 | 入口 |
|---|---|---|---|""".replace("§", chr(96))
    ]
    links, articles = [], []
    for row in rows:
        folder, title, kind = row["folder"], row["title"], row["kind"]
        year = folder[:4]
        key = row["key"]
        source = (ROOT / folder / "README.md").read_text(encoding="utf-8-sig")
        actions = f'<a href="https://doi.org/{row["doi"]}">原文 DOI ↗</a>'
        entry = "—"
        if kind != "待输入":
            if books:
                print("Notebook", folder, flush=True)
                notebook(folder, source, kernel)
            docs = [("脚本", "run.py"), ("Notebook", "notebook.ipynb"), ("数据", "results/")]
            entry = " · ".join(f"[{name}]({folder}/{file})" for name, file in docs)
            actions += "".join(f'<a href="{folder}/{file}">{name}</a>' for name, file in docs)
        index.append(
            f"| [{year} {title}]({folder}/README.md) | {kind} | {row['scope']} | {entry} |"
        )
        links.append(
            f'<a href="#{key}" data-kind="{kind}" data-search="{folder} {key} {row["doi"]}">'
            f"<small>{year}</small><span>{escape(title)}</span><b>{kind}</b></a>"
        )
        articles.append(
            f'<article hidden id="{key}"><header>{year} · {LABELS[kind]} · {key}</header>'
            f'<div class="actions">{actions}</div>{render(folder, source)}</article>'
        )
    page = (ROOT / "reader.html.in").read_text(encoding="utf8")
    page = page.replace("{{papers}}", "\n".join(links)).replace("{{content}}", "\n".join(articles))
    (ROOT / "index.html").write_text(page, encoding="utf8")
    (ROOT / "README.md").write_text("\n".join(index) + "\n", encoding="utf8")


if __name__ == "__main__":
    build()
