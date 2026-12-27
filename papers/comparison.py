"""离线导读 / Assemble only declared plots and tables. No solver or network required."""

import csv
from base64 import b64encode
from html import escape
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent
MARK = "## 八叶盘叶冠扩展 · "


class Study(NamedTuple):
    folder: str
    figures: str
    tables: str

    @property
    def module(self):
        return f"papers.{self.folder}.fem"

    def notes(self):
        text = (ROOT / self.folder / "README.md").read_text(encoding="utf8")
        title, source, finding, _ = text.split(MARK)[1].split("\n\n", 3)
        return title, source, finding


# 每篇独立运行 / Group by physical question in the reader.
STUDIES = (
    Study("2010_reduced_frf", "geometry convergence", "geometry frf convergence"),
    Study(
        "2003_friction_interface", "friction cycles", "friction_peaks friction_frf contact cycles"
    ),
    Study("2004_direct_parameters", "parameters", "parameters"),
    Study("2006_direct_resonance", "backbone", "backbone sweeps"),
    Study("2011_multiparametric_peaks", "optimum refinement", "optimum grid refinement"),
    Study("2011_flutter_energy", "energy", "energy"),
    Study("2014_flutter_sensitivity", "flutter", "flutter sensitivity work"),
    Study("2005_response_sensitivity", "sensitivity", "sensitivity"),
    Study("2008_peak_sensitivity", "peak_derivatives", "peak_derivatives"),
    Study("2009_peak_sensitivity", "branches", "branches crossings"),
    Study(
        "2016_periodic_stability",
        "stability crosscheck",
        "stability verification convergence crosscheck",
    ),
    Study("2017_stability_sensitivity", "sensitivity", "sensitivity"),
    Study("2018_instability_boundary", "boundary", "boundary"),
    Study("2001_worst_mistuning", "worst", "worst worst_blades"),
    Study("2004_mistuned_contacts", "mistuning", "mistuning"),
    Study("2017_mistuning_sensitivity", "sensitivity", "sensitivity"),
    Study("2007_stochastic_response", "stochastic", "stochastic quadrature preload"),
    Study("2009_response_robustness", "robustness", "robustness perturbations differences"),
    Study("2019_anisotropic_response", "distributed", "distributed"),
    Study("2022_contadyn_validation", "drive", "drive onset"),
    Study("2003_time_domain_friction", "transient", "transient refinement"),
    Study("2012_friction_measurement", "identification", "loop identification frf"),
    Study("2018_microslip_damping", "damping", "damping cycle"),
    Study("2020_blade_root_joint", "discretization", "discretization convergence"),
    Study("2009_aeroelastic_forcing", "waves", "waves peaks check"),
    Study("2009_rotating_rig", "rig", "rig peaks"),
    Study("2015_symmetry_breaking", "symmetry", "symmetry order"),
    Study("2019_anisotropic_modes", "orientation", "orientation derivatives"),
    Study("2019_static_uncertainty", "statics", "statics samples"),
    Study("2019_high_energy_rubbing", "rubbing", "rubbing harmonics"),
)


def comparisons(folder):
    """One record per comparable panel or independent check, in reading order."""
    with (ROOT / folder / "comparison.csv").open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def table(rows):
    """The public reader contains figure references and observations only."""
    headings = ("原文", "本例观测量", "可比较的结果", "条件和限制")
    keys = ("figure", "observable", "comparison", "limit")
    head = "".join(f"<th>{item}</th>" for item in headings)
    body = []
    for row in rows:
        cells = [escape(row[k]) for k in keys]
        if row["page"]:
            cells[0] += f"<br><small>第 {escape(row['page'])} 页</small>"
        body.append("<tr>" + "".join(f"<td>{item}</td>" for item in cells) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def comparison_notes(study):
    rows = comparisons(study.folder)
    blocks = []
    for name in study.figures.split():
        subset = [r for r in rows if r["image"] == name]
        blocks.append(
            f"<details><summary>逐图对照 · {name}.png · {len(subset)} 项</summary>"
            f"{table(subset)}</details>"
        )
    return "".join(blocks)


def paired_plot(path, name, title, rows):
    """Keep optional source pages local. Embed the computed plot once per panel group."""
    data = (path / f"{name}.png").read_bytes()
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"Invalid plot {path / name}")
    image = b64encode(data).decode("ascii")
    plot = f'<img alt="{title} · {name}" src="data:image/png;base64,{image}">'
    sources, notes = [], []
    for row in rows:
        buttons = []
        for number in row["page"].split():
            page = path / "source" / f"{int(number)}.jpg"
            if page.is_file():
                if page not in sources:
                    sources.append(page)
                buttons.append(
                    f'<button data-page="{sources.index(page)}">查看第 {number} 页</button>'
                )
        notes.append(
            f'<div class="note"><b>{escape(row["figure"])}</b>　{escape(row["observable"])}'
            f" {' '.join(buttons)}<p>{escape(row['comparison'])}</p>"
            f'<div class="limit">{escape(row["limit"])}</div></div>'
        )
    original = ""
    if sources:
        original = (
            '<div class="original">'
            + "".join(
                f"<div {'hidden' if i else ''}><small>原文 · PDF 第 {file.stem} 页</small>"
                f'<img loading="lazy" alt="PDF 第 {file.stem} 页" '
                f'src="../{file.relative_to(ROOT).as_posix()}"></div>'
                for i, file in enumerate(sources)
            )
            + "</div>"
        )
    elif any(r["page"] for r in rows):
        original = '<p class="missing">本机没有生成原图页。下方按原文图号列出文字对照，可通过 DOI 查阅原文。</p>'
    return (
        f'<div class="panel"><div class="pair">{original}'
        f"<div><small>八叶盘 · {name}.png</small>{plot}</div></div>"
        f"{''.join(notes)}</div>"
    )


def render(studies=STUDIES):
    with (ROOT / "catalog.csv").open(encoding="utf-8-sig", newline="") as stream:
        papers = {r["folder"]: r for r in csv.DictReader(stream)}
    menu, sections = [], []
    for i, study in enumerate(studies, 1):
        folder = study.folder
        year, doi = folder[:4], papers[folder]["doi"]
        path = ROOT / folder / "results" / "fem"
        title, source, finding = map(escape, study.notes())
        menu.append(f'<a href="#{folder}"><b>{i:02d}</b> {title}</a>')
        rows = comparisons(folder)
        figures = [
            paired_plot(path, name, title, [r for r in rows if r["image"] == name])
            for name in study.figures.split()
        ]
        links = []
        for name in study.tables.split():
            file = path / f"{name}.csv"
            with file.open(encoding="utf8", newline="") as stream:
                if not next(csv.DictReader(stream), None):
                    raise ValueError(f"Empty table {file}")
            links.append(f'<a href="../{folder}/results/fem/{file.name}">{file.name}</a>')
        sections.append(f"""<section id="{folder}">
            <small>{i:02d} / {year}　<a href="https://doi.org/{doi}">{doi} ↗</a>　<a href="../{folder}/README.md">本篇说明</a></small>
            <h2>{title}</h2><p><strong>论文对照　</strong>{source}</p>
            <p class="result"><strong>八叶盘　</strong>{finding}</p>
            {"".join(figures)}<footer>CSV　{" · ".join(links)}</footer>
            <code>python -m {study.module}</code> <a href="#top">回到开头 ↑</a></section>""")
    page = Path(__file__).with_name("comparison.html.in").read_text(encoding="utf8")
    peaks = ROOT / "2003_friction_interface/results/fem/friction_peaks.csv"
    cells = []
    if len(studies) == 1 or not any(s.folder == "2003_friction_interface" for s in studies):
        page = page.split("<!--summary-->")[0] + page.split("<!--summary-end-->")[1]
    else:
        with peaks.open(encoding="utf8") as stream:
            for r in csv.DictReader(stream):
                row = [float(r[key]) for key in ("mu", "Hz", "axial_um", "loss_uJ")]
                cells.append("<tr>" + "".join(f"<td>{x:.2f}</td>" for x in row) + "</tr>")
    page = page.replace("{{count}}", str(len(studies)))
    page = page.replace("{{peaks}}", "".join(cells))
    return page.replace("{{menu}}", "\n".join(menu)).replace("{{sections}}", "\n".join(sections))


def build(studies=STUDIES):
    """Produce a self-contained numerical comparison for each completed paper."""
    for study in studies:
        out = ROOT / study.folder / "results/fem/index.html"
        # A single paper is two directories deeper than the optional combined reader.
        html = (
            render([study])
            .replace('href="../', 'href="../../../')
            .replace('src="../', 'src="../../../')
        )
        out.write_text(html, encoding="utf8")
    if len(studies) > 1:
        out = ROOT / "results/index.html"
        out.parent.mkdir(exist_ok=True)
        out.write_text(render(studies), encoding="utf8")
    print(out)
    return out
