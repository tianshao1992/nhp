"""离线导读 / Assemble only declared plots and tables. No solver or network required."""

import csv
from base64 import b64encode
from html import escape
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
MARK = "## 八叶盘叶冠扩展 · "


class Study(NamedTuple):
    folder: str
    figures: str
    tables: str
    shared: str = ""

    @property
    def module(self):
        return "examples." + (self.shared or self.folder + ".shroud")

    def notes(self):
        text = (ROOT / self.folder / "README.md").read_text(encoding="utf8")
        title, source, finding, _ = text.split(MARK)[1].split("\n\n", 3)
        return title, source, finding


# 同一个计算可对应多篇论文 / Preserve reading order and run each shared analysis once.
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
    Study(
        "2017_stability_sensitivity", "sensitivity", "sensitivity", "2016_periodic_stability.shroud"
    ),
    Study("2018_instability_boundary", "boundary", "boundary", "2016_periodic_stability.shroud"),
    Study("2001_worst_mistuning", "worst", "worst worst_blades"),
    Study("2004_mistuned_contacts", "mistuning", "mistuning", "shroud.mistuning"),
    Study("2017_mistuning_sensitivity", "sensitivity", "sensitivity", "shroud.mistuning"),
    Study("2007_stochastic_response", "stochastic", "stochastic quadrature preload"),
    Study("2009_response_robustness", "robustness", "robustness perturbations differences"),
    Study("2019_anisotropic_response", "distributed", "distributed", "shroud.distributed"),
    Study("2022_contadyn_validation", "drive", "drive onset"),
)


def render(studies=STUDIES):
    with (ROOT / "catalog.csv").open(encoding="utf-8-sig", newline="") as stream:
        papers = {r["folder"]: r for r in csv.DictReader(stream)}
    menu, sections = [], []
    for i, study in enumerate(studies, 1):
        folder = study.folder
        year, doi = folder[:4], papers[folder]["doi"]
        path = ROOT / folder / "results" / "shroud"
        title, source, finding = map(escape, study.notes())
        menu.append(f'<a href="#{folder}"><b>{i:02d}</b> {title}</a>')
        figures = []
        for name in study.figures.split():
            data = (path / f"{name}.png").read_bytes()
            if not data.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError(f"Invalid plot {path / name}")
            image = b64encode(data).decode("ascii")
            figures.append(f'<img alt="{title} · {name}" src="data:image/png;base64,{image}">')
        links = []
        for name in study.tables.split():
            file = path / f"{name}.csv"
            with file.open(encoding="utf8", newline="") as stream:
                if not next(csv.DictReader(stream), None):
                    raise ValueError(f"Empty table {file}")
            links.append(f'<a href="../../{folder}/results/shroud/{file.name}">{file.name}</a>')
        sections.append(f"""<section id="{folder}">
            <small>{i:02d} / {year}　<a href="https://doi.org/{doi}">{doi} ↗</a></small>
            <h2>{title}</h2><p><strong>论文对照　</strong>{source}</p>
            <p class="result"><strong>八叶盘　</strong>{finding}</p>
            {"".join(figures)}<footer>CSV　{" · ".join(links)}</footer>
            <code>python -m {study.module}</code> <a href="#top">回到开头 ↑</a></section>""")
    page = Path(__file__).with_name("reader.html.in").read_text(encoding="utf8")
    peaks = ROOT / "2003_friction_interface/results/shroud/friction_peaks.csv"
    with peaks.open(encoding="utf8") as stream:
        cells = []
        for r in csv.DictReader(stream):
            row = [float(r[key]) for key in ("mu", "Hz", "axial_um", "loss_uJ")]
            cells.append("<tr>" + "".join(f"<td>{x:.2f}</td>" for x in row) + "</tr>")
    page = page.replace("{{count}}", str(len(studies)))
    page = page.replace("{{peaks}}", "".join(cells))
    return page.replace("{{menu}}", "\n".join(menu)).replace("{{sections}}", "\n".join(sections))


def build():
    html = render()
    out = ROOT / "shroud" / "results" / "index.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(html, encoding="utf8")
    print(out)
    return out
