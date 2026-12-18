"""执行入门教程并导出本地网页 / Run the selected notebooks and embed their plots."""

import argparse
import base64
import os
import sys
from html import escape
from pathlib import Path

from nhp.tools.pages import fragment, page

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results" / "tutorials"


def execute(source, output):
    from jupyter_client import AsyncKernelManager
    from nbclient import NotebookClient
    from nbformat import read

    notebook = read(source, as_version=4)
    kernel = AsyncKernelManager(kernel_name="python3")
    kernel.kernel_spec.argv[0] = sys.executable
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MPLBACKEND="module://matplotlib_inline.backend_inline",
    )
    client = NotebookClient(notebook, km=kernel, timeout=120)
    client.execute(cwd=str(HERE.parents[1]), env=env, cleanup_kc=True)
    export(notebook, source.stem, output)


def export(notebook, stem, output):
    from nbformat import writes

    title = notebook.cells[0].source.splitlines()[0].lstrip("# ")
    data = writes(notebook)
    links = [("全部教程", "index.html"), ("下载运行版", f"{stem}.ipynb")]
    html = page(title, fragment(data, notebook=True), links)
    images = [
        item.data["image/png"]
        for cell in notebook.cells
        for item in cell.get("outputs", [])
        if "image/png" in item.get("data", {})
    ]
    if not images:
        raise ValueError(f"{stem} produced no inline figure")
    output.mkdir(parents=True, exist_ok=True)
    for index, image in enumerate(images, 1):
        (output / f"{stem}_{index}.png").write_bytes(base64.b64decode(image))
    (output / f"{stem}.ipynb").write_text(data, encoding="utf8")
    (output / f"{stem}.html").write_text(html, encoding="utf-8")


def main():
    sources = sorted(HERE.glob("[0-9][0-9]_*.ipynb"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("numbers", nargs="*", help="Tutorial numbers, e.g. 02 04 (default all)")
    args = parser.parse_args()
    missing = set(args.numbers) - {source.name[:2] for source in sources}
    if missing:
        parser.error(f"Unknown tutorial numbers: {sorted(missing)}")
    from nbformat import read

    links = []
    for source in sources:
        target = RESULTS / source.with_suffix(".html").name
        if not args.numbers or source.name[:2] in args.numbers:
            print(f"Running {source.name}", flush=True)
            execute(source, RESULTS)
        if target.is_file():
            book = read(source, as_version=4)
            label = escape(book.cells[0].source.splitlines()[0].lstrip("# "))
            links.append(
                f'<a href="{target.name}"><h2>{label}</h2>'
                f'<img src="{target.stem}_1.png" alt="{label}"></a>'
            )
    index = RESULTS / "index.html"
    title = "数值计算入门"
    body = f"<h1>{title}</h1><p>点击图题，查看方程、代码与计算结果。</p>" + "".join(links)
    guide = "README.html" if (HERE / "README.html").is_file() else "README.md"
    html = page(title, body, [("教程说明", f"../../tutorials/{guide}")])
    index.write_text(html, encoding="utf-8")
    print(index)


if __name__ == "__main__":
    main()
