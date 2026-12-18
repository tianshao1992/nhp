"""执行选定的 Notebook 并导出本地网页 / Run the selected notebooks and embed their plots."""

import argparse
import base64
import json
import os
import sys
from html import escape

from nhp.tools.pages import fragment, page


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
    client = NotebookClient(notebook, km=kernel, timeout=1800)
    root = next(
        (p for p in source.resolve().parents if (p / "nhp/__init__.py").is_file()),
        source.resolve().parent,
    )
    client.execute(cwd=str(root), env=env, cleanup_kc=True)
    export(notebook, source.stem, output)


def export(notebook, stem, output):
    from nbformat import writes

    title = notebook.cells[0].source.splitlines()[0].lstrip("# ")
    data = writes(notebook)
    links = [("目录", "index.html"), ("下载运行版", f"{stem}.ipynb")]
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


def run(directory, title):
    """Run a numbered collection under demo/ with one fresh kernel per notebook."""
    sources = sorted(directory.glob("[0-9][0-9]_*.ipynb"))
    output = directory.parent / "results" / directory.name
    parser = argparse.ArgumentParser(description=title)
    parser.add_argument("numbers", nargs="*", help="Notebook numbers, e.g. 02 04 (default all)")
    args = parser.parse_args()
    missing = set(args.numbers) - {source.name[:2] for source in sources}
    if missing:
        parser.error(f"Unknown notebook numbers: {sorted(missing)}")
    for source in sources:
        if not args.numbers or source.name[:2] in args.numbers:
            print(f"Running {source.name}", flush=True)
            execute(source, output)
    index = output / "index.html"
    index.write_text(catalog(title, sources, output), encoding="utf8")
    print(index)


def catalog(title, sources, output):
    """Link only completed local copies, including earlier runs of other numbers."""
    from nbformat import read

    links = []
    for source in sources:
        target = output / source.with_suffix(".html").name
        if not target.is_file():
            continue
        book = read(output / source.name, as_version=4)
        label = escape(book.cells[0].source.splitlines()[0].lstrip("# "))
        links.append(
            f'<a href="{target.name}"><strong>{label}</strong>'
            f'<img src="{target.stem}_1.png" alt="{label}"></a>'
        )
    body = (
        f"<h1>{title}</h1><p>共 {len(links)} 本已运行。点击图题，查看方程、代码与计算结果。</p>"
        f'<div class="gallery">{"".join(links)}</div>'
    )
    directory = sources[0].parent
    guide = "README.html" if (directory / "README.html").is_file() else "README.md"
    return page(title, body, [("使用说明", f"../../{directory.name}/{guide}")])


def cases(directory):
    """Read stable report names from the numbered notebooks, without launching Jupyter."""
    result = {}
    for source in sorted(directory.glob("[0-9][0-9]_*.ipynb")):
        book = json.loads(source.read_text(encoding="utf8"))
        result[source.name[:2]] = (source, book["metadata"]["nhp"]["source"].removesuffix(".py"))
    return result


def run_cells(source, **overrides):
    """在批处理进程中顺序运行仓库自带算例，计时钩子留在当前进程。

    Only called with a bundled example, never with a user-supplied notebook path.
    """
    scope = {"__name__": "__main__"}
    cells = json.loads(source.read_text(encoding="utf8"))["cells"]
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        code = "".join(cell["source"])
        exec(compile(code, f"{source}#{cell['id']}", "exec"), scope)
        if "parameters" in cell["metadata"].get("tags", []):
            unknown = overrides.keys() - scope.keys()
            if unknown:
                raise ValueError(f"{source.name}: unknown settings {sorted(unknown)}")
            scope.update(overrides)
