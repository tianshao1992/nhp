"""把研究说明、结果图和整盘示意图汇成离线报告。Requires Pandoc with MathML."""

import base64
import os
import re
import subprocess
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
RING = HERE.parent / "full_annulus"
PAGES = {
    HERE / "study.md": ("contact", "三维接触"),
    RING / "README.md": ("rings", "整盘选型"),
    RING / "academic.md": ("academic", "18 叶 Academic Rotor"),
    RING / "fw05.md": ("fw05", "12 叶 FW05"),
    RING / "td45.md": ("td45", "22 叶 TD-45"),
}
CSS = """
*{box-sizing:border-box}body{font:17px/1.8 "Segoe UI","Microsoft YaHei",sans-serif;
 color:#193347;background:#edf3f6;margin:auto}main{max-width:1150px;margin:auto;
 padding:clamp(20px,4vw,60px);background:white}
nav{position:sticky;top:0;background:#123445;z-index:2;display:flex;justify-content:center;
 gap:1.6em;padding:.68em;flex-wrap:wrap;font-size:.88em}nav a{color:white;text-decoration:none}
section{scroll-margin-top:65px;padding-bottom:1em}h1{line-height:1.38;font-size:1.95em}
h2{font-size:1.35em;margin-top:1.7em;padding-top:.65em;border-top:2px solid #dce9ea;color:#00605c}
a{color:#08687e;text-underline-offset:4px}li{margin:10px 0}table{border-collapse:collapse;
 font-size:15px;width:100%}th,td{padding:10px;border-bottom:1px solid #dce6ed;vertical-align:top}
th{background:#0a5563;color:white}tr:nth-child(even){background:#f2f8fa}figure{margin:25px 0 15px}
figcaption{color:#547387;text-align:center;font-size:14px}img{max-width:100%;height:auto}
pre,code{background:#edf4f4;padding:2px 4px;color:#154d59;font-size:.9em}pre{padding:15px;overflow:auto}
math[display=block]{overflow:auto;padding:12px}small{letter-spacing:.07em;color:#057771;font-weight:bold}
@media(max-width:800px){nav{position:static;gap:1em}table{display:block;overflow:auto}td{min-width:110px}}
@media print{nav{display:none}body{font-size:11pt}figure,tr{break-inside:avoid}h2{break-after:avoid}}
"""


def chapter(file):
    key, title = PAGES[file]

    def link(match):
        label, url = match.groups()
        if url.startswith(("https://", "http://")):
            return match[0]
        path = (file.parent / url).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        if path in PAGES:
            url = "#" + PAGES[path][0]
        else:
            url = Path(os.path.relpath(path, OUT)).as_posix()
        return f"[{label}]({url})"

    source = re.sub(r"\[([^\]\n]*)\]\(([^)]+)\)", link, file.read_text(encoding="utf8"))
    body = subprocess.run(
        [
            "pandoc",
            "-f",
            "markdown+tex_math_dollars-auto_identifiers",
            "-t",
            "html5",
            "--mathml",
            "--syntax-highlighting=none",
            "--wrap=none",
        ],
        input=source,
        text=True,
        encoding="utf8",
        capture_output=True,
        check=True,
    )
    if body.stderr:
        raise RuntimeError(body.stderr)
    html = body.stdout
    pictures = {
        "contact": [
            ("2　频响与共振峰", OUT / "contact_response.png", "叶尖基波幅值、校正峰与定频预载扫描"),
            ("3　分离判断", OUT / "contact_convergence.png", "结构谐波和切向积分的独立收敛检查"),
        ],
        "academic": [
            ("文件和运行入口", RING / "results/academic/modes.png", "整盘模态与各节径的前四阶频率")
        ],
        "fw05": [
            ("从输入重建", RING / "results/fw05/fw05.png", "拼接后的连续叶轮，橙色为原始扇区")
        ],
        "td45": [
            ("数据与复核", RING / "results/td45/overview.png", "风扇整盘和绑定面的名义几何偏差")
        ],
    }
    for marker, path, caption in pictures.get(key, []):
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        figure = f'<figure><img alt="{caption}" src="data:image/png;base64,{data}"><figcaption>{caption}</figcaption></figure>'
        start = html.index("<h2>" + marker)
        pos = html.index("</h2>", start) + 5
        html = html[:pos] + figure + html[pos:]
    if key == "contact":
        labels = dict(
            frequency="扫频",
            peaks="峰值",
            preload="预载",
            convergence="阶数",
            circle="圆轨道",
            chord="双切向对照",
            axial="轴向支撑与失败点",
        )
        csv_links = []
        for name, label in labels.items():
            path = OUT / f"contact_{name}.csv"
            if not path.is_file():
                raise FileNotFoundError(path)
            csv_links.append(f'<a href="{path.name}">{label}</a>')
        html = html.replace("</h1>", "</h1><p>本地 CSV　" + " · ".join(csv_links) + "</p>", 1)
    return f'<section id="{key}"><small>NHP　/　{escape(title)}</small>{html}</section>'


if __name__ == "__main__":
    nav = "".join(f'<a href="#{key}">{title}</a>' for key, title in PAGES.values())
    content = "".join(chapter(file) for file in PAGES)
    page = (
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>三维叶根接触与完整叶盘 · nhp</title>"
        f"<style>{CSS}</style><nav>{nav}</nav><main>{content}</main></html>"
    )
    (OUT / "research.html").write_text(page, encoding="utf8")
