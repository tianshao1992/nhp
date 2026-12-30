"""Build the offline tutorial from Markdown and executed notebooks with Pandoc."""

import base64
import json
import re
import subprocess
from html import escape
from pathlib import Path
from urllib.parse import unquote

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
RESEARCH = ROOT / "research"
OUTPUT = DOCS / "guide.html"
CHAPTERS = [
    ("start", "两自由度图解", DOCS / "README.md"),
    ("showcase", "三个进阶算例", DOCS / "showcase.md"),
    ("wide", "宽域寻峰与双分离", DOCS / "contact_wide.md"),
    ("isola", "立方弹簧的孤立环", DOCS / "cubic_isola.md"),
    ("intro", "阅读与运行", DOCS / "methods/README.md"),
    ("theory", "谐波平衡理论", DOCS / "theory.md"),
    ("algorithms", "求解器逐步解读与解支校验", DOCS / "algorithms.md"),
    ("reuse-checks", "稀疏求解复用、CUDA 复核与非线性校正", DOCS / "reuse_and_checks.md"),
    ("precision", "手推与自动微分", DOCS / "derivatives.md"),
    ("harmonic", "配点与自适应增阶", DOCS / "harmonic.md"),
    ("contact-discovery", "摩擦多解与对照实验", DOCS / "contact_discovery.md"),
    ("contact-survey", "折返追踪与独立复核", DOCS / "contact_survey.md"),
    ("constant-preload", "恒法载下的局部最优预压", DOCS / "constant_preload.md"),
    ("stop-balance", "同阶平衡与带外反力", DOCS / "stop_balance.md"),
    ("short-arc", "极短擦边脉冲及导数", DOCS / "short_arc.md"),
    ("contact-krylov", "近掠碰与高阶端口求解", DOCS / "contact_krylov.md"),
    ("contact-family", "折返灵敏度、三解与两周期", DOCS / "contact_family.md"),
    ("contact-limits", "高阶折返与奇次幅值延拓", DOCS / "contact_limits.md"),
    ("contact-adaptive", "跳阶恢复与两周期停阶", DOCS / "contact_adaptive.md"),
]
for book in sorted((DOCS / "methods").glob("*.ipynb")):
    first = json.loads(book.read_text(encoding="utf8"))["cells"][0]
    title = "".join(first["source"]).splitlines()[0].lstrip("# ")
    CHAPTERS.append(("lab" + book.stem[:2], title, book))
CHAPTERS.extend(
    [
        ("check", "大刚度复核表", DOCS / "gap_1d_solver.md"),
        ("lower-grazing", "下擦边的同频解与时域参照", DOCS / "lower_grazing.md"),
        ("grazing-double", "单周期与双周期的同频对照", DOCS / "grazing_double.md"),
        ("grazing-four", "四周期中的接触消失", DOCS / "grazing_four.md"),
        ("examples", "导出与批量对照", DOCS / "examples.md"),
        ("fe", "有限元矩阵接入", DOCS / "fem.md"),
        ("csr-batches", "大矩阵的行指针分批查找", DOCS / "csr_batches.md"),
        ("block-warm-start", "块 PCG 的非零初值与双残差", DOCS / "block_warm_start.md"),
        ("load-reuse", "两列载荷只改一列，为什么多算了一倍？", DOCS / "load_reuse.md"),
        ("compensated-csr", "两种舍入误差如何改变稀疏平衡", DOCS / "compensated_csr.md"),
        ("merged-paths", "复动态刚度与接触脉冲交叉验收", DOCS / "merged_paths.md"),
        ("warp-contact", "Warp 摩擦与非线性迭代", DOCS / "warp_contact.md"),
        ("warp-distributed", "Warp 双切向叶冠与伴随", DOCS / "warp_distributed.md"),
        ("warp-static", "Warp 常驻稀疏静力", DOCS / "warp_static.md"),
        ("warp-t4", "Warp 无矩阵静力", DOCS / "warp_t4.md"),
        ("rotor-fe", "整盘与 CPU/GPU 对照", DOCS / "rotor_fem.md"),
        ("mistuning-transfer", "预压失谐与反向行波", DOCS / "mistuning_transfer.md"),
        ("blade-mistuning", "逐叶刚度失谐与全阶复核", DOCS / "blade_mistuning.md"),
        ("rotor-aerodynamics", "旋转热预载与气动反馈", DOCS / "rotor_aerodynamics.md"),
        ("rotor-transfer", "面压力与旋转失谐算子", DOCS / "rotor_transfer.md"),
        ("rotor-peak", "叶片换位与峰值灵敏度", DOCS / "rotor_peak.md"),
        ("rotor-material", "热态材料导数与同阶换基", DOCS / "rotor_material.md"),
        ("rotor-batch", "十万叶序筛选与主控叶片", DOCS / "rotor_batch.md"),
        ("impeller-response", "航空燃机叶轮的模态与频响", DOCS / "impeller_response.md"),
        ("diamond", "五叶台架的变速过共振", DOCS / "diamond.md"),
        ("lp350", "94 叶汽轮机的行波闭合与短时增长", DOCS / "lp350.md"),
        ("force-polish", "极硬接触的力坐标校正", DOCS / "reaction_refinement.md"),
        ("snapshots", "整环选频和逐叶物理寻峰", DOCS / "snapshots.md"),
        ("impeller-joint", "13 扇区叶轮与摩擦支座", DOCS / "impeller_joint.md"),
        ("rig-measurements", "旋转台架逐叶峰值和失谐输入检查", DOCS / "rig_measurements.md"),
        ("impeller-stiffness", "大刚度预测与截断力谱", DOCS / "impeller_stiffness.md"),
        ("impeller-arc", "力坐标与刚度折返", DOCS / "impeller_arc.md"),
        ("impeller-h97", "零预压下的另一条刚度路径", DOCS / "impeller_h97.md"),
        ("impeller-transfer", "H96 与 H97 相邻阶往返", DOCS / "impeller_transfer.md"),
        ("impeller-order-arc", "从 H98 的辅助曲线回到 H97", DOCS / "impeller_order_arc.md"),
        ("impeller-slip", "负滑移从哪里开始？", DOCS / "impeller_slip.md"),
        ("turning-phases", "高阶位移极值与擦碰临界点", DOCS / "turning_phases.md"),
        ("shroud-loops", "叶冠开离、闭合解支和极窄折返", DOCS / "shroud_loops.md"),
        (
            "shroud-window",
            "窄区间判稳和永久粘着",
            DOCS.parent / "research/mistuning/contact_window.md",
        ),
        ("disk-mesh", "网格、峰值与多解核查", DOCS / "disk_refinement.md"),
        ("shroud-patches", "叶冠分区与微滑漏判", DOCS / "shroud_patches.md"),
        ("jenkins-tangent", "双切向摩擦的解析切线", DOCS / "jenkins_tangent.md"),
        ("jenkins-closure", "弱收缩与伪切力", DOCS / "jenkins_closure.md"),
        ("distributed-balance", "分布接触的平衡与伴随", DOCS / "distributed_balance.md"),
        ("shroud-peaks", "锁相寻峰与全阶复核", DOCS / "shroud_peaks.md"),
        ("shroud-branches", "相位延拓与同频三解", DOCS / "shroud_branches.md"),
        ("shroud-bloch", "横向失稳与整环乘子", DOCS / "shroud_bloch.md"),
        ("shroud-symmetry", "对称性破缺与同周期多解", DOCS / "shroud_symmetry.md"),
        ("shroud-full-symmetry", "全阶错开解、擦边与折叠", DOCS / "shroud_full_symmetry.md"),
        ("shroud-winding", "整环 Hill 增长指数计数", DOCS / "shroud_winding.md"),
        ("shroud-mesh-symmetry", "网格加密与非对称解的临界点", DOCS / "shroud_mesh_symmetry.md"),
        ("shroud-port-folds", "端口方向校正与折点复核", DOCS / "shroud_port_folds.md"),
        ("shroud-resolution", "滑移漏判与耗能灵敏度", DOCS / "shroud_branch_resolution.md"),
        (
            "shroud-projected-winding",
            "有限阶失稳计数与投影误差",
            DOCS / "shroud_projected_winding.md",
        ),
        ("shroud-critical", "弱失稳的漏判和直接复核", DOCS / "shroud_critical_winding.md"),
        ("jenkins-reference", "连续滑移与投影误差", DOCS / "jenkins_reference.md"),
        ("jenkins-open", "重接触与零摩擦半径", DOCS / "jenkins_open.md"),
        ("jenkins-half-angle", "用半角向量复核连续滑移力", DOCS / "jenkins_half_angle.md"),
        ("jenkins-transfer", "周期传递和连续切线", DOCS / "jenkins_transfer.md"),
        ("jenkins-memory", "接头记忆和结构失稳", DOCS / "jenkins_memory.md"),
        ("jenkins-cycle", "入滑时刻与叶盘周期乘子", DOCS / "jenkins_cycle.md"),
        ("jenkins-ring", "整环粘滑与瞬态能量增长", DOCS / "jenkins_ring.md"),
        ("jenkins-impulse", "速度扰动的相位与方向", DOCS / "jenkins_impulse.md"),
        ("jenkins-budget", "扰动能量收支与压力反馈", DOCS / "jenkins_budget.md"),
        ("jenkins-jumps", "入滑前后的有限扰动", DOCS / "jenkins_jumps.md"),
        ("jenkins-open-tangent", "分离时的切线与尾项", DOCS / "jenkins_open_tangent.md"),
        ("jenkins-variation", "连续黏滑的周期变分", DOCS / "jenkins_variation.md"),
        ("shroud-continuous", "重新求峰与导数变号", DOCS / "shroud_continuous.md"),
        ("shroud-pressure", "总预载、径向分布与峰高曲率", DOCS / "shroud_pressure.md"),
        ("shroud-installation", "装配过盈、初始间隙与峰高导数", DOCS / "shroud_installation.md"),
        ("fit-sensitivity", "未压紧区域的装配灵敏度", DOCS / "fit_sensitivity.md"),
        ("shroud-stiffness", "刚度折回与谐波截断", DOCS / "shroud_stiffness.md"),
        ("normal-shooting", "用时域打靶复核刚度折点", DOCS / "normal_shooting.md"),
        ("period-doubling", "双周期分支与半频谐波", DOCS / "period_doubling.md"),
        ("period-four", "四周期响应和窄稳定区间", DOCS / "period_four.md"),
        ("contact-replay", "已知位移与短接触漏检", DOCS / "contact_replay.md"),
        ("friction-replay", "中央差分与开闭步冲量补偿", DOCS / "friction_replay.md"),
        ("friction-shooting", "摩擦射击和重复解的识别", DOCS / "friction_shooting.md"),
        ("friction-boundary", "摩擦解支的刚度折点与翻转", DOCS / "friction_boundary.md"),
        ("mixed-reaction", "超大刚度的位移与反力校正", DOCS / "mixed_reaction.md"),
        ("fe-plan", "叶盘有限元扩展计划", DOCS / "fem_plan.md"),
        ("map", "架构与扩展", DOCS / "architecture.md"),
        ("paper-atlas", "从源码复算论文并核验版本差异", DOCS / "paper_atlas.md"),
        ("papers", "Petrov 系列导读", DOCS / "petrov.md"),
        ("research", "研究问题与验收", RESEARCH / "README.md"),
        ("stiff", "大刚度与启动路径", RESEARCH / "stiff_contact/README.md"),
        ("branches", "摩擦分离的独立寻根", RESEARCH / "contact_branches/README.md"),
        ("interface", "界面降阶与峰频误差", RESEARCH / "interface_reduction/README.md"),
        ("code", "开源实现对照", DOCS / "implementations.md"),
    ]
)
ANCHORS = {path: "#" + key for key, _, path in CHAPTERS}
ANCHORS[OUTPUT] = "#start"


def data_url(path):
    mime = {".png": "image/png", ".svg": "image/svg+xml"}[path.suffix]
    data = path.read_bytes()
    if path.suffix == ".svg":
        data = data.replace(b"\r\n", b"\n")
    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")


def markdown(s, p):
    """Embed local figures and redirect links between chapters to internal anchors."""

    def link(match):
        text, target = match.group(1), unquote(match.group(2))
        if target.startswith(("http", "data:", "#")):
            return match.group()
        f = (p.parent / target).resolve()
        if text.startswith("!"):
            return text + "(" + data_url(f) + ")"
        return text + "(" + ANCHORS.get(f, "../" + f.relative_to(ROOT).as_posix()) + ")"

    s = re.sub(r"(!?\[[^\]\n]*\])\(([^)\n]+)\)", link, s)
    s = re.sub(r"^### ", "## ", s, flags=re.M)
    return s


def chapter(p):
    if p.suffix == ".md":
        return markdown(p.read_text(encoding="utf-8-sig"), p)
    data = json.loads(p.read_text(encoding="utf-8"))
    parts = []
    for c in data["cells"]:
        source = "".join(c["source"]).strip()
        if c["cell_type"] == "markdown":
            parts.append(markdown(source, p))
            continue
        opened = "" if c["id"] == "project-setup" else " open"
        name = "环境初始化" if not opened else "Python"
        parts.append(
            f'<details class="code"{opened}><summary>{name}　[{c["execution_count"]}]</summary>\n\n```python\n{source}\n```\n\n</details>'
        )
        streams = ""
        for value in c["outputs"]:
            if "text" in value:
                streams += "".join(value["text"])
            if value["output_type"] == "error":
                raise ValueError(value["ename"])
            image = value.get("data", {}).get("image/png")
            if image:
                parts.append(
                    f'<img loading="lazy" alt="实验 {p.stem[:2]} 的计算结果" src="data:image/png;base64,{image}">'
                )
        if streams.strip():
            parts.append('<pre class="result">' + escape(streams.strip()) + "</pre>")
    return "\n\n".join(parts)


CSS = """
*{box-sizing:border-box}
html{scroll-padding:18px;overflow-wrap:anywhere}
body{max-width:1290px;margin:0 auto;background:#f6f8f9;color:#1a3245;font:16px/1.9 'Segoe UI','Microsoft YaHei',sans-serif}
a{color:#006e68;text-decoration:underline;text-underline-offset:4px;text-decoration-color:#7fbbb7}
a:hover{color:#ad4a22}
aside{position:fixed;top:0;bottom:0;width:252px;overflow:auto;max-height:100vh;padding:25px 22px 22px}
aside b{font-size:20px}
aside small{font:600 11px/1.8 Consolas,monospace;color:#13756e;letter-spacing:1.6px;display:block;margin-bottom:5px}
nav{margin:26px 0;padding-bottom:15px;border-bottom:1px solid #dce7ea}
nav a{display:block;padding:5px 10px;line-height:1.55;border-radius:5px;color:#435a6b;text-decoration:none;font-size:15px;}
nav a.active,nav a:hover{background:#dfeeea;color:#075c53;font-weight:600}
nav a[href="#lab01"],nav a[href="#check"],nav a[href="#research"]{margin-top:13px}
button{font:inherit;color:#215a63;cursor:pointer;border:1px solid #c7dade;background:#fff;padding:4px 12px;border-radius:6px;font-size:14px}
main{margin-left:252px;background:white;border-inline:1px solid #e0e9ed;padding:20px 5% 80px;min-width:0}
section{padding:28px 0 44px;border-bottom:1px solid #dce5ea}
h1{font-size:29px;line-height:1.5;letter-spacing:-.4px;margin:0 0 18px}
h2,h3{font-size:21px;margin:2em 0 .5em}
p{margin:.8em 0}
section>a.file{float:right;font-size:14px;line-height:3}
pre,code{font:14px/1.65 Consolas,'Cascadia Code',monospace}
code{padding:.08em .3em;background:#eef4f6;color:#174e68;border-radius:3px}
pre{padding:15px 19px;background:#f1f5f8;overflow:auto;border-radius:6px}
pre code{background:transparent;padding:0;color:#143c5d}
.result{border-left:3px solid #007b69;background:#edf8f4;color:#18483c}
details.code{background:#f1f5f8;border-radius:6px;overflow:hidden;margin:.85em 0}
details pre{padding-top:5px;margin:0}
summary{font:600 13px/1.6 Consolas,monospace;padding:9px 16px;cursor:pointer;color:#49667a}
figure{margin:1.4em 0}
img{display:block;width:100%;height:auto;margin:16px auto}
figcaption{text-align:center;font-size:14px;color:#547184}
math{font-size:1.08em}
math[display="block"]{overflow-x:auto;padding:12px 4px;font-size:1.18em;margin:.7em 0;display:block math}
table{width:100%;font-size:14px;line-height:1.7;border-collapse:collapse;display:block;overflow:auto}
td,th{border-bottom:1px solid #e1e7ea;text-align:left;padding:9px 12px}
th{background:#e8f1f3;white-space:nowrap}
tr:nth-child(even){background:#f8fafb}
@media(max-width:870px){aside{position:static;padding:20px;width:auto}nav{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));margin:10px 0}nav a{margin:0 !important;font-size:14px}main{margin:0;padding:12px 5%}h1{font-size:23px}section>a.file{float:none;display:block}}
@media print{aside,section>a.file{display:none}main{margin:0;border:0}section{break-before:page}pre{white-space:pre-wrap}img,math{break-inside:avoid}}
"""


def build():
    nav = "".join(f'<a href="#{key}">{escape(label)}</a>' for key, label, p in CHAPTERS)
    logo = data_url(DOCS / "figures/nhp-resonance.png")
    out = [
        f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>nhp · 谐波平衡计算实验</title><style>{CSS}</style></head><body>
    <aside><a href="#start"><img alt="nhp" style="width:145px;margin:0 10px 10px" src="{logo}"></a><nav>{nav}</nav>
    <button id="toggle">折叠实验代码</button><p><a href="../papers/index.html">论文复算 ↗</a></p></aside><main>"""
    ]
    for key, label, p in CHAPTERS:
        content = chapter(p)
        res = subprocess.run(
            [
                "pandoc",
                "--mathml",
                "--wrap=none",
                "--syntax-highlighting=none",
                "-f",
                "markdown+tex_math_dollars-auto_identifiers",
                "-t",
                "html5",
            ],
            input=content,
            encoding="utf-8",
            capture_output=True,
            check=True,
        )
        if res.stderr:
            print(key, res.stderr[:1300])
        html = res.stdout
        print(
            key,
            "formulas",
            html.count("<math "),
            "figures",
            html.count("<img "),
            "bytes",
            len(html.encode("utf8")),
        )
        name = "打开 Notebook" if p.suffix == ".ipynb" else "Markdown 源文"
        out.append(
            f'<section id="{key}"><a class="file" href="../{p.relative_to(ROOT).as_posix()}">{name} ↗</a>{html}</section>'
        )
    out.append("""</main><script>
    const sections = [...document.querySelectorAll('main section')];
    const items = [...document.querySelectorAll('nav a')];
    function locate(){let i=0;sections.forEach((s,j)=>{if(s.getBoundingClientRect().top<120)i=j});items.forEach((a,j)=>a.classList.toggle('active',j===i))}
    window.addEventListener('scroll',locate,{passive:true});locate();
    const toggle=document.getElementById('toggle');
    toggle.onclick=()=>{const open=!document.querySelector('details.code[open]');document.querySelectorAll('details').forEach(el=>el.open=open);toggle.textContent=open?'折叠实验代码':'展开实验代码';};
    </script></body></html>""")
    OUTPUT.write_text("\n".join(out), encoding="utf8", newline="\n")


if __name__ == "__main__":
    build()
