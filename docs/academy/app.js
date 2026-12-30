"use strict";
const $ = (s) => document.querySelector(s),
  $$ = (s) => Array.from(document.querySelectorAll(s));
const main = $("main"),
  dialog = $("dialog"),
  local = window.LOCAL || {},
  root = local.root || "../../";
const esc = (v) =>
  String(v).replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
  );
const math = (s, displayMode = false) =>
  katex.renderToString(s, { displayMode, strict: "error", throwOnError: true, trust: false });
const rich = (s) =>
  String(s)
    .split(/(\$[^$]+\$)/g)
    .map((v, i) => (i % 2 ? math(v.slice(1, -1)) : esc(v)))
    .join("");
const tracks = {
  a: ["谐波平衡基础", "建立周期解的频域表示，分清混叠、截断和方程残差。"],
  b: ["非线性求解与延拓", "追踪多解、折点与孤立环，用时域和稳定性理论复核。"],
  c: ["接触、摩擦与记忆", "从短弧积分走向双切向摩擦，检查切换和周期闭合。"],
  d: ["有限元与稀疏求解", "从单元装配到大规模分解、降阶和循环失谐。"],
  e: ["并行计算与 GPU", "拆解线程、访存、矩阵自由算子与公平计时。"],
  f: ["工程建模与库实践", "直接运行 Python，连接转子、叶盘、测试与可复算报告。"],
};
const byId = Object.fromEntries(COURSE.map((l) => [l.id, l]));
const caseMap = Object.fromEntries(CASES.map((r) => [r[0], r]));
const studies = Object.fromEntries((window.STUDIES || []).map(([p, ...v]) => [p, v]));
const index = Object.keys(SYMBOLS);
const part = (t) => COURSE.filter((l) => l.id[0] === t);
const storageKey = "nhp-academy-v1";
let state = { done: {}, notes: {}, answers: {}, last: "a01" },
  persist = true;
try {
  Object.assign(state, JSON.parse(localStorage.getItem(storageKey) || "{}"));
} catch {
  persist = false;
}
function save() {
  try {
    localStorage.setItem(storageKey, JSON.stringify(state));
  } catch {
    persist = false;
  }
  progress();
}
function progress() {
  let total = COURSE.filter((l) => state.done[l.id]).length;
  $(".progress").innerHTML =
    `<span class="ring" style="--v:${(total / COURSE.length) * 100}%"></span>${total} / ${COURSE.length}`;
}
const routeStages = [
  [
    "物理模型",
    "Model · HarmonicLoad",
    "K、M、C 与载荷投影",
    "a01",
    "nhp/harmonic/model.py",
    "demo/workflow.py 的 build() 创建两个自由度。先确认角频率、矩阵顺序和谐波槽，再指定刚度 k 与间隙 g。",
  ],
  [
    "周期表示",
    "HarmonicBalance",
    "频域平衡与力元切线",
    "a05",
    "nhp/harmonic/balance.py",
    "equilibrium 接收实系数行向量，返回残差与请求的导数列。线性动刚度按阶独立，局部接触力在时域耦合不同阶。",
  ],
  [
    "局部力元",
    "Gap · Jenkins",
    "事件、闭合与周期记忆",
    "c05",
    "nhp/forces/gap.py",
    "实际示例用事件积分计算单侧接触。替换成有摩擦记忆的力元时，需要重新选择闭合方法和切线，不能只换一个刚度。",
  ],
  [
    "求解与延拓",
    "FrequencySweep",
    "预测、校正与解支归属",
    "b03",
    "nhp/continuation/frequency.py",
    "在第一个频率求平衡，取切向预测并做增广校正。接受点按弧长写入 Sweep。先检查 failure，再按路径顺序读取系数。",
  ],
  [
    "观测与复核",
    "PeakTrack · Stability",
    "驻值、扰动与稳定性",
    "b16",
    "nhp/analysis/resonance.py",
    "用离散峰作种子。PeakTrack 继续解驻值条件并随 k 延拓。灵敏度和稳定性使用接受点，不能从一条幅频曲线的外观推出。",
  ],
  [
    "大模型替代路径",
    "FEM · Krylov · Warp",
    "端口消元与设备求解",
    "d19",
    "nhp/fem/ports.py",
    "两自由度示例无需这一步。扩展到叶盘时可以对每阶求柔度列，用端口运动驱动接触力元，将反力回传到全场做独立检查。",
  ],
];
function architecture() {
  main.innerHTML =
    heading(
      "SOURCE MAP　/　架构与实现",
      "沿求解流程读源码",
      "以 demo/workflow.py 为主线。前五步说明求解顺序，第六步给出扩大模型规模时可替换的求解路径。",
    ) +
    `<section class="panel"><div class="flow">${routeStages.map(([t, s], i) => `<button data-stage="${i}"><b class="num">0${i + 1}</b><strong>${t}</strong><small>${s}</small></button>`).join("")}</div><div id="stage" class="spaced"></div></section>
 <section class="panel"><div class="bar"><h2>源码索引</h2><small id="total"></small></div>
 <div class="filters">${filterInput("搜索模块、函数或类，例如 GMRES、Newton、Warp")}<select id="type" aria-label="模块分组"><option value="">全部包</option>${[...new Set(index.map(moduleGroup))].map((v) => `<option>${v}</option>`).join("")}</select></div><div class="list"></div></section>`;
  const active = (i) => {
    const [, , h, id, p, s] = routeStages[i];
    $$("[data-stage]").forEach((b) => {
      b.classList.toggle("on", +b.dataset.stage === i);
      b.setAttribute("aria-pressed", +b.dataset.stage === i);
    });
    $("#stage").innerHTML =
      `<div class="split"><div><h3>${h}</h3><p class="spaced">${s}</p></div><div>${file(p)}${jump(id)}</div></div>`;
  };
  $$("[data-stage]").forEach((b) => (b.onclick = () => active(+b.dataset.stage)));
  active(0);
  function show() {
    const group = $("#type").value,
      rows = index.filter(
        (p) =>
          (!group || moduleGroup(p) === group) &&
          match([p, SYMBOLS[p][0], ...SYMBOLS[p][1].map((n) => n[0])].join(" "), $("#filter").value),
      );
    $("#total").textContent = rows.length + " / " + index.length + " 个实现模块 · 不含 __init__.py";
    $(".list").innerHTML =
      rows.map((p) => file(p, SYMBOLS[p][0] + " · " + SYMBOLS[p][1].length + " 个符号")).join("") ||
      '<div class="empty">没有匹配的符号或模块。</div>';
  }
  $("#filter").oninput = $("#type").onchange = show;
  show();
}
function moduleGroup(p) {
  return p.split("/").length === 2 ? "顶层" : p.split("/")[1];
}
function notes() {
  const done = COURSE.filter((l) => state.done[l.id]),
    qs = COURSE.filter((l) => state.answers[l.id] != null),
    ok = qs.filter((l) => state.answers[l.id] === l.quiz.answer),
    notes = COURSE.filter((l) => state.notes[l.id]?.trim());
  main.innerHTML =
    heading(
      "STUDY LOG　/　学习记录",
      "复习与个人笔记",
      "记录留在当前浏览器。更换地址、文件位置或浏览器前可导出 Markdown。",
    ) +
    stats([
      ["标记学完", done.length + " / " + COURSE.length],
      ["当前答对", ok.length + " / " + qs.length],
      ["有笔记的课", notes.length],
    ]) +
    `<div class="row spaced">${btn("继续上次课程", "learn/" + state.last)}<button class="btn ghost" id="export">导出笔记</button></div><section class="panel"><h2>需要复习</h2>${
      qs
        .filter((l) => !ok.includes(l))
        .map((l) => jump(l.id))
        .join("") || '<p class="empty">暂时没有答错的题。每节讲义末尾都可以自测。</p>'
    }</section><section class="panel"><h2>笔记与已读课程</h2>${
      COURSE.filter((l) => done.includes(l) || notes.includes(l))
        .map((l) => jump(l.id) + `<p class="break">${esc(state.notes[l.id] || "")}</p>`)
        .join("") || '<p class="empty">从任一讲义下方添加笔记，或标记学完。</p>'
    }</section>`;
  $("#export").onclick = () =>
    download(
      "nhp-notes.md",
      "# NHP 学习记录\n\n" +
        COURSE.filter((l) => done.includes(l) || notes.includes(l) || qs.includes(l))
          .map(
            (l) =>
              `## ${l.id} ${l.title}\n\n${done.includes(l) ? "已学完" : "在读"} · ${qs.includes(l) ? (ok.includes(l) ? "自测正确" : "待复习") : "未作答"}\n\n${state.notes[l.id] || ""}\n`,
          )
          .join("\n"),
      "text/markdown",
    );
}
function performanceView() {
  const rows = local.performance;
  const keys = [...new Set(rows.map((r) => r[1] + " · " + r[2]))];
  const lookup = (c, k) => rows.find((r) => r[0] === c && r[1] + " · " + r[2] === k);
  return `<h3 class="spaced">对照真实计时</h3><p class="small spaced">历史批次 6d7f2cd。双精度、CPU 单线程，预热 1 次后取 4 次中位数，单位 ms。full、reuse、spmv 与 orbit 计时边界不同，只沿同一横行比较。点击数值可查看最小、最大值和 MAD。</p>
 <div class="tablewrap"><table><thead><tr><th>案例 · 范围</th><th>本机 CPU</th><th>本机 GPU</th><th>A40 主机 CPU</th><th>A40 GPU</th></tr></thead><tbody>
 ${keys
   .map(
     (k) =>
       `<tr><td>${esc(k)}</td>${["windows-cpu", "windows-cuda", "a40-cpu", "a40-cuda"]
         .map((c) => {
           const v = lookup(c, k);
           return `<td>${v ? `<button data-perf="${rows.indexOf(v)}">${Number(v[3]).toPrecision(4)}</button>` : "—"}</td>`;
         })
         .join("")}</tr>`,
   )
   .join(
     "",
   )}</tbody></table></div>${local.atlas ? titleLink("原始比较与精度检查", local.atlas + "accelerator/dual-reviewed/index.html") : ""}`;
}
const tasks = [
  [
    "01　给“收敛”出三张成绩单",
    "复算 demo.harmonic_methods。先固定 H=3 比较 N=7 与 64，再固定 N=64 比较 H=1、3、5。把同阶残差、补零后的全系数距离与观测幅值误差分开报告。",
    "写出数组形状与范数。用 cos³θ 的解析系数验证投影，再用相位平移作为独立检查。解释为何首阶幅值的变化可以比全谱差异小。",
    "找一个最小网格配点与 AFT 一致、加密后答案却改变的例子。如何排除初值换支？",
    ["learn/a06", "lab/alias", "lab/tail"],
  ],
  [
    "02　同频多解与稳定性",
    "选择双侧限位或硬化振子。用正反向弧长延拓扫描固定频率截面，对每个交点做定频校正。",
    "按全系数而非单幅值排重。对疑似折点减半弧长步长，用独立时间积分或单周切线核验代表点，并给出截面方向。",
    "当曲线与截面相切时，简单符号变化计数会漏掉什么？找不到第二条支能证明唯一性吗？",
    ["learn/b03", "lab/duffing", "learn/b23"],
  ],
  [
    "03　窄脉冲与摩擦耗能",
    "先用间隙 0.995 的解析脉冲校准均值。再对双切向接头逐步改变时间网格、相位原点和预载。",
    "报告接触占比、全周期耗能、最大圆盘越界、首尾记忆差。比较至少两次加密，切换次序改变时单独列表。",
    "强制把两个切向拆开截断，给出最坏力预算超限比例。说明无耗能与没有接触的区别。",
    ["lab/gap", "lab/circle", "learn/c15"],
  ],
  [
    "04　稀疏求解的成本分界",
    "选择同一正定矩阵，以已知位移制造载荷。对比无预条件、Jacobi 和直接分解。改变右端项数，单独记录初始化、计算与传输。",
    "报告原坐标相对残差和前向误差。固定线程，热身后重复，提供中位数与 MAD。GPU 计时前后同步，同时保留首次运行耗时。",
    "若缩放残差很小而原自由度缺陷仍过大，如何判定性能比较是否有效？",
    ["lab/pcg", "lab/memory", "learn/e16"],
  ],
  [
    "05　有目标的模型降阶",
    "在同一端口模型上增加模态数，按原系统重建载荷与全场位移。比较低带柔度和缺失高阶共振附近的误差。",
    "用未参与选基的频率作独立测试，给出峰频漂移、响应复误差和原方程残差。记录基底构造和单次回代成本。",
    "构造输入投影很小、输出却被近奇异动刚度放大的模态。仅按输入能量删模是否可靠？",
    ["lab/modal", "lab/resonance", "learn/d19"],
  ],
  [
    "06　用两种方法核对伴随",
    "对分布接头选一个标量响应。记录事件序列，比较直接灵敏度与伴随收缩，并做跨六个数量级的差分步长研究。",
    "先做转置内积恒等式检查，再验证方向差分。报告基点、分支标签、容差和参数单位。",
    "刻意移到开离边界，用单侧扰动说明中心差分为何可能既不等于左导数，也不等于右导数。",
    ["lab/adjoint", "lab/sensitivity", "learn/a12"],
  ],
];
function about() {
  main.innerHTML =
    heading(
      "HANDBOOK　/　读者指南",
      "如何使用这门课",
      "建议具备线性代数、常微分方程和有限元基础。先做一个可复算的小问题，再进入原库和大型模型。",
    ) +
    `<section class="panel prose"><h2 style="margin:0 0 12px">三条学习路线</h2>${[
      [
        "理论与误差",
        "a01 a02 a05 a06 a08 b01 b03 b17 b26",
        "能否分别证明离散平衡、截断充分和同支稳定？",
      ],
      [
        "摩擦与叶盘",
        "c01 c05 c10 c15 a12 d19 d26 f11 f12",
        "改变投影、网格和相位原点，观察摩擦功与周期记忆是否收敛。",
      ],
      [
        "高性能求解",
        "d02 d07 d12 a11 e01 e04 e08 e12 e16 f20",
        "用同一输入、同一物理验收标准比较装配、因子、每次回代及搬运。",
      ],
    ]
      .map(
        ([t, p, q]) =>
          `<h3>${t}</h3><p>${q}</p><div>${p
            .split(" ")
            .map(
              (id) =>
                `<a class="symbol" href="#learn/${id}">${id.toUpperCase()} · ${esc(byId[id].title)}</a>`,
            )
            .join("")}</div>`,
      )
      .join("")}
 <h2>研究作业</h2><p class="small">任选一题，提交一个使用固定输入的可执行脚本、一张误差表、一张有单位的图和一个反例。点击题目展开验收标准。</p>
 ${tasks.map(([title, goal, checks, challenge, refs]) => `<details class="project"><summary>${title}</summary><p>${goal}</p>${note("验收标准", checks)}${note("反例与追问", challenge, true)}<div class="row spaced">${refs.map((ref) => `<a class="badge" href="#${ref}">${ref.startsWith("learn/") ? byId[ref.split("/")[1]].title : LABS.find((l) => l.id === ref.split("/")[1]).title} ↗</a>`).join("")}</div></details>`).join("")}
 <h2>复算环境</h2><p>从 NHP 仓库根目录建立独立的 Python 3.11 或更高版本环境。示例在 CPU 上起步，安装可选 CUDA 后端前核对驱动、硬件、内存和库版本。</p>
 ${code('python -m pip install ".[demo,fem,amg,notebooks]"\npython -m demo.harmonic_methods\npython -m unittest -v tests.test_fourier tests.test_merged_solver_paths', "最小复核路径 · 已在虚拟环境中")}
 <p>按斜杠键搜索课程标题、函数、实验或算例。课程页按章节展开，实验可导出当前数据。错题和笔记只保存在浏览器。</p>
 <h2>版本与证据</h2><p>讲义对应 NHP 7de2c7c 的求解代码。合并点 5266a76 的双亲为 31b47f8 和 f708569。代码地图索引核心包内除初始化文件外的 ${index.length} 个 Python 模块，按算法族拆为 ${COURSE.length} 节。工具、论文和独立研究入口另有逐例索引。实现索引覆盖文件，未对每个私有函数独立授课。</p>
 <p>首页曲线由 demo.workflow.build() 与 FrequencySweep 生成，只把限位刚度换成 2 或 4，步长参数取 0.1。样本最大值仅用于定位候选峰。其他可调实验是缩小的数学模型，浏览器不执行 Python，也不测量当前 GPU。</p>
 <p>算例索引按 2c59903 的 293 个入口整理；该版本与 7de2c7c 之间只有更新日志变化。符号索引使用 59e7b35，两处 Python 排版已调整，语法树相同。Notebook 与 Python 脚本可对应同一物理问题。论文方法核验、替代模型和原文复算分别在各例说明。</p>
 ${local.atlas ? `<div class="row spaced">${titleLink("历史总册", local.atlas + "index.html")}${titleLink("三机版本与测试边界", local.atlas + "trio/index.html")}${titleLink("逐例索引", local.atlas + "case-map/index.html")}</div>` : ""}
 <h2>离线资源</h2><p>公式由 KaTeX 0.16.28 渲染，脚本、样式与 WOFF2 字体随页面提供。${local.license ? `<details class="project"><summary>KaTeX · MIT 许可</summary><pre class="break">${esc(local.license)}</pre></details>` : titleLink("MIT 许可", "vendor/KaTeX-LICENSE.txt")} 本站无需联网。仓库历史及外部参考链接需要网络，原始网格及未收录数据单独获取。</p></section>`;
}
function search() {
  modal(
    "快速定位",
    filterInput("搜索讲义、实验、源码和算例") + '<div class="spaced" id="matches"></div>',
  );
  const scope = $("#modalbody #filter");
  const pool = [
    ...COURSE.map((l) => [
      l.id.toUpperCase(),
      l.title,
      "#learn/" + l.id,
      [l.question, l.intuition, ...l.sources].join(" "),
    ]),
    ...LABS.map((l) => ["实验", l.title, "#lab/" + l.id, l.question]),
    ...index.map((p) => ["源码", p, "", SYMBOLS[p][1].map((a) => a[0]).join(" ")]),
    ...CASES.map(([p, t], i) => ["算例", t, "#case/" + i, p + " " + (studies[p] || []).join(" ")]),
  ];
  function show() {
    const q = scope.value;
    const out = pool
      .filter(([tag, t, u, d]) => match([tag, t, d].join(" "), q))
      .sort((a, b) => Number(match(b[1], q)) - Number(match(a[1], q)));
    $("#matches").innerHTML =
      `<small>${out.length} 项</small>` +
      out
        .map(([tag, t, u]) =>
          u ? `<a class="result" href="${u}"><span class="tag">${tag}</span>　${esc(t)}</a>` : file(t),
        )
        .join("");
  }
  scope.oninput = show;
  scope.onkeydown = (e) => {
    if (e.key === "Enter") $("#matches :is(a,button)")?.click();
  };
  scope.focus();
  show();
}
function render() {
  const [raw, id] = (location.hash || "#home").slice(1).split("?")[0].split("/");
  const h = { home, learn: lesson, lab, cases, case: casePage, map: architecture, notes, about },
    key = Object.hasOwn(h, raw) ? raw : "home";
  if (dialog.open) dialog.close();
  progress();
  $$("nav a").forEach((el) =>
    el.classList.toggle("on", el.hash === "#" + (key === "case" ? "cases" : key)),
  );
  h[key](id);
  window.scrollTo(0, 0);
  document.title = (main.querySelector("h1")?.textContent || "研习室") + " · NHP 研习室";
}
document.addEventListener("click", async (e) => {
  const a = e.target.closest("a"),
    b = e.target.closest("button");
  if (a && dialog.open && a.getAttribute("href").startsWith("#")) dialog.close();
  if (!b) return;
  if (b.hasAttribute("data-top")) window.scrollTo(0, 0);
  if (b.hasAttribute("data-menu")) b.setAttribute("aria-expanded", $(".side").classList.toggle("open"));
  if (b.hasAttribute("data-file")) showFile(b.dataset.file);
  if (b.hasAttribute("data-perf")) {
    const [c, t, m, v, lo, hi, mad] = local.performance[+b.dataset.perf];
    modal(
      esc(c + " · " + t + " · " + m),
      stats([
        ["最小 / ms", lo],
        ["最大 / ms", hi],
        ["MAD / ms", mad],
      ]) + note("中位数", v + " ms，4 次计时。MAD 为到中位数的绝对偏差中位数。"),
    );
  }
  if (b.hasAttribute("data-copy")) {
    const pre = b.parentNode.nextElementSibling;
    try {
      await navigator.clipboard.writeText(pre.textContent);
      b.textContent = "已复制";
    } catch {
      let r = document.createRange();
      r.selectNodeContents(pre);
      window.getSelection().removeAllRanges();
      window.getSelection().addRange(r);
      b.textContent = "已选中，请复制";
    }
  }
});
$("#search").onclick = search;
$("#close").onclick = () => dialog.close();
document.addEventListener("keydown", (e) => {
  if (e.key === "/" && !/INPUT|TEXTAREA|SELECT/.test(e.target.tagName) && !dialog.open) {
    e.preventDefault();
    search();
  }
});
window.addEventListener("hashchange", render);
window.addEventListener("DOMContentLoaded", render, { once: true });
const viewAll = (t, u) => `<a href="#${u}">${t}　→</a>`;
const heading = (tag, h, s) =>
  `<div class="head"><div class="eyebrow">${tag}</div><h1>${h}</h1><p class="lead">${s}</p></div>`;
const jump = (id) =>
  `<a class="jump" href="#learn/${id}"><span><b class="num">${id.toUpperCase()}</b>　${esc(byId[id].title)}</span> →</a>`;
const file = (p, label) =>
  `<button class="codebtn" data-file="${esc(p)}">${esc(p)}${label ? `<span>${esc(label)}</span>` : ""}</button>`;
const titleLink = (name, url) =>
  `<a href="${esc(url)}" target="_blank" rel="noopener">${esc(name)} ↗</a>`;
const btn = (title, to, light = false) =>
  `<a class="btn ${light ? "ghost" : ""}" href="#${to}">${title}</a>`;
const code = (text, name = "Python") =>
  `<div class="figline codebar"><span class="small">${name}</span><button data-copy>复制代码</button></div><pre class="break"><code>${esc(text)}</code></pre>`;
const note = (h, p, warn = false) =>
  `<div class="callout ${warn ? "warn" : ""}"><strong>${h}</strong><p>${p}</p></div>`;
const colors = ["#007669", "#df682c", "#6476b6", "#aa557e", "#867337"];
const legend = (series) =>
  `<div class="legend">${series.map((s, i) => `<span><i style="color:${colors[i]}"></i>${esc(s.name)}</span>`).join("")}</div>`;
const tick = (x) =>
  x === 0
    ? "0"
    : Math.abs(x) < 0.001 || Math.abs(x) > 9999
      ? x.toExponential(1)
      : Number(x.toPrecision(4)).toString();
const seq = (n, f) => Array.from({ length: n }, (_, i) => f(i)).join("");
const pathD = (p, x, y) =>
  p.map(([a, b], i) => (i ? "L" : "M") + x(a).toFixed(2) + " " + y(b).toFixed(2)).join("");
function plot(r, hero = false) {
  const W = 630,
    H = hero ? 269 : 302,
    L = hero ? 46 : 72,
    B = H - 42,
    R = W - 19,
    T = 31;
  const data = r.series.flatMap((s) => s.points),
    xs = data.map((p) => p[0]),
    ys = data.map((p) => p[1]);
  if (r.marker != null) xs.push(r.marker);
  let x0 = Math.min(...xs),
    x1 = Math.max(...xs),
    y0 = Math.min(...ys),
    y1 = Math.max(...ys);
  if (hero) {
    x0 = 4;
    x1 = 8;
    y0 = 0;
    y1 = 4;
  }
  if (x0 === x1) {
    x0 -= 1;
    x1 += 1;
  }
  if (y0 === y1) {
    y0 -= 0.5;
    y1 += 0.5;
  }
  if (!hero) {
    const pad = (y1 - y0) * 0.055;
    y0 -= pad;
    y1 += pad;
  }
  if (r.equal) {
    const cx = (x0 + x1) / 2,
      cy = (y0 + y1) / 2,
      scale = Math.max((x1 - x0) / (R - L), (y1 - y0) / (B - T));
    x0 = cx - (scale * (R - L)) / 2;
    x1 = cx + (scale * (R - L)) / 2;
    y0 = cy - (scale * (B - T)) / 2;
    y1 = cy + (scale * (B - T)) / 2;
  }
  const X = (x) => L + ((x - x0) / (x1 - x0)) * (R - L),
    Y = (y) => B - ((y - y0) / (y1 - y0)) * (B - T);
  const v = (a, b, c, d) => `<path d="M${a} ${b}L${c} ${d}" stroke="#dee7e3" stroke-width="1"/>`;
  const nx = hero ? 4 : 5;
  let svg = seq(nx + 1, (i) => {
    const x = x0 + (i * (x1 - x0)) / nx;
    return (
      v(X(x), B, X(x), T) +
      `<text x="${X(x)}" y="${B + 21}" text-anchor="${i === nx && !hero ? "end" : "middle"}">${tick(x)}</text>`
    );
  });
  svg += seq(5, (i) => {
    const y = y0 + (i * (y1 - y0)) / 4;
    return (
      v(L, Y(y), R, Y(y)) + `<text x="${L - 10}" y="${Y(y) + 4}" text-anchor="end">${tick(y)}</text>`
    );
  });
  svg += `<text class="label" x="${L}" y="16">${esc(r.y)}</text><text class="label" x="${(L + R) / 2}" y="${H - 3}" text-anchor="middle">${esc(r.x)}</text>`;
  if (hero)
    svg += `<defs><linearGradient id="wash" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#00947d" stop-opacity=".22"/><stop offset="1" stop-color="#00947d" stop-opacity=".01"/></linearGradient></defs><path fill="url(#wash)" d="${pathD(r.series[0].points, X, Y)}L${R} ${B}H${L}Z"/>`;
  r.series.forEach((s, i) => {
    if (!s.dots)
      svg += `<path d="${pathD(s.points, X, Y)}" fill="none" stroke="${colors[i]}" stroke-linecap="round" stroke-linejoin="round" stroke-width="${hero ? 3 : 2.5}" ${hero && i ? 'stroke-dasharray="6 5"' : ""}/>`;
    if (s.dots || (s.points.length < 12 && !hero))
      svg += s.points
        .map(
          ([x, y]) =>
            `<circle cx="${X(x)}" cy="${Y(y)}" r="4" fill="${colors[i]}" stroke="#fff" stroke-width="1.3"/>`,
        )
        .join("");
  });
  if (r.marker != null) {
    const p = X(r.marker);
    svg += `<path d="M${p} ${T}V${B}" stroke="#243e3c" stroke-dasharray="4 4"/>`;
    if (hero) {
      const y = Y(Number(r.stats[0][1])),
        left = p > X(5.9) ? p - 139 : p + 10,
        top = Math.max(T + 3, y - 37);
      svg += `<circle cx="${p}" cy="${Y(Number(r.stats[1][1]))}" r="5" fill="#df682c" stroke="white" stroke-width="2"/><circle cx="${p}" cy="${y}" r="10" fill="#00695e" opacity=".18"/><circle cx="${p}" cy="${y}" r="5" fill="#00695e" stroke="white" stroke-width="2"/><rect x="${left}" y="${top}" width="129" height="30" rx="6" fill="#163e3b"/><text class="pointlabel" x="${left + 64.5}" text-anchor="middle" y="${top + 20}">k=2 · ${Number(r.stats[0][1]).toFixed(3)}</text>`;
    }
  }
  return `<svg class="figure" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(r.series.map((s) => s.name).join("、") + " · " + r.x + " 与 " + r.y)}">${svg}</svg>`;
}
function mini(key) {
  const line = (d, c = "#007669", width = 2.1) =>
    `<path d="${d}" stroke="${c}" fill="none" stroke-width="${width}" stroke-linejoin="round" stroke-linecap="round"/>`;
  const orange = "#dd713a",
    grid = "#a3c6bb";
  const waves = (f, x = 2) =>
    line(Array.from({ length: 105 }, (_, i) => (i ? "L" : "M") + (i + x) + " " + f(i)).join(" "));
  const shapes = {
    a: waves((i) => 23 - 14 * Math.sin(i * 0.12) - 5 * Math.sin(i * 0.31)) + line("M2 23H106", grid, 1),
    b: line("M4 40C40 40 103 37 73 24C46 13 24 6 103 4") + line("M5 39C36 37 44 20 88 7", orange, 1.6),
    c: line("M12 35L37 10H96L71 35Z") + line("M12 35L70 35", orange, 2.5),
    d:
      seq(6, (i) =>
        line(`M${6 + i * 16} 37l13 -29M${6 + i * 16} 37l29 -29`, i === 3 ? orange : grid, 1.4),
      ) + seq(3, (i) => line(`M${6 + i * 6.5} ${37 - i * 14.5}h93`, "#007669", 1.6)),
    e: seq(4, (i) =>
      line(`M4 ${9 + i * 9}h${22 + i * 9}m5 0H85m5 0h14`, i === 2 ? orange : "#007669", 4),
    ),
    f:
      line("M17 9L4 23L17 37M91 9L104 23L91 37", orange) +
      waves((i) => 23 - 12 * Math.sin(i * 0.16) * Math.sin((i * PI) / 104)).replace(
        'd="',
        'transform="translate(22 0) scale(.6 1)" d="',
      ),
  };
  return `<svg class="mini" viewBox="0 0 112 46" aria-hidden="true">${shapes[key]}</svg>`;
}
const PI = Math.PI;
function home() {
  const last = byId[state.last] || COURSE[0];
  main.innerHTML = `<section class="hero">
 <div><div class="eyebrow">计算力学　/　博士生课程</div><h1>非线性振动<br><em>与谐波平衡</em></h1>
 <p class="intro">从一条频响曲线出发，推导控制方程，跟读求解器源码，再用真实算例检验每一步近似。</p>
 <div class="row">${btn(last.id === "a01" && !state.done.a01 ? "开始学习　→" : "继续学习 · " + last.id.toUpperCase() + "　→", "learn/" + last.id)}${btn("探索数值实验", "lab/gap", true)}</div>
 <div class="facts"><span><b>${COURSE.length}</b> 节讲义</span><span><b>${LABS.length}</b> 个实验</span><span><b>${CASES.length}</b> 个算例入口</span></div></div>
 <div class="plotbox"><div class="figline"><h3>双自由度间隙振子</h3><span class="badge">H3 · 事件积分</span></div>
 ${legend([{ name: "限位刚度 k = 2" }, { name: "限位刚度 k = 4" }])}<div class="pointer" id="live"></div>
 <label class="range">角频率 ω<input type="range" min="4" max="8" step=".01" value="6.05" aria-label="角频率"><output id="omega"></output></label>
 <div class="figline tiny"><span>拖动滑杆查看曲线插值</span>${viewAll("查看原算例", "case/" + caseNo("demo/workflow.py"))}</div></div>
 </section>
 <section class="section"><div class="bar"><h2>课程路径</h2>${viewAll("专题路线与研究作业", "about")}</div><div class="grid">${Object.entries(
   tracks,
 )
   .map(
     ([k, [t, s]], i) =>
       `<a class="card" href="#learn/${k}01">${mini(k)}<div class="num">0${i + 1}　/　${k.toUpperCase()}</div><h3>${t}</h3><p>${s}</p><div class="figline"><span>${part(k).length} 节　·　已完成 ${part(k).filter((l) => state.done[l.id]).length}</span><span class="next">↗</span></div></a>`,
   )
   .join("")}</div></section>
 <section class="section"><div class="bar"><h2>带着问题读源码</h2>${viewAll("全部入口", "cases")}</div><div class="grid">${[
   ["gap", "短接触为何消失？", "拖动网格，观察一个完整脉冲如何从采样中消失。"],
   ["pcg", "迭代次数能代表成本吗？", "改变刚度反差，比较 CG 和预条件共轭梯度。"],
   ["parallel", "什么时候值得上 GPU？", "把传输、分块和固定开销放进同一张账单。"],
 ]
   .map(
     ([id, t, s]) =>
       `<a class="card" href="#lab/${id}"><span class="overline">EXPERIMENT / ${id.toUpperCase()}</span><h3>${t}</h3><p>${s}</p>进入实验　→</a>`,
   )
   .join("")}</div></section>`;
  const range = $(".plotbox input");
  function redraw() {
    const w = +range.value,
      r = LABS[0].run([w]);
    r.y = "第一自由度基频幅值 A₁";
    r.x = "角频率 ω (rad/s)";
    $("#live").innerHTML = plot(r, true);
    $("#omega").value = w.toFixed(2) + " rad/s";
  }
  range.oninput = redraw;
  redraw();
  function move(e) {
    const rect = $("#live").getBoundingClientRect();
    range.value = 4 + (4 * (((e.clientX - rect.left) * 630) / rect.width - 46)) / 565;
    redraw();
  }
  $("#live").onpointerdown = (e) => {
    $("#live").setPointerCapture(e.pointerId);
    move(e);
  };
  $("#live").onpointermove = (e) => {
    if (e.buttons === 1) move(e);
  };
}
const caseNo = (p) => CASES.findIndex((c) => c[0] === p);
function side(id, labMode = false) {
  const links = labMode
    ? LABS.map(
        (l, i) =>
          `<a href="#lab/${l.id}" class="${l.id === id ? "on" : ""}"><b class="num">${String(i + 1).padStart(2, "0")}</b>${l.title}</a>`,
      ).join("")
    : Object.entries(tracks)
        .map(
          ([t, [name]]) =>
            `<details ${t === id[0] ? "open" : ""}><summary>${t.toUpperCase()}　${name}</summary>${part(
              t,
            )
              .map(
                (l) =>
                  `<a href="#learn/${l.id}" class="${id === l.id ? "on" : ""}"><b class="num">${l.id.toUpperCase()}</b>${esc(l.title)}<span class="ok">${state.done[l.id] ? "✓" : ""}</span></a>`,
              )
              .join("")}</details>`,
        )
        .join("");
  return `<button class="mobile btn ghost" data-menu aria-expanded="false">☰　${labMode ? "实验" : "课程"}目录</button><aside class="side"><div class="tiny">${labMode ? "可调实验" : "课程目录"}　/　${labMode ? LABS.length : COURSE.length}</div>${links}</aside>`;
}
function sidePosition() {
  const el = $(".side a.on");
  if (el && el.offsetTop > $(".side").clientHeight * 0.65) $(".side").scrollTop = el.offsetTop - 125;
}
function qBlock(l) {
  const a = state.answers[l.id],
    q = l.quiz,
    attempt = a != null,
    right = a === q.answer;
  return `<div class="eyebrow">随堂自测</div><h3 class="spaced">${rich(q.q)}</h3>${q.options.map((v, i) => `<button class="answer ${a === i ? (right ? "correct" : "wrong") : ""}" data-answer="${i}" aria-pressed="${a === i}"><b>${"ABC"[i]}</b>${rich(v)}</button>`).join("")}<div aria-live="polite">${attempt ? note(right ? "回答正确" : "再想一步", rich(q.why), !right) : ""}</div>`;
}
const commands = {
  e02: [
    "python -m research.sparse_solvers.run spectrum --methods Torch-J-8 CPU-J --repeat 3",
    "固定问题与右端项，核对线程池、步数及真残差。",
  ],
  e04: [
    "python -m research.cuda_fem.benchmark --case rotor --repeat 4 --warp",
    "加上 --warp 才会包含 Warp 后端。核对模型输入与可用设备。",
  ],
  e10: [
    "python -m research.sparse_solvers.gyro --methods Static-SuperLU --cuda-replay",
    "删除 --cuda-replay 为 CPU 复核基准。只改变残差筛查路径。",
  ],
  e11: [
    "python -m research.sparse_solvers.run spectrum --methods GPU-J GPU-Graph --repeat 3",
    "需 CUDA。分别计入首次捕获与稳态重放的代价。",
  ],
  e17: [
    "python -m research.sparse_solvers.m3e Utemp20m --methods CPU-Checked --trace --maxiter 1500 --interval 1 --rtol 1e-8",
    "需大型稀疏输入和充足内存。算例库内的 16 步用于同工作量比较。此处给出严格求解的迭代上限。",
  ],
  e18: [
    "python -m research.cuda_fem.warp_distributed --device cuda:0 --repeat 3 --compare",
    "需 CUDA。与同参数 --device cpu 比较，对每种实现分别验收。",
  ],
};
function lesson(id) {
  const l = byId[id] || byId[state.last] || COURSE[0],
    i = COURSE.indexOf(l);
  id = l.id;
  state.last = id;
  save();
  const labs = LABS.filter((x) => x.lesson === id);
  const related = { a: "alias", b: "fold", c: "friction", d: "pcg", e: "parallel", f: "frf" };
  const test = "python -m unittest -v " + l.test.replace(/\.py$/, "").replaceAll("/", ".");
  const examples = CASES.filter((r) => studies[r[0]]?.[0] === id && r[0] !== l.casePath);
  main.innerHTML = `<div class="reader layout">${side(id)}
 <article><section class="panel prose"><div class="figline"><div class="eyebrow">${id.toUpperCase()}　/　${tracks[id[0]][0]}</div><span class="tiny">${i + 1} / ${COURSE.length}</span></div><h1>${esc(l.title)}</h1>
 <p class="question">${rich(l.question)}</p>${labs.length ? `<div class="row">${labs.map((x) => `<a class="badge" href="#lab/${x.id}">实验 · ${x.title} ↗</a>`).join("")}</div><br>` : ""}<p>${rich(l.intuition)}</p><div class="math" tabindex="0">${math(l.math, true)}</div>
 <h2>从假设推到算法</h2><ol>${l.derive.map((s) => `<li>${rich(s)}</li>`).join("")}</ol>
 ${note("算一遍", rich(l.example))}
 <h3>计算代价</h3><p>${rich(l.cost)}</p>${note("适用边界", rich(l.limit), true)}
 ${commands[id] ? `<h2>专项复算</h2><p class="small">${commands[id][1]}</p>${code(commands[id][0], "可选后端 · 运行前核实设备和数据")}` : ""}
 ${l.python ? `<h2>动手复算</h2><p class="small">在 NHP 仓库根目录执行，先核对所需的可选依赖。</p>${code(l.python)}` : ""}
 </section><section class="panel"><h2>算例与实验</h2>
 <div class="spaced">${[caseMap[l.casePath], ...examples].map((row) => caseLine(row)).join("")}</div>
 ${(labs.length ? labs : LABS.filter((x) => x.id === related[id[0]])).map((x) => `<a class="jump" href="#lab/${x.id}"><span>${labs.length ? "本节" : "本章相关"}实验　·　${x.title}</span> →</a>`).join("")}
 </section><section class="panel"><h2>跟读实现</h2><p class="small spaced">点击模块查看符号、行号和源码入口。复核时请在仓库根目录运行。</p>
 ${l.sources.map((p) => file(p, SYMBOLS[p]?.[0])).join("")}
 ${code(test, "模块回归 · 可选数据或设备缺失时可能跳过")}${file(l.test, "查看测试断言")}
 <div class="row">${l.refs.map((p) => docLink(p)).join("")}</div>
 </section><section id="quiz" class="panel">${qBlock(l)}</section>
 <section class="panel"><div class="bar"><h3>本节笔记</h3><a href="#notes">学习记录 →</a></div><textarea rows="3" aria-label="本节笔记" placeholder="写下推导中的疑问、要检验的参数或复算观察…">${esc(state.notes[id] || "")}</textarea>
 <div class="figline"><small id="saved">${persist ? "仅保存在当前浏览器" : "浏览器禁用了本地存储"}</small><button class="btn" id="done">${state.done[id] ? "✓ 已学完 · 撤销" : "标记学完　✓"}</button></div></section>
 <div class="ret">${i ? `<a href="#learn/${COURSE[i - 1].id}">← ${esc(COURSE[i - 1].title)}</a>` : '<a href="#home">← 课程总览</a>'}${i < COURSE.length - 1 ? viewAll(esc(COURSE[i + 1].title), "learn/" + COURSE[i + 1].id) : viewAll("查看学习记录", "notes")}</div></article></div>`;
  sidePosition();
  $("#quiz").onclick = (e) => {
    let b = e.target.closest("[data-answer]");
    if (!b) return;
    state.answers[id] = +b.dataset.answer;
    save();
    $("#quiz").innerHTML = qBlock(l);
    $('[data-answer="' + state.answers[id] + '"]').focus({ preventScroll: true });
  };
  $("textarea").oninput = (e) => {
    state.notes[id] = e.target.value;
    save();
    $("#saved").textContent = persist ? "已保存在此浏览器" : "本次会话暂存，请导出笔记";
  };
  $("#done").onclick = (e) => {
    state.done[id] = !state.done[id];
    save();
    e.target.textContent = state.done[id] ? "✓ 已学完 · 撤销" : "标记学完　✓";
    $(".side a.on .ok").textContent = state.done[id] ? "✓" : "";
  };
}
function lab(id) {
  const l = LABS.find((v) => v.id === id) || LABS[0];
  const cached = new URLSearchParams(location.hash.split("?")[1] || "");
  const inputs = l.controls
    .map(
      ([t, min, max, step, init], i) =>
        `<label class="range">${esc(t)}<input data-param="${i}" type="range" min="${min}" max="${max}" step="${step}" value="${esc(cached.get("p" + i) ?? init)}"><output></output></label>`,
    )
    .join("");
  main.innerHTML = `<div class="reader layout">${side(l.id, true)}<article>
 <div class="panel labpanel"><div class="figline"><div class="eyebrow">${l === LABS[0] ? "NHP 计算曲线 · 插值" : "浏览器计算 · 教学模型"}</div><button id="reset" class="small">↺ 重置参数</button></div>
 <h1>${l.title}</h1><p class="lead">${esc(l.question)}</p>
 <div class="controls">${inputs}</div><div id="chart"></div>
 <div class="row spaced"><button class="btn ghost" id="download">导出曲线 CSV</button><button class="btn ghost" id="remember">固定参数到地址栏</button></div></div>
 <div class="panel"><h3>回到推导和实现</h3>${jump(l.lesson)}${caseLine(caseMap[byId[l.lesson].casePath])}${l.id === "parallel" && local.performance ? performanceView() : ""}</div></article></div>`;
  sidePosition();
  const controls = $$(".controls input");
  let last;
  function draw() {
    const par = controls.map((x) => {
      x.nextElementSibling.value = x.value;
      return Number(x.value);
    });
    last = l.run(par);
    $("#chart").innerHTML =
      legend(last.series) + plot(last) + stats(last.stats) + note("观察与判断", esc(last.note));
  }
  controls.forEach((x) => (x.oninput = draw));
  draw();
  $("#reset").onclick = () => {
    controls.forEach((x, i) => (x.value = l.controls[i][4]));
    draw();
    history.replaceState(null, "", "#lab/" + l.id);
  };
  $("#remember").onclick = (e) => {
    history.replaceState(
      null,
      "",
      "#lab/" + l.id + "?" + controls.map((x, i) => "p" + i + "=" + x.value).join("&"),
    );
    e.target.textContent = "已写入当前地址";
  };
  $("#download").onclick = () => {
    const csvCell = (x) => (typeof x === "number" ? x : '"' + String(x).replaceAll('"', '""') + '"');
    const rows = [
      ["序列", last.x, last.y, ...l.controls.map((c) => c[0])],
      ...last.series.flatMap((s) =>
        s.points.map((p) => [s.name, ...p, ...controls.map((x) => Number(x.value))]),
      ),
    ];
    download(
      "nhp-" + l.id + ".csv",
      "\ufeff" + rows.map((row) => row.map(csvCell).join(",")).join("\r\n"),
      "text/csv",
    );
  };
}
function stats(pairs) {
  return `<div class="stats" aria-live="polite">${pairs.map(([k, v]) => `<div class="stat"><small>${esc(k)}</small><b>${esc(v)}</b></div>`).join("")}</div>`;
}
function download(name, txt, type) {
  const u = URL.createObjectURL(new Blob([txt], { type })),
    a = document.createElement("a");
  a.href = u;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(u), 3000);
}
const docLink = (p) =>
  local.files?.[p]
    ? `<button data-file="${esc(p)}" class="symbol">${esc(p)}</button>`
    : titleLink(p, root + p);
function modal(name, html) {
  $("#modalname").textContent = name;
  $("#modalbody").innerHTML = html;
  if (!dialog.open) dialog.showModal();
  dialog.scrollTop = 0;
}
function showFile(p) {
  const [info, names] = SYMBOLS[p] || [
      p.endsWith(".md") ? "专题文档" : "关注输入、断言与失败分支。",
      [],
    ],
    src = local.files?.[p];
  const link = local.portable ? "" : titleLink("打开原文件", root + p);
  const rendered = local.refs?.[p];
  modal(
    p,
    `<p class="lead">${esc(info)}</p><div class="row spaced">${link}${rendered ? titleLink("离线图文版", rendered) : ""}${src ? '<button class="small" id="savefile">保存源文件 ↓</button>' : ""}</div>
 <div class="spaced">${names.map(([s, start, end]) => `<button class="symbol" data-lines="${start},${end}">${esc(s)} · L${start}</button>`).join("")}</div>
 <div id="source"></div><div class="spaced"><strong>关联讲义</strong>${COURSE.filter((l) =>
   [...l.sources, ...l.refs, l.test].includes(p),
 )
   .map((l) => jump(l.id))
   .join("")}</div>`,
  );
  function display(a, b) {
    if (!src) {
      $("#source").innerHTML =
        `<p class="spaced">${titleLink("在固定版本查看 L" + a + "–" + b, "https://github.com/tianshao1992/nhp/blob/59e7b354401c35dbd1a385c914ecef413c367c99/" + p + "#L" + a + "-L" + b)}</p>`;
      return;
    }
    const readable = p.endsWith(".ipynb")
      ? JSON.parse(src).cells.map((cell, i) => {
          const text = Array.isArray(cell.source) ? cell.source.join("") : cell.source;
          return "# %% [" + cell.cell_type + " " + (i + 1) + "]\n" + text;
        }).join("\n\n")
      : src;
    const lines = readable.split("\n");
    b = b || lines.length;
    $("#source").innerHTML =
      `<div class="figline spaced"><small>${a}–${b} 行　/　${lines.length}</small><button id="whole" class="small">查看全文</button></div><pre class="modalcode">${lines
        .slice(a - 1, b)
        .map((v, i) => `<i>${String(a + i).padStart(4)}</i>${esc(v)}`)
        .join("\n")}</pre>`;
    $("#whole").onclick = () => display(1);
  }
  if (src) {
    $("#savefile").onclick = () => download(p.split("/").pop(), src, "text/plain");
    display(1);
  }
  $$("[data-lines]").forEach(
    (b) =>
      (b.onclick = () => {
        display(...b.dataset.lines.split(",").map(Number));
        $("#source").scrollIntoView({ block: "nearest" });
      }),
  );
}
const foldText = (v) => String(v).toLowerCase().normalize("NFKC");
const match = (v, q) =>
  foldText(q)
    .trim()
    .split(/\s+/)
    .every((s) => foldText(v).includes(s));
function caseLine(r) {
  if (!r) return "";
  const [p, title] = r;
  return `<a class="file" href="#case/${caseNo(p)}"><span><b>${esc(title)}</b><small>${esc(p)}</small></span><span class="tag">${p.endsWith(".py") ? "PY" : "NB"} ↗</span></a>`;
}
const filterInput = (label) =>
  `<input type="search" id="filter" class="field" aria-label="${label}" placeholder="${label}">`;
function cases(group = "all") {
  main.innerHTML =
    heading(
      "CASE LIBRARY　/　算例库",
      "从算例反查数值方法",
      "233 个 Python 入口与 60 本 Notebook，含辅助工具、论文类比和研究脚本。逐例给出任务、做法与验收边界。",
    ) +
    `<section class="panel"><div class="filters">${filterInput("按名称、目标、路径或算法筛选")}<select id="type" aria-label="文件类型"><option value="">所有文件</option><option value=".py">Python 脚本</option><option value=".ipynb">Notebook</option></select></div>
 <div class="bar"><div class="tabs">${Object.entries({
   all: "全部",
   demo: "示范",
   research: "研究",
   papers: "论文",
   docs: "方法及文档",
   nhp: "工具",
 })
   .map(([k, v]) => `<button data-region="${k}">${v}</button>`)
   .join("")}</div><small id="total"></small></div><div class="list"></div></section>`;
  function show() {
    const rows = CASES.filter(
      ([p, t, , k]) =>
        (group === "all" || p.split("/")[0] === group) &&
        p.endsWith($("#type").value) &&
        match([p, t, k, ...(studies[p] || [])].join(" "), $("#filter").value),
    );
    $$("[data-region]").forEach((b) => b.classList.toggle("on", b.dataset.region === group));
    $("#total").textContent = rows.length + " / " + CASES.length;
    $(".list").innerHTML =
      rows.map(caseLine).join("") || '<p class="empty">没有匹配的算例，请调整筛选条件。</p>';
  }
  $$("[data-region]").forEach(
    (b) =>
      (b.onclick = () => {
        group = b.dataset.region;
        show();
      }),
  );
  $("#filter").oninput = $("#type").onchange = show;
  show();
}
function casePage(id) {
  const row = CASES[id] || CASES[0],
    [p, t, cmd, kind] = row;
  const [l, goal, method, check] = studies[p] || [],
    evidence = local.evidence?.[p];
  const ids = new Set([l, ...COURSE.filter((l) => l.casePath === p).map((l) => l.id)].filter(Boolean));
  const nav = +id + 1;
  main.innerHTML =
    heading(`${esc(kind)}　/　${Number(id) + 1} · ${CASES.length}`, esc(t), esc(p)) +
    `<div class="split casegrid"><section class="panel prose"><h2 style="margin-top:0">要回答的问题</h2><p>${esc(goal || t)}</p><h3>数值路线</h3><p>${esc(method || kind)}</p>${note("怎样核验", esc(check || "检查原始方程、离散误差与分支。"), true)}
 <h3>复算入口</h3>${file(p, p.endsWith("ipynb") ? "查看原始 Notebook" : "阅读源程序")}
 ${cmd ? code(cmd, "命令模板 · 在仓库根目录核对参数后执行") : code('jupyter lab "' + p + '"', "安装 JupyterLab 后，用干净内核顺序执行")}
 ${p.endsWith(".ipynb") && local.files ? '<p class="small">内嵌副本只保留单元内容和运行所需元数据，已移除既有输出。复算还需原仓库及相应输入。</p>' : ""}<p class="small">命令中的方括号、相对输入目录与输出位置需要按工况替换。部分入口需要单独取得网格、试验数据或可选后端。运行前检查源码说明、已有文件和计算规模。</p></section>
 <div><section class="panel"><h2>对应讲义</h2>${[...ids].map(jump).join("")}</section>
 ${evidence ? `<section class="panel"><h3>历史算例记录</h3><p class="small spaced">执行版本 2c59903，图文版次 ${esc(evidence[3] || "见分册")}。执行成功不能替代物理验证。</p><div class="row spaced">${["逐例图表", "运行记录", "覆盖依据"].map((z, i) => titleLink(z, local.atlas + evidence[i])).join("")}</div></section>` : ""}
 <div class="ret"><a href="#cases">← 算例库</a>${nav < CASES.length ? viewAll("下一例", "case/" + nav) : ""}</div></div></div>`;
}
