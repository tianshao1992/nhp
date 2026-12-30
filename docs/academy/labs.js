// Deterministic numerical miniatures. The full NHP sweep is drawn separately.
window.LABS = [];
{
  const tau = 2 * Math.PI,
    { sin, cos, sqrt, abs, max, min, exp, log10, PI } = Math;
  const range = (n, f) => Array.from({ length: n }, (_, i) => f(i)),
    curve = (n, a, b, f) =>
      range(n + 1, (i) => {
        const x = a + ((b - a) * i) / n;
        return [x, f(x)];
      });
  const line = (name, points) => ({ name, points }),
    fmt = (n) => Number(n.toPrecision(5)).toString();
  const lab = (id, lesson, title, question, controls, run) =>
    LABS.push({ id, lesson, title, question, controls, run });
  lab(
    "frf",
    "a01",
    "双自由度间隙振子",
    "把限位刚度从 2 换到 4。对比两条由 NHP 实际生成的 H3 曲线，观察第一自由度的基频幅值。",
    [["角频率 ω / rad·s⁻¹", 4, 8, 0.01, 6.34]],
    ([w]) => {
      const val = (k) => {
        const d = FRF[k],
          i = Math.max(
            1,
            d.findIndex((p) => p[0] >= w),
          );
        const [x, y] = d[i - 1],
          [u, v] = d[i];
        return y + ((v - y) * (w - x)) / (u - x);
      };
      return {
        series: [line("k = 2", FRF[2]), line("k = 4", FRF[4])],
        x: "ω (rad/s)",
        y: "A₁",
        marker: w,
        stats: [
          ["k = 2", fmt(val(2))],
          ["k = 4", fmt(val(4))],
          ["幅值变化", fmt(val(4) - val(2))],
        ],
        note: "曲线按弧长顺序绘制。滑杆处采用邻点线性插值。样本最大值分别位于 6.3398 和 6.3909 rad/s 附近。请用 PeakTrack 求驻点，并以更高谐波阶验证。",
      };
    },
  );
  lab(
    "alias",
    "a05",
    "混叠如何伪造谐波",
    "把 cos³θ 投影到直流和基频。改变采样数和首点相位，对照连续投影 0.75 cosθ。",
    [
      ["等距点数 N", 3, 16, 1, 4],
      ["采样起点 / °", 0, 90, 1, 0],
    ],
    ([n, deg]) => {
      const pts = range(n, (i) => {
        let x = ((i * tau) / n + (deg * PI) / 180) % tau;
        return [x, cos(x) ** 3];
      }).sort((p, q) => p[0] - q[0]);
      const proj = (f) => pts.reduce((s, [x, y]) => s + f(x) * y, 0) / n;
      let a = 2 * proj(cos),
        b = 2 * proj(sin),
        dc = proj(() => 1);
      return {
        x: "θ (rad)",
        y: "f",
        series: [
          line(
            "原力",
            curve(200, 0, tau, (x) => cos(x) ** 3),
          ),
          line(
            "采样投影",
            curve(200, 0, tau, (x) => dc + a * cos(x) + b * sin(x)),
          ),
          line(
            "精确基频",
            curve(200, 0, tau, (x) => 0.75 * cos(x)),
          ),
          { name: "样点", points: pts, dots: true },
        ],
        stats: [
          ["直流", dc.toFixed(4)],
          ["余弦项", a.toFixed(4)],
          ["正弦项", b.toFixed(4)],
        ],
        note:
          n === 3
            ? "三次项被采成常数，改变相位可改变伪直流。"
            : n === 4
              ? "三次项与负基频在网格上重合。移动采样起点能把误差从余弦槽移到正弦槽。"
              : "此例 N≥5 时基频与直流恢复。投影曲线仍缺少三次分量，因为只保留了 H1。",
      };
    },
  );
  lab(
    "tail",
    "a08",
    "谱截断与尖角",
    "让位移余弦经过单侧限位，直接用接触弧的解析积分重建反力。高阶何时开始影响峰值？",
    [
      ["保留阶数 H", 1, 50, 1, 5],
      ["间隙 g", 0, 0.99, 0.01, 0.87],
    ],
    ([h, g]) => {
      const t = Math.acos(g),
        I = (k) => (k ? sin(k * t) / k : t),
        c = range(h + 1, (k) => (I(k - 1) + I(k + 1) - 2 * g * I(k)) / PI);
      c[0] /= 2;
      let y = (x) => c.reduce((s, a, k) => s + a * cos(k * x), 0),
        p = curve(600, -PI, PI, y);
      return {
        series: [
          line(
            "精确力",
            curve(600, -PI, PI, (x) => max(0, cos(x) - g)),
          ),
          line("截断重建", p),
        ],
        x: "θ (rad)",
        y: "f",
        stats: [
          ["峰值偏差", fmt(y(0) - (1 - g))],
          ["最小重建力", fmt(min(...p.map((v) => v[1])))],
          ["接触占比", ((100 * t) / PI).toFixed(1) + "%"],
        ],
        note: "若出现负的重建力，它来自截断后的振铃。原始单侧力始终非负。对照 H=1、H=9、H=35，再缩短接触弧。",
      };
    },
  );
  lab(
    "gap",
    "c05",
    "消失的接触脉冲",
    "沿用合并回归的运动 d=cos(θ+0.19) 和 f=1.5[d−g]₊。把间隙推到 0.995，比较等距取样和事件积分。",
    [
      ["间隙 g", 0.7, 0.999, 0.001, 0.995],
      ["全周期点数 N", 8, 192, 1, 16],
      ["网格偏移 / 一格", 0, 1, 0.01, 0],
    ],
    ([g, n, s]) => {
      let t = Math.acos(g),
        avg = (1.5 * (sin(t) - g * t)) / PI,
        f = (x) => 1.5 * max(cos(x + 0.19) - g, 0);
      let pts = range(n, (i) => {
          let x = ((i + s) * tau) / n;
          x = x > PI ? x - tau : x;
          return [x, f(x)];
        }),
        sum = pts.reduce((a, b) => a + b[1], 0) / n;
      return {
        x: "θ (rad)",
        y: "f",
        series: [
          line("接触弧", curve(400, -1.2, 1, f)),
          { name: "局部样本", points: pts.filter(([x]) => x >= -1.2 && x <= 1), dots: true },
        ],
        stats: [
          ["解析均值", fmt(avg)],
          ["离散均值", fmt(sum)],
          ["相对误差", (abs(sum / avg - 1) * 100).toFixed(1) + "%"],
        ],
        note: sum
          ? "图示接触邻域，均值按完整周期计算。改变网格偏移，检验“碰巧对准”造成的假精度。"
          : "本次采样漏掉整段接触。增大 N 或平移采样起点。即使离散残差为零，仍可能遗漏真实脉冲。",
      };
    },
  );
  lab(
    "newton",
    "b01",
    "阻尼步与残差下降",
    "解 x²−1=0。以相同的起点比较 Newton 整步和充分下降回溯。纵轴为残差绝对值的常用对数。",
    [
      ["正初值", 0.01, 3, 0.01, 0.2],
      ["可用步数", 1, 12, 1, 6],
    ],
    ([x, n]) => {
      function run(back) {
        let y = x,
          cut = 0;
        let p = range(n + 1, (i) => {
          let r = y * y - 1;
          const v = log10(max(1e-16, abs(r)));
          if (i < n && r) {
            let d = -r / (2 * y),
              a = 1;
            while (back && abs((y + a * d) ** 2 - 1) > (1 - 1e-4 * a) * abs(r) && a > 2 ** -20) {
              a /= 2;
              cut++;
            }
            y += a * d;
          }
          return [i, v];
        });
        return { p, y, cut };
      }
      const a = run(false),
        b = run(true);
      return {
        x: "迭代序号",
        y: "log₁₀ |R|",
        series: [line("整步", a.p), line("回溯", b.p)],
        stats: [
          ["整步解", fmt(a.y)],
          ["阻尼解", fmt(b.y)],
          ["减半次数", b.cut],
        ],
        note: "小初值处切线很平，整步可能先增大残差。图中将小于 10⁻¹⁶ 的值截到同一显示底线。回溯减少坏步，也增加函数评价次数。",
      };
    },
  );
  lab(
    "fold",
    "b03",
    "过折点的参数化",
    "把局部平衡写成 λ=x−x³，从左向右走。比较固定参数截面能切到的不同根和切线的方向。",
    [
      ["横截面 λ", -0.55, 0.55, 0.005, 0.25],
      ["当前状态 x", -1.2, 1.2, 0.01, 0.57],
    ],
    ([l, x]) => {
      let f = (t) => t - t ** 3,
        d = 1 - 3 * x * x,
        s = 0.28 / sqrt(1 + d * d),
        roots = [];
      const a = 1 / sqrt(3);
      for (let [p, q] of [
        [-1.4, -a],
        [-a, a],
        [a, 1.4],
      ]) {
        if ((f(p) - l) * (f(q) - l) > 0) continue;
        for (let i = 0; i < 60; i++) {
          let m = (p + q) / 2;
          if ((f(p) - l) * (f(m) - l) <= 0) q = m;
          else p = m;
        }
        if (!roots.some((t) => abs(t - p) < 1e-8)) roots.push(p);
      }
      return {
        x: "λ",
        y: "状态 x",
        series: [
          line(
            "平衡支",
            curve(320, -1.23, 1.23, f).map(([x, y]) => [y, x]),
          ),
          line("单位切向示意", [
            [f(x) - d * s, x - s],
            [f(x) + d * s, x + s],
          ]),
          { name: "全部截面根", points: roots.map((y) => [l, y]), dots: true },
        ],
        marker: l,
        stats: [
          ["不同根数", roots.length],
          ["dλ/dx", fmt(d)],
          ["临界 |λ|", fmt(2 / (3 * sqrt(3)))],
        ],
        note: "当 dλ/dx 接近 0，固定 λ 的切线退化，扩充弧长约束可继续。这里直接参数化已知曲线，实际库还要用增广方程校正。",
      };
    },
  );
  lab(
    "duffing",
    "b09",
    "硬化弹簧的多值频响",
    "单谐波近似 x″+c x′+x+αx³=F cos(ωt)。给定幅值 A 反求正频率，保留所有实根。",
    [
      ["立方刚度 α", 0.1, 2, 0.05, 1],
      ["粘性系数 c", 0.04, 0.28, 0.01, 0.12],
      ["激励 F", 0.04, 0.45, 0.01, 0.2],
    ],
    ([k, c, f]) => {
      const ans = [[], []];
      let peak = 0;
      for (let j = 1; j <= 2500; j++) {
        let a = 0.001 * j,
          B = 1 + 0.75 * k * a * a,
          m = B - 0.5 * c * c,
          D = (f / a) ** 2 - c * c * B + c ** 4 / 4;
        if (D < 0) continue;
        for (let i = 0; i < 2; i++) {
          let w = sqrt(m + (i ? 1 : -1) * sqrt(D));
          if (w >= 0.4 && w <= 2.6) {
            ans[i].push([w, a]);
            peak = max(peak, a);
          }
        }
      }
      const u = 1 - (c * c) / 4,
        edge = sqrt((2 * f * f) / (c * c * (u + sqrt(u * u + (3 * k * f * f) / (c * c))))),
        freq = sqrt(1 + 0.75 * k * edge ** 2 - 0.5 * c * c);
      if (edge <= 2.5 && freq >= 0.4 && freq <= 2.6) {
        for (const pts of ans) if (abs((pts.at(-1)?.[1] || 0) - edge) > 1e-12) pts.push([freq, edge]);
        peak = max(peak, edge);
      }
      const d = ans[1],
        turn = d.filter(
          (p, i) => i > 0 && i < d.length - 1 && (p[0] - d[i - 1][0]) * (d[i + 1][0] - p[0]) < 0,
        ).length;
      return {
        x: "ω",
        y: "幅值 A",
        series: [line("低频根", ans[0]), line("高频根", ans[1])],
        stats: [
          ["可见幅值上界", fmt(peak)],
          ["幅值步长", "0.001"],
          ["高频侧回折", turn],
        ],
        note: "基频等效刚度为 1+3αA²/4。折点附近相同频率能有多个响应。仅显示 0.4≤ω≤2.6 且 A≤2.5，颜色区分代数频率根。折返按可见离散网格计数，近临界点须加密校正，稳定性仍需变分方程。",
      };
    },
  );
  lab(
    "sensitivity",
    "a07",
    "差分步长的甜点区",
    "用中心差分估算 exp(x) 的导数。比较双精度实际误差和二阶截断项，观察相消。",
    [
      ["评价点 x", -4, 4, 0.1, 1],
      ["log₁₀ 步长", -14, -1, 0.1, -5],
    ],
    ([x, h]) => {
      const error = (z) => abs((exp(x + 10 ** z) - exp(x - 10 ** z)) / (2 * 10 ** z) / exp(x) - 1),
        e = error(h);
      return {
        series: [
          line(
            "相对误差",
            curve(130, -14, -1, (z) => log10(max(1e-17, error(z)))),
          ),
          line(
            "截断项 h²/6",
            curve(24, -14, -1, (z) => 2 * z - log10(6)),
          ),
        ],
        marker: h,
        x: "log₁₀ h",
        y: "log₁₀ 误差",
        stats: [
          ["真导数", fmt(exp(x))],
          ["相对误差", e.toExponential(2)],
          ["步长", (10 ** h).toExponential(1)],
        ],
        note: "在 h 很小时，相近浮点数相减损失有效数字。误差线以 10⁻¹⁷ 为显示下限。非光滑接触还要检查事件集是否变化。",
      };
    },
  );
  lab(
    "friction",
    "c10",
    "粘滑回线和每周耗能",
    "一个弹簧串联滑块。位移为 A cosθ，试算力截断到 [−L,L]。重放四个周期，积分最后一周并查看闭合差。",
    [
      ["位移幅值 A", 0.1, 2, 0.05, 1],
      ["刚度 k", 0.5, 8, 0.25, 3],
      ["摩擦限 L", 0.1, 3, 0.05, 1],
    ],
    ([a, k, L]) => {
      let t = 0,
        p = [],
        work = 0,
        closure = 0;
      for (let j = 0; j < 4; j++) {
        let start = t;
        p = [[a, t]];
        work = 0;
        for (let i = 1; i <= 256; i++) {
          let x = a * cos((tau * i) / 256),
            dx = x - p.at(-1)[0],
            last = t;
          t = max(-L, min(L, t + k * dx));
          work += (dx * (last + t)) / 2;
          p.push([x, t]);
        }
        closure = abs(t - start);
      }
      const tol = 1e-12 * max(1, L, k * a),
        critical = abs(a * k - L) <= tol;
      if (abs(work) < tol * a) work = 0;
      return {
        x: "位移",
        y: "恢复力",
        series: [
          line("周期轨迹", p),
          line(
            "弹性斜率",
            curve(25, -min(a, L / k), min(a, L / k), (x) => k * x),
          ),
        ],
        stats: [
          ["积分环面积", fmt(work)],
          ["连续解", fmt(4 * L * max(0, a - L / k))],
          ["闭合差", fmt(closure)],
        ],
        note: critical
          ? "刚到粘着临界点，kA=L。理想回线面积为零，微小扰动可能改变是否滑移。"
          : a * k > L
            ? "改变 L，比较近乎自由滑动和近乎全粘两端的耗能。离散折角的梯形积分会带来小偏差。"
            : "整个周期可以保持粘着，包围面积为零。永久粘着可能存在多种常值记忆。",
      };
    },
  );
  lab(
    "floquet",
    "b26",
    "翻转与倍周期",
    "以一维 Poincaré 映射 xₙ₊₁=r xₙ(1−xₙ) 解释乘子穿过 −1 的后果。它模拟周期截面上的局部行为。",
    [
      ["映射参数 r", 2.6, 3.5, 0.005, 3.1],
      ["初始偏移", 0.001, 0.1, 0.001, 0.02],
    ],
    ([r, d]) => {
      let p = 1 - 1 / r,
        x = p + d;
      const s = range(81, (i) => {
        let v = x;
        x = r * x * (1 - x);
        return [i, v];
      });
      return {
        x: "周期序号",
        y: "截面值",
        series: [
          line("迭代", s),
          line("不动点", [
            [0, p],
            [80, p],
          ]),
        ],
        stats: [
          ["不动点", fmt(p)],
          ["乘子", fmt(2 - r)],
          ["末次交替差", fmt(abs(s[80][1] - s[79][1]))],
        ],
        note: "非零不动点的乘子为 2−r。r=3 是非双曲临界点，不能靠线性判据定性。更大参数还可能再次倍增。真实接触系统需计算整周期切线并处理事件。",
      };
    },
  );
}
