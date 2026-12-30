// Readable numerical probes for individual assumptions. No hardware timing.
{
  const { PI, sin, cos, exp, hypot, abs, min, max, sqrt, log10 } = Math;
  const range = (n, f) => Array.from({ length: n }, (_, i) => f(i));
  const seq = (a, b, n, f) =>
    range(n + 1, (i) => {
      let x = a + (i * (b - a)) / n;
      return [x, f(x)];
    });
  const fmt = (x) => Number(x.toPrecision(5)).toString();
  const line = (name, points, dots = false) => ({ name, points, dots });
  function lab(id, lesson, title, question, controls, run) {
    LABS.push({ id, lesson, title, question, controls, run });
  }
  lab(
    "circle",
    "c15",
    "共用摩擦预算",
    "固定法向力 N，使试探切向力绕原点转一圈。比较圆盘投影和两个方向分别截断的结果。图中每个角度都独立投影一次，未推进记忆。",
    [
      ["摩擦系数 μ", 0.1, 1, 0.05, 0.5],
      ["法向力 N / 牛", 0.5, 3, 0.1, 2],
      ["试探力 / 牛", 0.2, 3, 0.05, 1.6],
      ["方向角 / °", 0, 90, 1, 45],
    ],
    ([mu, n, a, deg]) => {
      const l = mu * n,
        c = (x) => min(l, max(-l, x)),
        trial = (t) => [a * cos(t), a * sin(t)],
        clip = (t) => trial(t).map(c),
        disk = (t) => [min(l, a) * cos(t), min(l, a) * sin(t)],
        t = (deg * PI) / 180;
      const loop = (f) => range(241, (i) => f((i * PI) / 120));
      const excess = a <= l ? 0 : max(0, hypot(...clip(t)) - l);
      return {
        x: "T₁ (N)",
        y: "T₂ (N)",
        series: [
          line("圆盘投影", loop(disk)),
          line("独立截断", loop(clip)),
          line("试探方向", [[0, 0], trial(t)]),
          line("取样点", [disk(t), clip(t)], true),
        ],
        stats: [
          ["力上限 / N", fmt(l)],
          ["独立截断 / N", fmt(hypot(...clip(t)))],
          ["超出上限 / N", fmt(excess)],
        ],
        note: "比较力的模。试探力足够大且方向为 45° 时，独立截断给出 √2 倍的允许力。图中两轴按同一单位绘制。",
        equal: true,
      };
    },
  );
  lab(
    "phase",
    "a13",
    "谐波对的旋转",
    "对 cosθ+0.35cos(hθ) 平移相位。若把同一个相角直接加到所有谐波，会损失多少时域一致性？",
    [
      ["高阶 h", 2, 10, 1, 3],
      ["平移角 φ / °", 0, 360, 1, 60],
    ],
    ([h, d]) => {
      const p = (d * PI) / 180,
        f = (x) => cos(x + p) + 0.35 * cos(h * (x + p)),
        bad = (x) => cos(x + p) + 0.35 * cos(h * x + p);
      return {
        x: "θ (rad)",
        y: "x",
        series: [line("正确平移", seq(0, 2 * PI, 400, f)), line("各阶同角", seq(0, 2 * PI, 400, bad))],
        stats: [
          ["高阶相移", ((h * d) % 360) + "°"],
          ["均方根差", fmt(0.35 * sqrt(2) * abs(sin(((((h - 1) * d) % 360) * PI) / 360)))],
          ["高阶幅值", "0.35"],
        ],
        note: "两个结果的各阶幅值完全一样。比较相位、接触时刻或全系数向量才能发现差异。",
      };
    },
  );
  lab(
    "adjoint",
    "a12",
    "伴随导数与切线外推",
    "静力模型 K=[[2+p,−1],[−1,2]]，f=(1,0)，观察第二个自由度 q₂。把直接重解的曲线和当前切线外推放在一起。",
    [
      ["基准刚度参数 p₀", 0, 4, 0.05, 1],
      ["外推位置 p", 0, 4, 0.05, 2],
    ],
    ([b, p]) => {
      const f = (p) => 1 / (3 + 2 * p),
        g = -2 * f(b) ** 2,
        t = (x) => f(b) + g * (x - b);
      return {
        x: "刚度参数 p",
        y: "q₂",
        series: [
          line("直接解", seq(0, 4, 150, f)),
          line("伴随一阶预测", seq(0, 4, 150, t)),
          line("切点", [[b, f(b)]], true),
        ],
        marker: p,
        stats: [
          ["伴随导数", fmt(g)],
          ["精确值", fmt(f(p))],
          ["预测减直接解", fmt(t(p) - f(p))],
        ],
        note: "Kᵀλ=e₂，故 λ₁=1/(3+2p₀)。导数等于 −λ₁q₁。减半扰动，检查预测误差如何按二阶衰减。",
      };
    },
  );
  lab(
    "resonance",
    "b22",
    "小力与大响应",
    "对单位质量系统，在主频之外施加幅值 ε 的第 h 阶微小载荷。固有角频率设为 3，观察微小载荷的单独贡献。",
    [
      ["谐波 h", 2, 5, 1, 3],
      ["遗漏力 ε", 0.001, 0.05, 0.001, 0.01],
      ["阻尼比 ζ", 0.0005, 0.03, 0.0005, 0.002],
      ["驱动角频率", 0.52, 1.6, 0.001, 1],
    ],
    ([h, e, z, w]) => {
      const f = (x) => e / hypot(9 - (h * x) ** 2, 6 * z * h * x),
        xs = seq(0.5, 1.65, 1150, f);
      const peak = (3 * sqrt(1 - 2 * z * z)) / h;
      // Resolve both flanks within eight approximate resonance half-widths.
      const center = 3 / h,
        half = center * z;
      for (let j = -128; j <= 128; j++) {
        const x = center + (j * half) / 16;
        if (x >= 0.5 && x <= 1.65 && !xs.some(([u]) => abs(x - u) < 1e-12)) xs.push([x, f(x)]);
      }
      if (!xs.some(([x]) => abs(x - peak) < 1e-12)) xs.push([peak, f(peak)]);
      xs.sort((a, b) => a[0] - b[0]);
      return {
        x: "ω (rad/s)",
        y: "位移贡献",
        series: [line("遗漏谐波响应", xs)],
        marker: w,
        stats: [
          ["谐波频率", fmt(h * w)],
          ["响应幅值", fmt(f(w))],
          ["柔度", fmt(f(w) / e)],
        ],
        note: "在 hω=3 时响应为 ε/(18ζ)。残差里很小的一项，经接近奇异的动刚度放大后可能控制观测量。这里采用解耦线性探针。",
      };
    },
  );
  lab(
    "memory",
    "e09",
    "数据驻留与盈亏平衡",
    "固定算子可上传一次并重复使用。滑杆输入的是假定代价。对比每次传输、只传一次和纯 CPU 三个预算，检查何时发生交叉。",
    [
      ["单次传输合计 / ms", 0.1, 12, 0.1, 4],
      ["CPU 每步 / ms", 0.1, 4, 0.1, 1.2],
      ["GPU 每步 / ms", 0.05, 2, 0.05, 0.3],
      ["重复次数", 1, 80, 1, 16],
    ],
    ([t, c, g, n]) => {
      const reuse = (i) => t + i * g;
      return {
        x: "重复次数",
        y: "总时间 (ms)",
        marker: n,
        series: [
          line("常驻", seq(1, 80, 79, reuse)),
          line(
            "逐次搬运",
            seq(1, 80, 79, (i) => (t + g) * i),
          ),
          line(
            "CPU",
            seq(1, 80, 79, (i) => c * i),
          ),
        ],
        stats: [
          ["常驻用时 / ms", fmt(reuse(n))],
          ["CPU / 常驻", fmt((c * n) / reuse(n))],
          ["严格获益最少次数", c <= g ? "无" : Math.floor(t / (c - g) + 1e-10) + 1],
        ],
        note: "常驻模型要求中间状态无需逐步回到主机。如果每步都要在 CPU 判断收敛，必须重新计入同步与回传。所有时间均为假设。",
      };
    },
  );
  lab(
    "sum",
    "e08",
    "相消与补偿求和",
    "对一行稀疏乘积 [10ᵏ, 1, …, 1, −10ᵏ] 求和。逐项加法能保留几个单位的小信号？此处只实现 Neumaier 加法补偿。",
    [
      ["小项个数 n", 1, 100, 1, 21],
      ["大项指数 k", 10, 21, 1, 17],
    ],
    ([n, k]) => {
      const calc = (j) => {
        let a = 10 ** j,
          s = a,
          t = 0;
        for (let i = 0; i <= n; i++) {
          let b = i === n ? -a : 1,
            y = s + b;
          t += abs(s) >= abs(b) ? s - y + b : b - y + s;
          s = y;
        }
        return [s, s + t];
      };
      const v = calc(k);
      return {
        x: "k",
        y: "返回值",
        marker: k,
        series: [
          line(
            "顺序求和",
            seq(10, 21, 11, (j) => calc(j)[0]),
          ),
          line(
            "补偿求和",
            seq(10, 21, 11, (j) => calc(j)[1]),
          ),
        ],
        stats: [
          ["精确值", n],
          ["顺序结果", v[0]],
          ["补偿结果", v[1]],
        ],
        note: "双精度下大数附近的浮点间距可能超过 1。库中还要考虑乘法的舍入余项和原矩阵的表示误差。",
      };
    },
  );
  lab(
    "load",
    "f02",
    "偏心与定幅激振",
    "取单位质量、刚度 25。让偏心力与固定力恰好在 ω=5 时相等。两种激励在转速增加后有何不同？",
    [
      ["偏心质量矩", 0.01, 0.2, 0.01, 0.04],
      ["阻尼系数", 0.2, 2, 0.1, 0.6],
      ["角频率", 0.1, 12, 0.1, 5],
    ],
    ([e, c, w]) => {
      const g = (x) => 1 / hypot(25 - x * x, c * x),
        a = (x) => 25 * e * g(x),
        b = (x) => e * x * x * g(x);
      return {
        x: "ω (rad/s)",
        y: "位移幅值",
        marker: w,
        series: [line("偏心", seq(0, 12, 600, b)), line("定幅", seq(0, 12, 600, a))],
        stats: [
          ["偏心解", fmt(b(w))],
          ["定幅解", fmt(a(w))],
          ["幅值比", fmt(b(w) / a(w))],
        ],
        note: "两条曲线有相同的传递函数。高转速下定幅响应趋近零，偏心响应趋近偏心质量矩除以质量。该简化模型不含陀螺效应。",
      };
    },
  );
  lab(
    "mode",
    "b17",
    "从乘子到衰减率",
    "用线性振子 x″+2ζx′+x=0 检验稳定性。取初值 (1,0)，每隔一个参考周期 T 采样。",
    [
      ["阻尼比 ζ", -0.05, 0.15, 0.005, 0.025],
      ["参考周期 T", 2, 7, 0.05, 6.1],
    ],
    ([z, T]) => {
      const d = sqrt(1 - z * z),
        f = (t) => exp(-z * t) * (cos(d * t) + (z / d) * sin(d * t));
      return {
        x: "t",
        y: "位移",
        series: [
          line("时程", seq(0, T * 7, 650, f)),
          line(
            "截面点",
            range(8, (i) => [i * T, f(i * T)]),
            true,
          ),
        ],
        stats: [
          ["乘子模", fmt(exp(-z * T))],
          ["实部增长率", fmt(-z)],
          ["每周相角", fmt(Math.atan2(sin(d * T), cos(d * T)))],
        ],
        note: "复共轭乘子的模为 exp(−ζT)，增长率为 log|μ|/T。单个截面坐标可因相位漂移暂时变小。乘子相角只给出模 2π 的信息。",
      };
    },
  );
}
