window.LABS.push(
  ...[
    {
      id: "tetra",
      title: "单元的三种变形",
      lesson: "d02",
      question:
        "直角四面体的三条直角棱等长，材料各向同性。给定相同的轴向应变或工程剪应变，侧向受限、侧向自由与纯剪切的储能相差多少？这里计算单元解析能量。",
      controls: [
        ["杨氏模量 E（GPa）", 20, 210, 10, 120],
        ["泊松比 ν", 0.1, 0.48, 0.01, 0.3],
        ["直角棱长（mm）", 10, 100, 5, 50],
      ],
      run: ([young, nu, edge]) => {
        const E = 1000 * young,
          volume = edge ** 3 / 6;
        const mu = E / (2 * (1 + nu)),
          lambda = (2 * mu * nu) / (1 - 2 * nu);
        // 直角 T4 的仿射位移由三个顶点相对原点的位移给出。采用工程剪应变。
        function energy(dx, dy, dz, shear) {
          const trace = dx + dy + dz;
          return (
            volume * ((lambda * trace ** 2) / 2 + mu * (dx ** 2 + dy ** 2 + dz ** 2 + shear ** 2 / 2))
          );
        }
        const curve = (name, sample) => ({
          name,
          points: Array.from({ length: 41 }, (_, i) => [25 * i, sample(25e-6 * i)]),
        });
        const ratio = (lambda + 2 * mu) / E;
        return {
          series: [
            curve("限制横向变形", (e) => energy(e, 0, 0, 0)),
            curve("横向自由收缩", (e) => energy(e, -nu * e, -nu * e, 0)),
            curve("纯剪切", (e) => energy(0, 0, 0, e)),
          ],
          x: "轴向应变或工程剪应变（με）",
          y: "单元应变能（mJ）",
          stats: [
            ["体积 mm³", volume.toFixed(1)],
            ["约束 / 自由", ratio.toFixed(2)],
            ["剪切模量 GPa", (mu / 1000).toFixed(2)],
          ],
          note:
            "约束与自由拉伸的能量比为 (λ+2μ)/E，当前为 " +
            ratio.toFixed(2) +
            "。棱长翻倍会让三条曲线同时放大八倍。" +
            (nu >= 0.44
              ? "此时体积模量很高。受限变形的物理代价与有限元的数值锁死要分开判断。"
              : "把 ν 调向 0.48，观察限制横向收缩为何大幅提高储能。"),
        };
      },
    },
    {
      id: "pcg",
      title: "同一条链，两种残差",
      lesson: "d07",
      question:
        "固定两端的单位弹簧链，刚度写为 A=DLD，L 为主对角 2、邻项 −1 的三对角阵。D 让刚度对角按几何级数变化。取单位均布载荷，比较普通 CG 和 Jacobi PCG，两个残差都达标才停。",
      controls: [
        ["内部自由度 n", 8, 24, 2, 16],
        ["刚度对角跨度（10 的幂）", 0, 8, 0.5, 5],
        ["容差（10 的幂）", -10, -4, 1, -8],
      ],
      run: ([n, span, exponent]) => {
        const d = Array.from({ length: n }, (_, i) => 10 ** ((0.5 * span * i) / (n - 1)));
        const b = d.map(() => 1),
          tol = 10 ** exponent,
          limit = 2 * n;
        const dot = (x, y) => x.reduce((v, a, i) => v + a * y[i], 0);
        const norm = (x) => Math.hypot(...x);
        const weight = (x) => x.map((v, i) => v / d[i]);
        const log = (value) => Math.log10(Math.max(value, 1e-14));
        function action(x) {
          const v = x.map((z, i) => z * d[i]);
          return d.map((s, i) => s * (2 * v[i] - (v[i - 1] ?? 0) - (v[i + 1] ?? 0)));
        }
        // 解析逆矩阵 L⁻¹ 的离散 Green 函数提供独立位移参照。
        const ref = d.map((s, i) =>
          d.reduce(
            (v, t, j) => v + ((Math.min(i, j) + 1) * (n - Math.max(i, j))) / ((n + 1) * s * t),
            0,
          ),
        );
        function solve(jacobi) {
          const pre = (v) => (jacobi ? v.map((u, i) => u / (2 * d[i] ** 2)) : v.slice());
          let x = b.map(() => 0),
            r = b.slice(),
            p = pre(r),
            rho = dot(p, r);
          const raw = [],
            scaled = [];
          for (let j = 0; j <= limit; j++) {
            const defect = action(x).map((v, i) => b[i] - v);
            const u = norm(defect) / norm(b),
              v = norm(weight(defect)) / norm(weight(b));
            raw.push([j, log(u)]);
            scaled.push([j, log(v)]);
            if (Math.max(u, v) <= tol || j === limit) {
              return {
                raw,
                scaled,
                steps: Math.max(u, v) <= tol ? String(j) : ">" + limit,
                err: norm(x.map((z, i) => z - ref[i])) / norm(ref),
              };
            }
            if (norm(r) <= tol * norm(b) && norm(weight(r)) <= tol * norm(weight(b))) {
              r = defect;
              p = pre(r);
              rho = dot(p, r);
            }
            const q = action(p),
              alpha = rho / dot(p, q);
            x = x.map((z, i) => z + alpha * p[i]);
            r = r.map((z, i) => z - alpha * q[i]);
            const z = pre(r),
              next = dot(z, r);
            p = z.map((u, i) => u + (next / rho) * p[i]);
            rho = next;
          }
        }
        const cg = solve(false),
          pcg = solve(true);
        const end = Math.max(cg.raw.length, pcg.raw.length) - 1;
        return {
          series: [
            { name: "CG 原残差", points: cg.raw },
            { name: "PCG 原残差", points: pcg.raw },
            { name: "PCG 缩放残差", points: pcg.scaled },
            {
              name: "容差",
              points: [
                [0, exponent],
                [end, exponent],
              ],
            },
          ],
          x: "迭代次数（步）",
          y: "相对残差 log₁₀（无量纲）",
          stats: [
            ["CG 步数", cg.steps],
            ["PCG 步数", pcg.steps],
            ["PCG 位移误差", pcg.err.toExponential(2)],
          ],
          note:
            "每步直接回代，显示下限为 −14，预算为 " +
            limit +
            " 步。缩放残差对缺陷和载荷均左乘逆对角平方根，位移误差用弹簧链解析逆独立核对。" +
            (span === 0
              ? "对角完全相同，Jacobi 只是标量倍数。"
              : "Jacobi 抵消 D 的尺度差，但链本身仍有长波软模态。"),
        };
      },
    },
    {
      id: "schur",
      title: "界面到底有多硬",
      lesson: "d12",
      question:
        "16 根轴向弹簧串联，两端固定。左段每根 10 N/mm，右段刚度可调。在界面施力，比较消去两侧内点与直接把界面主块当刚度的偏差。两组界面位移都用于恢复内点。",
      controls: [
        ["界面节点编号", 2, 14, 1, 8],
        ["右段 / 左段单簧刚度", 0.5, 6, 0.5, 2],
        ["界面载荷（N）", 1, 10, 0.5, 6],
      ],
      run: ([cut, ratio, load]) => {
        const left = 10,
          right = 10 * ratio;
        // 从固定端开始，逐点做标量消元。末端只保留与界面相连的单根弹簧。
        function condense(count, k) {
          let pivot = 2 * k;
          for (let i = 2; i < count; i++) pivot = 2 * k - (k * k) / pivot;
          return k - (k * k) / pivot;
        }
        const kl = condense(cut, left),
          kr = condense(16 - cut, right);
        const S = kl + kr,
          exact = load / S,
          trial = load / (left + right);
        const field = (value) =>
          Array.from({ length: 17 }, (_, j) => [
            j,
            value * (j <= cut ? j / cut : (16 - j) / (16 - cut)),
          ]);
        const miss = (100 * Math.abs(load - S * trial)) / load;
        return {
          series: [
            { name: "Schur 恢复", points: field(exact) },
            { name: "只用界面主块", points: field(trial) },
          ],
          x: "从左到右的节点编号",
          y: "轴向位移（mm）",
          stats: [
            ["S（N/mm）", S.toFixed(3)],
            ["界面位移 mm", exact.toFixed(3)],
            ["主块缺陷", miss.toFixed(1) + "%"],
          ],
          note:
            "左段等效刚度为 " +
            kl.toFixed(3) +
            " N/mm，右段为 " +
            kr.toFixed(3) +
            " N/mm。两段内部分别串联，界面处共同承载。界面主块可用作预条件，若直接代替 Schur 补，恢复后还差 " +
            (load - S * trial).toFixed(3) +
            " N 才平衡。",
        };
      },
    },
    {
      id: "ports",
      title: "硬弹簧的消失位移差",
      lesson: "d19",
      question:
        "两个自由度分别由 2 和 k₂ N/mm 的支承接地，中间以弹簧 k 连接。只拉第一点。对同一对浮点位移，比较独立求出的端口力与位移差乘 k 所给反力的全局平衡缺陷。",
      controls: [
        ["连接刚度上限（10 的幂）", 8, 20, 1, 18],
        ["支承 k₂（N/mm）", 1, 8, 0.5, 3],
        ["第一点载荷（N）", 1, 10, 0.5, 1],
      ],
      run: ([maxPower, k2, load]) => {
        const g = 1 / 2 + 1 / k2,
          stable = [],
          subtract = [];
        let force, recovered, gap;
        for (let j = -16; j <= 8 * maxPower; j++) {
          const logK = j / 8,
            k = 10 ** logK;
          force = load / 2 / (g + 1 / k);
          const x1 = load / 2 - force / 2,
            x2 = force / k2;
          gap = x1 - x2;
          recovered = k * gap;
          const defect = (f) =>
            Math.log10(Math.max(1e-18, Math.hypot(2 * x1 + f - load, k2 * x2 - f) / load));
          stable.push([logK, defect(force)]);
          subtract.push([logK, defect(recovered)]);
        }
        return {
          series: [
            { name: "独立端口力", points: stable },
            { name: "位移差反算", points: subtract },
          ],
          x: "log₁₀(k / (1 N/mm))",
          y: "相对平衡缺陷 log₁₀（无量纲）",
          stats: [
            ["末点端口力 N", force.toPrecision(4)],
            ["反算力 N", recovered.toPrecision(4)],
            ["浮点间隙 mm", gap.toExponential(2)],
          ],
          note:
            "最大刚度下，按 f/k 得到的伸长仍有 " +
            (force / 10 ** maxPower).toExponential(2) +
            " mm。位移相减时有限精度会吞掉这部分伸长，甚至使反算力变号。曲线显示下限为 −18，尖峰来自舍入。" +
            "刚性连接的极限反力为 " +
            ((load * k2) / (2 + k2)).toPrecision(4) +
            " N。",
        };
      },
    },
    {
      id: "modal",
      title: "保留端点的 Craig–Bampton 基",
      lesson: "d17",
      question:
        "六个 1 kg 质点由六根 1 N/m 弹簧串联，左端固定，右端受 1 N 谐波力。阻尼 C=γM。固定右端求内部模态，再逐个加回，哪些频段的端点幅值先接近完整解？",
      controls: [
        ["保留内部模态 m", 1, 4, 1, 2],
        ["质量比例阻尼 γ（s⁻¹）", 0.03, 0.15, 0.01, 0.06],
        ["最高角频率（rad/s）", 0.5, 2, 0.1, 1.6],
      ],
      run: ([keep, gamma, high]) => {
        const n = 6,
          full = [],
          reduced = [],
          quasi = [];
        const shapes = Array.from({ length: n - 1 }, (_, i) => (i + 1) / n);
        const mass = 1 + shapes.reduce((v, z) => v + z * z, 0);
        const interior = Array.from({ length: keep }, (_, j) => {
          const theta = ((j + 1) * Math.PI) / n;
          const c = shapes.reduce((v, z, i) => v + z * Math.sin(theta * (i + 1)), 0) * Math.sqrt(2 / n);
          return { lambda: 4 * Math.sin(theta / 2) ** 2, coupling: c * c };
        });
        // 完整解使用固定—自由链的正交模态，独立于固定界面投影。
        const modes = Array.from({ length: n }, (_, j) => {
          const theta = ((2 * j + 1) * Math.PI) / (2 * n + 1);
          return {
            lambda: 4 * Math.sin(theta / 2) ** 2,
            tip: (4 * Math.sin(n * theta) ** 2) / (2 * n + 1),
          };
        });
        let worst = 0,
          peak = 0;
        for (let i = 0; i <= 320; i++) {
          const omega = (high * i) / 320,
            a = -omega * omega,
            b = gamma * omega;
          let re = 0,
            im = 0;
          for (const { lambda, tip } of modes) {
            const u = lambda + a,
              gain = tip / (u * u + b * b);
            re += u * gain;
            im -= b * gain;
          }
          const exact = Math.hypot(re, im);
          // 在降阶系统中消去模态列，端点动刚度扣除 z² c²/(λ+z)，z=a+ib。
          let kr = 1 / n + mass * a,
            ki = mass * b;
          quasi.push([omega, 1 / Math.hypot(kr, ki)]);
          for (const { lambda, coupling } of interior) {
            const u = lambda + a,
              gain = coupling / (u * u + b * b);
            kr -= ((a * a - b * b) * u + 2 * a * b * b) * gain;
            ki -= (2 * a * b * u - (a * a - b * b) * b) * gain;
          }
          const response = 1 / Math.hypot(kr, ki);
          full.push([omega, exact]);
          reduced.push([omega, response]);
          peak = Math.max(peak, exact);
          worst = Math.max(worst, Math.abs(response - exact));
        }
        const omitted = 2 * Math.sin(((keep + 1) * Math.PI) / (2 * n));
        return {
          series: [
            { name: "完整六自由度", points: full },
            { name: "界面与内部模态", points: reduced },
            { name: "仅静态约束列", points: quasi },
          ],
          x: "角频率（rad/s）",
          y: "端点幅值（m）",
          stats: [
            ["降阶维数", String(keep + 1)],
            ["首个舍弃频率 rad/s", omitted.toFixed(3)],
            ["幅差 / 全阶峰", ((100 * worst) / peak).toFixed(2) + "%"],
          ],
          note:
            "零频柔度都是 6 m/N。误差取 321 个采样点中最大的幅值差，除以全阶采样峰值。" +
            (high >= omitted
              ? "频带已包含未保留的固定界面频率，检查是否发生移峰或漏峰。"
              : "当前频带低于首个舍弃的固定界面频率，仍要检查完整系统的峰位偏差。"),
        };
      },
    },
    {
      id: "waves",
      title: "一片失谐与行波散射",
      lesson: "d26",
      question:
        "八个单位质量组成标量环，支承刚度 1 N/m，相邻耦合为 c。每片施加幅值 1 N 的行波力，只有第 1 片支承失谐。用八个空间谐波与秩一更新求解，观察最强响应是否仍在失谐片上。",
      controls: [
        ["发动机阶次 EO", 1, 3, 1, 2],
        ["第 1 片支承变化（%）", -30, 30, 1, -15],
        ["相邻耦合 c（N/m）", 0.1, 0.5, 0.05, 0.25],
        ["结构损耗因子（%）", 1, 10, 1, 3],
      ],
      run: ([eo, deviation, coupling, loss]) => {
        const n = 8,
          eta = loss / 100,
          delta = deviation / 100;
        const tuned = [],
          local = [],
          envelope = [];
        const angle = Array.from({ length: n }, (_, q) => (q * 2 * Math.PI) / n);
        const lambda = angle.map((t) => 1 + 2 * coupling * (1 - Math.cos(t)));
        const cosines = angle.map((t) => angle.map((_, j) => Math.cos(t * j) / n));
        let best = 0,
          at = 0,
          index = 0,
          ref = 0;
        const mul = ([a, b], [c, d]) => [a * c - b * d, a * d + b * c];
        const div = ([a, b], [c, d]) => [
          (a * c + b * d) / (c * c + d * d),
          (b * c - a * d) / (c * c + d * d),
        ];
        for (let i = 0; i <= 400; i++) {
          const omega = 0.7 + i * 0.003,
            s = omega * omega;
          const h = lambda.map((k) => div([1, 0], [k - s, eta * k]));
          const y = Math.hypot(...h[eo]);
          tuned.push([omega, y]);
          ref = Math.max(ref, y);
          // g 是调谐系统的第一列柔度。正负空间波具有相同特征值，正弦项成对抵消。
          const g = angle.map((_, j) =>
            h.reduce(([a, b], [u, v], q) => [a + cosines[q][j] * u, b + cosines[q][j] * v], [0, 0]),
          );
          const change = [delta, eta * delta],
            [u, v] = mul(change, g[0]);
          const reaction = div(mul(change, h[eo]), [1 + u, v]);
          const amplitudes = angle.map((t, j) => {
            const [x0, y0] = mul(h[eo], [Math.cos(eo * t), -Math.sin(eo * t)]);
            const [dx, dy] = mul(g[j], reaction);
            return Math.hypot(x0 - dx, y0 - dy);
          });
          const top = Math.max(...amplitudes);
          if (top > best) {
            best = top;
            at = omega;
            index = amplitudes.findIndex((x) => x >= top * (1 - 1e-10)) + 1;
          }
          local.push([omega, amplitudes[0]]);
          envelope.push([omega, top]);
        }
        return {
          series: [
            { name: "调谐任一片", points: tuned },
            { name: "当前第 1 片", points: local },
            { name: "当前八片包络", points: envelope },
          ],
          x: "角频率（rad/s）",
          y: "位移幅值（m）",
          stats: [
            ["包络峰 rad/s", at.toFixed(3)],
            ["控制叶片", deviation === 0 ? "全部" : "第 " + index + " 片"],
            ["峰值比", (best / ref).toFixed(3)],
          ],
          note:
            "调谐时 EO 激发的固有角频率为 " +
            Math.sqrt(lambda[eo]).toFixed(3) +
            " rad/s。峰值比为当前包络最大值除以调谐最大值，均按步长 0.003 rad/s 采样。" +
            (deviation === 0
              ? "各片幅值相同，相位随叶片编号变化。"
              : "单片变化把载荷散射到其他空间阶次。包络可在不同叶片之间切换，同峰时列最小编号。"),
        };
      },
    },
    {
      id: "parallel",
      title: "块回代何时摊平开销",
      lesson: "d06",
      question:
        "同一实正定矩阵有 10 万行，重复求解双精度右端。假设 CPU 建因子 20 ms、每列 1.5 ms，GPU 每块调度 0.6 ms、每列 0.25 ms，上传与下载共 1.6 MB/列。全部参数是教学假设，未使用机器实测数据。",
      controls: [
        ["整块列数 w", 1, 16, 1, 8],
        ["双向同速带宽（GB/s）", 1, 24, 1, 8],
        ["GPU 初始开销（ms）", 20, 100, 5, 50],
        ["实际载荷列数", 8, 128, 1, 64],
      ],
      run: ([width, gb, setup, count]) => {
        const cpu = [],
          gpu = [],
          single = [];
        const per = 0.25 + 1.6 / gb;
        let host, device, moved;
        for (let n = 1; n <= count; n++) {
          const rem = n % width;
          // 只有一列与整块描述符。尾块为一列时直接用单列，其余短尾补零。
          moved = n + (rem > 1 ? width - rem : 0);
          host = 20 + 1.5 * n;
          device = setup + 0.6 * Math.ceil(n / width) + per * moved;
          cpu.push([n, host]);
          gpu.push([n, device]);
          single.push([n, setup + (0.6 + per) * n]);
        }
        const speed = host / device;
        return {
          series: [
            { name: "CPU", points: cpu },
            { name: "GPU 分块", points: gpu },
            { name: "GPU 逐列", points: single },
          ],
          x: "实际载荷数（列）",
          y: "累计假设耗时（ms）",
          stats: [
            ["CPU ms", host.toFixed(2)],
            ["GPU 分块 ms", device.toFixed(2)],
            ["CPU / GPU", speed.toFixed(2) + "×"],
          ],
          note:
            "末点共调度 " +
            Math.ceil(count / width) +
            " 个块，补零 " +
            (moved - count) +
            " 列。每列往返花 " +
            (1.6 / gb).toFixed(3) +
            " ms。" +
            (per + 0.6 / width >= 1.5
              ? "即使摊平建因子成本，每个整块的平均每列代价仍不低于 CPU。"
              : "整块的平均每列代价低于 CPU，尾块与初始开销会影响实际交点。") +
            "模型假定传输与计算串行，真实对比还要同步计时并核对残差。",
        };
      },
    },
  ],
);
