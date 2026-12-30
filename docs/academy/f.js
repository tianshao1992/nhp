window.COURSE.push(
  ...[
    {
      id: "f01",
      title: "从物理矩阵到第一次求解",
      question: "面对一个新振动模型，怎样用几行代码确认单位、相位和系数排列都正确？",
      intuition:
        "先把非线性强度设为零，保留与最终研究相同的外载、系数排列和求解器。用可手算的频响同时检验矩阵、谐波索引和输出量。",
      math: String.raw`M\ddot x+C\dot x+Kx=F\sin\omega t,\qquad A_1=\frac{|F|}{\sqrt{(K-M\omega^2)^2+(C\omega)^2}}`,
      derive: [
        '从仓库根目录在独立 Python 3.11 或更高版本环境运行 python -m pip install -e "."。核心依赖为 NumPy、SciPy 和 PyTorch。示例使用 CPU 双精度。',
        "Model 存储物理坐标矩阵。HarmonicLoad 选择载荷自由度，Cubic 定义局部非线性。HBConfig 设置最高阶、相位样本数和微分方式。",
        "HarmonicBalance 将四者绑定。若物理自由度为 N，最高阶为 H，实数存储长为 2(H+1)N，含一个零阶正弦占位块。",
        "用 NewtonSolver.solve_w_X 求固定角频率响应。取第一对非零阶系数的欧氏范数，与线性解析幅值比较，再检查 last_info 中的平衡残差。",
      ],
      example:
        "下面将基础立方振子的立方刚度设为零。M=1、C=0.4、K=40、F=10，ω=4 rad/s 时幅值约 0.415744，系数形状为 (1,6)。恢复立方刚度后，原线性断言应改为升阶和全残差检查。",
      limit: "相位样本数大于 2H 仅保证基本布局。非线性力可产生更高频率，必须独立检查采样与谐波截断。",
      cost: "线性手算只需一个复除法。完整库调用多出变换、装配和诊断，能提前暴露模型接线和单位错误。",
      sources: ["nhp/harmonic/model.py", "nhp/harmonic/balance.py", "nhp/local/newton.py"],
      refs: ["docs/README.md", "docs/architecture.md"],
      casePath: "demo/basics/01_cubic_1d.ipynb",
      test: "tests/test_model_inputs.py",
      quiz: {
        q: "单自由度 H=2 时，返回向量为什么有 6 个槽？",
        options: ["求解器自动增加了第三阶", "零阶也预留正、余弦两个位置", "每个系数同时保存实部和模长"],
        answer: 1,
        why: "布局依次为直流、零阶正弦占位和两对正阶系数，物理有效系数有 5 个。",
      },
      python:
        'from math import hypot\nfrom nhp import Model, HarmonicBalance, HarmonicLoad, HBConfig, NewtonSolver\nfrom nhp.forces import Cubic\nm = Model(M=1, C=0.4, K=40)\np = HarmonicBalance(m, HarmonicLoad((0,), sine=10),\n                    Cubic((0,), k=0), HBConfig(2, 32, "analytic"))\ns = NewtonSolver(p)\nq = s.solve_w_X(4.0)\namp = q[0, 2:4].norm().item()\nassert abs(amp - 10 / hypot(24, 1.6)) < 1e-12\nprint(q.shape, amp, s.last_info.residual_norm)',
    },
    {
      id: "f02",
      title: "载荷绑定与转子不平衡",
      question: "转速翻倍时，同步不平衡力应怎样变化？",
      intuition:
        "偏心质量的离心力来自向心加速度，其幅值随转速平方变化。先把方向、相位与偏心量写清楚，再让载荷类负责频率缩放，这样响应导数也能保持一致。",
      math: String.raw`f(\theta)=\omega^2(U_c\cos\theta+U_s\sin\theta),\qquad f_\omega=2\omega U,\quad f_{\omega\omega}=2U`,
      derive: [
        "选择正交自由度 0 和 1。在 x 方向放余弦、y 方向放正弦，两者相位差四分之一周期，合成一个旋转载荷。",
        "UnbalanceLoad 接收缩放前的 U。bind 把自由度映射到给定谐波布局，生成副本。HarmonicLoad 则适用于恒幅载荷。",
        "将一维载荷向量按 (2Nh,Nf) 展开，行 2 和 3 分别给基波余弦和正弦。get_dfdw 与 get_d2fdw2 用于频率切线与曲率。",
        "用 torch.autograd.functional.jacobian 独立对 get_f 求导，逐项与解析导数对照。再翻转 y 分量的符号，观察旋向改变。",
      ],
      example:
        "基本算例 13 在碰摩转子上使用正交不平衡激励。下面把两方向的 U 简化为 1，ω=3 时非零系数为 9，导数为 6。若把已经乘了 ω² 的力传入，程序会重复缩放。",
      limit:
        "这里考虑同步激励。独立静载应与转速项分开建模，UnbalanceLoad 会对其绑定的整组系数统一缩放。",
      cost: "载荷绑定只需一次系数布局，频率变化后按元素缩放。小例用完整 Jacobian 作质检，大规模设计变量更适合方向导数。",
      sources: ["nhp/loads.py"],
      refs: ["docs/architecture.md", "docs/derivatives.md"],
      casePath: "demo/basics/13_rub_2d.ipynb",
      test: "tests/test_model_inputs.py",
      quiz: {
        q: "转速从 3 增至 6 rad/s，偏心量不变，载荷幅值变成几倍？",
        options: ["4 倍", "8 倍", "2 倍"],
        answer: 0,
        why: "不平衡力幅值正比于转速平方，频率导数也必须体现这一规律。",
      },
      python:
        "import torch\nfrom nhp import UnbalanceLoad\nf = UnbalanceLoad((0, 1), cosine=(1, 0), sine=(0, 1)).bind(Nh=3, Nf=2)\nw = torch.tensor(3., dtype=torch.float64)\ndf = torch.autograd.functional.jacobian(f.get_f, w)\ntorch.testing.assert_close(df, f.get_dfdw(w))\nassert f.get_f(w).reshape(6, 2)[2, 0].item() == 9\nprint(df.reshape(6, 2)[2:4])",
    },
    {
      id: "f03",
      title: "三自由度双侧限位",
      question: "接触前的固有频率能提供哪些有用的扫频信息？",
      intuition:
        "双侧限位在间隙内暂不施力。此时质量和刚度矩阵确定的线性模态是扫频起点，也能用来检查质量归一化与自由度顺序。接触后要重新求解受迫平衡。",
      math: String.raw`K\phi_j=\lambda_jM\phi_j,\quad f_j=\sqrt{\lambda_j}/(2\pi),\quad F_i=k\big[(x_i-g_i)_+-(-x_i-g_i)_+\big]`,
      derive: [
        "double_gap_problem 给出三个质量、带相邻耦合的刚度和双侧限位。间隙为 0.002、0.004、0.006，限位刚度均为 10000，三个自由度施加同相余弦力。",
        "抽出真实对称 K 和正定 M，使用 scipy.linalg.eigh 解广义特征问题。检查模态在 M 内积下的正交性。",
        "将根号特征值转为 Hz，与 Model.natural_frequencies 对照。传给扫频接口前再乘 2π 还原为 rad/s。",
        "回到算例 07 和 08，保持物理参数不变，比较 H=2 与 H=4 的接触标志和高次响应。若同时改变采样数，应补做固定 H 的采样加密对照。",
      ],
      example:
        "下面只求线性模态，取 128 个采样点创建对象，不执行扫频。三阶频率约 3.4654、9.2603、14.5059 Hz。H=2 的实系数总数为 18，教程 07 的实际扫频使用 512 点。",
      limit:
        "特征分解不含阻尼和限位接触。不要把无阻尼固有频率直接标成非线性共振峰，也不要擅自把输入阻尼矩阵对称化。",
      cost: "稠密对称广义特征分解约 O(N³)。三维小模型可以完整求谱，大型受约束有限元通常只求感兴趣频带。",
      sources: ["nhp/models/three_dof.py", "nhp/harmonic/model.py", "nhp/forces/gap.py"],
      refs: ["docs/examples.md", "docs/harmonic.md"],
      casePath: "demo/basics/07_double_gap_h2.ipynb",
      test: "tests/test_double_gap.py",
      quiz: {
        q: "为何用 eigh(K,M) 做线性检查时应排除限位刚度？",
        options: [
          "特征值计算完全不能包含弹簧",
          "限位刚度总比结构刚度小",
          "检查的基线是未碰限位的局部运动",
        ],
        answer: 2,
        why: "在间隙内部限位力为零，线性基线可以单独检查物理矩阵。闭合状态则需相应切线。",
      },
      python:
        "import numpy as np\nfrom scipy.linalg import eigh\nfrom nhp.models.three_dof import double_gap_problem\np = double_gap_problem(harmonics=2, samples=128)\nK, M = p.model.K.numpy(), p.model.M.numpy()\nlam, V = eigh(K, M)\nassert p.size == 18 and np.all(lam > 0)\nassert np.allclose(V.T @ M @ V, np.eye(3))\nprint(np.sqrt(lam)/(2*np.pi), p.model.natural_frequencies())",
    },
    {
      id: "f04",
      title: "Petrov 接触模型与预载补偿",
      question: "照着论文输入相同的预载，法向平均位移为什么仍会差一个常量？",
      intuition:
        "总接触力和扣除了初始静平衡的增量力具有不同零点。若把静态预压同时移到内力与外力两边，直流平衡就会改变，开闭时刻也可能随之变化。",
      math: String.raw`N=[N_0+k_y y]_+,\qquad R_y^{\rm int}=N-[N_0]_+,\qquad |T|\le\mu N`,
      derive: [
        "friction_contact 的自由度顺序是切向 x 和法向 y，单位质量，对角结构刚度为 40 与 80。各轴施加正弦力，法向运动改变切力上限。",
        "先确定静态参考。balanced=True 时内部反力已扣除初始正预载，外载无需再加补偿。",
        "balanced=False 时在外载直流法向项加入 −max(N₀,0)，从而恢复使用总法向力的方程形式。两种约定的非零谐波外载保持一致。",
        "在完全相同的角频率比较两个 forcing 向量。再用零预载、负预载作边界对照，检查差别是否只在预期的一个槽内。",
      ],
      example:
        "在接触峰算例的共用模型中，正预载 300 使两种外载的法向直流差为 300，负预载 −50 时差为零。下面只做装载检查，尚未求出接触响应。",
      limit:
        "负预载可代表初始间隙，不能由补偿差为零推出整周期都开离。复算论文前还要对照激振相位和报告的观测量。",
      cost: "比较外载只需线性扫描系数。先做此检查可避免把错误的静态参考带入昂贵的多频扫描和事件定位。",
      sources: ["nhp/models/petrov.py", "nhp/forces/friction.py"],
      refs: ["docs/petrov.md", "docs/contact_wide.md"],
      casePath: "demo/contact_peaks.py",
      test: "tests/test_shooting.py",
      quiz: {
        q: "取 N₀=−50，balanced 两种模式的法向外载直流差是多少？",
        options: ["0", "−50", "50"],
        answer: 0,
        why: "补偿值只取初始预载正部。负值仍会进入接触律，影响接触边界。",
      },
      python:
        "from nhp.models.petrov import friction_contact\nfor n in (300., -50.):\n    a = friction_contact(n0=n, balanced=True)\n    b = friction_contact(n0=n, balanced=False)\n    du = a.forcing(a.scalar(8)) - b.forcing(b.scalar(8))\n    assert du[0, 1].item() == max(n, 0)\n    assert du.abs().sum().item() == max(n, 0)\n    print(n, du[0, :2].tolist())",
    },
    {
      id: "f05",
      title: "结构损耗与黏性阻尼",
      question: "同一自由度在不同频率下，为什么阻尼耦合块可能保持不变？",
      intuition:
        "论文特例用相位域损耗系数描述耗散。把它写成等效黏性系数时，该系数含频率倒数，和时间求导带来的频率因子恰好抵消。",
      math: String.raw`G_h=h\omega\,\frac{1.6}{\omega}=1.6h,\qquad \partial_\omega G_h=0,\qquad D_h=K-(h\omega)^2M`,
      derive: [
        "在实 Fourier 基下，一个正阶的动刚度包含对角惯性块 D 和余弦、正弦之间的反对称耦合 G。",
        "普通常黏性阻尼给 G=hωC。StructuralLoss 为指定论文的标量模型覆写 get_A，要求输入 C 为零，避免重复加入阻尼。",
        "模型方法 harmonics(3) 表示直流及两阶正谐波。矩阵位置 [4,5] 是第二阶余弦行、正弦列，适合单独检查损耗耦合。",
        "对比两个角频率的 G 与 get_DADw。再检查 D 的导数，确认损耗项不变时惯性仍有频率依赖。",
      ],
      example:
        "2006 年恒法载算例通过 damper(loss=True) 使用这种约定。下面在 4 和 8 rad/s 读取二次谐波耦合，均为 3.2，导数均为零。用 C=0.4 的恒黏性模型再算，结果会随频率成比例变化。",
      limit: "此特例仅针对指定的定常谐波方程。不能直接把它拿去做任意瞬态积分或推断一般材料损耗规律。",
      cost: "更换小型线性块不改变谐波矩阵的规模。保留解析导数有助于避免在频率差分中让两个近似相消的项放大误差。",
      sources: ["nhp/models/petrov.py", "nhp/harmonic/linear.py"],
      refs: ["docs/constant_preload.md", "docs/algorithms.md"],
      casePath: "papers/2006_direct_resonance/constant.py",
      test: "tests/test_example_peaks.py",
      quiz: {
        q: "在该特例中，哪个量仍随正角频率改变？",
        options: ["固定阶的损耗耦合", "模型中显式给定的零黏性系数", "动刚度中的惯性项"],
        answer: 2,
        why: "损耗块的频率因子恰好抵消，惯性块仍正比于负的频率平方。",
      },
      python:
        "from nhp.models.petrov import StructuralLoss\na = StructuralLoss(M=1, C=0, K=40).harmonics(3)\nfor w in (4., 8.):\n    G2 = a.get_A(w)[0, 4, 5].item()\n    dG2 = a.get_DADw(w)[0, 4, 5].item()\n    print(w, G2, dG2)\n    assert abs(G2 - 3.2) < 1e-14 and dG2 == 0",
    },
    {
      id: "f06",
      title: "单侧间隙的起算检查",
      question: "怎样在进入碰撞区之前，给事件积分和谐波求解器找一个共同的解析参照？",
      intuition:
        "先假设运动始终在限位以内，用线性响应的连续峰值检验这条假设。若仍有正余量，就得到了带间隙模型的一条自洽解。",
      math: String.raw`g>A(\omega)=\frac{100}{\sqrt{(40-\omega^2)^2+(0.4\omega)^2}}\quad\Longrightarrow\quad F_{\rm gap}(\theta)=0`,
      derive: [
        "gap_problem 组装 M=1、C=0.4、K=40 的振子，间隙 10，接触刚度初值 1，事件法积分，保留三阶谐波。",
        "先取 ω=4 rad/s。线性幅值小于间隙，位移均值为零，所以整周无需触发限位。",
        "用 Newton 求响应并取第一谐波幅值，与解析表达式对照。读取当前接受状态的 aft.get_vector，要求所有投影反力接近零。",
        "再调高激振频率或降低间隙，观察首次接触后直流偏置和高次成分如何出现。stiffness_peaks 在正刚度范围继续追踪峰值。",
      ],
      example:
        "下面计算的线性幅值约 4.15744，距上限仍有 5.84256。作为练习，把角频率改成 6.3 rad/s，先判断旧断言为什么应失效，再对照基本算例 06。",
      limit: "单谐波、零均值时才能用 A 直接检验间隙。若有静载或多次谐波，需要精确找全波形的最大值。",
      cost: "无接触点可以直接用线性初值。实际追峰需要多次校正，程序分别缩放位移、频率和刚度再量弧长。",
      sources: ["nhp/models/peaks.py", "nhp/forces/gap.py"],
      refs: ["docs/algorithms.md", "docs/gap_1d_solver.md"],
      casePath: "demo/basics/06_gap_peaks.ipynb",
      test: "tests/test_resonance.py",
      quiz: {
        q: "给定向上静偏移 7 和基波幅值 4，间隙 10，会怎样？",
        options: ["幅值小于 10，必定不碰", "最高位移 11，会触发限位", "需要先知道采样点数才能判断"],
        answer: 1,
        why: "连续波形的峰值等于偏移加幅值。只看交流分量会遗漏由静载引起的接触。",
      },
      python:
        'from math import hypot\nfrom nhp import NewtonSolver\nfrom nhp.models.peaks import gap_problem\np = gap_problem("analytic")\nq = NewtonSolver(p).solve_w_X(4.)\nA = q[0, 2:4].norm().item()\nassert A < p.fn.g and abs(A - 100 / hypot(24, 1.6)) < 1e-11\nassert p.aft.get_vector().abs().max().item() < 1e-12\nprint(A, p.fn.g - A)',
    },
    {
      id: "f07",
      title: "恒预载摩擦与全粘上限",
      question: "继续增加预载时，什么时候可以用等效线性公式代替逐点追峰？",
      intuition:
        "在恒正压力和居中全粘的条件下，切向弹簧始终弹性加载。此时增加预载主要扩大摩擦上限，局部线性刚度已经不再变化。",
      math: String.raw`K_s=K+k_x,\quad \omega_s^2=\frac{K_s}{M}-\frac{C^2}{2M^2},\quad A_s=\frac{F}{\sqrt{(K_s-M\omega_s^2)^2+(C\omega_s)^2}},\quad N_s=\frac{k_x A_s}{\mu}`,
      derive: [
        "friction_problem 使用单切向自由度和不随相位变化的法向载荷。假设无滑移且平均切向偏置居中，支承与接头弹簧并联。",
        "对等效线性振子的幅值分母平方求驻点，取正频率得到 ωₛ。代回求位移峰值，再按摩擦圆边界求临界预载 Nₛ。",
        "preload_peaks 从两个预载种子建立加权弦长。延拓中检查预载严格超过界值，峰频、幅值和高次系数也符合全粘解。",
        "全部条件满足时直接校正到终点，减少平台上的中间步。用较低预载的常规延拓作对照，观察滑动耗能和幅值如何变化。",
      ],
      example:
        "基本算例 11 的 K=40、kₓ=30、μ=0.3。下面用等效线性解得到 ωₛ≈8.36182 rad/s、Aₛ≈29.8893、Nₛ≈2988.93。这里给出的是全粘界值，寻找最小响应峰还需另做参数优化。",
      limit:
        "法向载荷时变、分离、未居中的记忆或多自由度耦合都可能使该判据失效。若阻尼大到正峰频不存在也不能套用。",
      cost: "平台预判只需几个标量运算，能减少后续弧步。进入平台之前仍需定位粘滑事件，并检查完整波形。",
      sources: ["nhp/models/peaks.py", "nhp/analysis/resonance.py"],
      refs: ["docs/algorithms.md", "docs/examples.md"],
      casePath: "demo/basics/11_friction_peaks.ipynb",
      test: "tests/test_resonance.py",
      quiz: {
        q: "仅凭预载高于解析界值，代码会直接跳到终点吗？",
        options: ["总会", "还要核对峰频、幅值及高阶响应", "只取决于迭代次数"],
        answer: 1,
        why: "解析界值建立在居中全粘假设上，仍需数值状态支持这一假设。",
      },
      python:
        'from math import hypot, sqrt\nfrom nhp.models.peaks import friction_problem\np = friction_problem(3, "analytic")\nk = p.model.K.item() + p.fn.kx\nc, m = p.model.C.item(), p.model.M.item()\nw = sqrt(k/m - c*c/(2*m*m))\nF = p.forcing(p.scalar(w))[0, 2:4].norm().item()\nA = F / hypot(k - m*w*w, c*w)\nlimit = p.fn.kx * A / p.fn.mu\nassert 2980 < limit < 3000\nprint(w, A, limit)',
    },
    {
      id: "f08",
      title: "同步转速模型的频率切线",
      question: "改变转速时，为什么只对谐波因子 hω 求导是不够的？",
      intuition:
        "同步转子在变速时同时改变外载、结构刚度和速度耦合。若遗漏结构矩阵本身的变化，定频响应仍可能正确，沿频率的灵敏度与峰值位置却会偏移。",
      math: String.raw`\begin{aligned}D_h&=K_0+\omega K_1+\omega^2K_2-h^2\omega^2M,\\G_h&=h\omega(C_0+\omega C_1),\\D'_h&=K_1+2\omega(K_2-h^2M),\quad G'_h=hC_0+2h\omega C_1.\end{aligned}`,
      derive: [
        "RotorModel 接收六个同形实矩阵。转速的单位为 rad/s。谐波展开中的 h 表示响应谐波序号，速度相关系数的自变量仍是基准转速。",
        "将 D、G 组装成实矩阵，上右块为 G，下左块为 −G。对整个乘积求导保留两次来自 ωC₁ 的贡献。",
        "用 get_DADw 与中心差分比较，并可对 get_D2ADw2 重复检查。固定速度下研究扰动增长时，改看 get_B 的变分矩阵。",
        "若还采用同步不平衡力，平衡频率偏导需另外减去载荷导数。关联碰摩案例采用普通常矩阵，可作为只改变外力的对照。",
      ],
      example:
        "按转速导数回归例取 C₀=0.2I、C₁=0.1I、ω=6。第一谐波耦合块导数的对角元为 1.4。下面以 10⁻⁵ 为差分半步核对全矩阵。",
      limit: "实现采用同步转速关系。独立转速与外部激励频率需要两个参数，不能直接把二者的导数混用。",
      cost: "显式导数与组装单个频率块同阶，中心差分至少要两次装配。大模型可改比较作用到选定向量上的结果。",
      sources: ["nhp/models/rotor.py", "nhp/harmonic/linear.py"],
      refs: ["docs/architecture.md", "docs/derivatives.md"],
      casePath: "demo/rub_peaks.py",
      test: "tests/test_teaching_regressions.py",
      quiz: {
        q: "若只对 hω 求导，在 h=1、ω=6 的例子中会把 1.4 算成多少？",
        options: ["0.2", "1.2", "0.8"],
        answer: 2,
        why: "冻结 C(ω) 后只保留 C₀+ωC₁=0.8，漏掉了另一个 ωC₁。",
      },
      python:
        "import torch\nfrom nhp.models.rotor import RotorModel\nI = torch.eye(2, dtype=torch.float64)\nL = RotorModel(I, .2*I, .1*I, 40*I, .3*I, .02*I).harmonics(3)\nw, h = 6., 1e-5\nfd = (L.get_A(w+h) - L.get_A(w-h)) / (2*h)\ndA = L.get_DADw(w)\ntorch.testing.assert_close(fd, dA, atol=5e-9, rtol=1e-9)\nprint((fd-dA).abs().max().item(), dA[0, 4, 6].item())",
    },
    {
      id: "f09",
      title: "四叶片环与行波激励",
      question: "如何同时核对叶片间的相位差、首尾连接和接头内力方向？",
      intuition:
        "叶盘每个扇区都使用自己的两组局部坐标。相邻叶片的相对位移经过旋转后交给摩擦律，再按虚功等价把力装回去。首尾接头若漏装，就会把环误建成开链。",
      math: String.raw`f_j=\binom{A}{0.1A}\cos(\theta-2\pi j N_d/N_b),\qquad r=Q(x_j-x_{j+1}),\quad (f_L,f_R)=(Q^\mathsf{T}T,-Q^\mathsf{T}T)`,
      derive: [
        "get_KCM 返回刚度、阻尼、质量。每个扇区依次放叶片 x、y 和轮盘 x、y。四扇区共有 16 个自由度，叶片载荷只绑定其中 8 个。",
        "blade_load 按节径生成余弦与正弦系数。展开 cos(θ−φ) 时正弦项为正 sin φ，节径取反会反转行波。",
        "BladeFriction.interfaces 在提取后的 8 行局部位移中寻找相邻对。最后一片的索引回到第一片。M 存旋转 Q，N 存其转置，与物理质量矩阵 M 的含义不同。",
        "局部接触雅可比经 BᵀJ_local B 装回全局。平移所有叶片同样的向量不应改变相对位移，界面两边的内力和应为零。",
      ],
      example:
        "基本算例 14 用四叶片、节径 1。下例把激振幅值改成 10，x 向余弦系数依次为 10、0、−10、0，正弦系数为 0、10、0、−10。打印的末对是局部行 (6,7) 与 (0,1)。",
      limit: "本例是集中参数模型和采样摩擦。它不提供真实叶冠面积、三维应力或八叶盘的材料与边界条件。",
      cost: "不同接头的局部力可独立计算，共享叶片上的力仍须相加。当前小模型用张量与显式转移矩阵，叶片很多时应核查矩阵存储开销。",
      sources: ["nhp/models/blade.py", "nhp/loads.py"],
      refs: ["docs/examples.md", "docs/architecture.md"],
      casePath: "demo/basics/14_blade_lumped.ipynb",
      test: "tests/test_model_inputs.py",
      quiz: {
        q: "从局部界面力回装到叶片坐标时该用哪个变换？",
        options: [
          "位移提取矩阵的转置，并保留两边相反的符号",
          "直接复制相同方向的力到两片",
          "只施加给编号较小的叶片",
        ],
        answer: 0,
        why: "对虚位移写出 TᵀQ(δx_L−δx_R)，即可读出两边等大反向的节点力。",
      },
      python:
        "from math import pi\nimport torch\nfrom nhp.models.blade import blade_load, BladeFriction, get_KCM\nd = (0, 1, 4, 5, 8, 9, 12, 13)\nF = blade_load(d, blades=4, nodal_diameter=1, amplitude=10)\na = F.bind(Nh=2, Nf=16).get_f(1.).reshape(4, 16)\ne = BladeFriction(d, 30, 40, 300, .3, pi/4, 4)\nK, C, M = get_KCM(4)\nassert K.shape == (16, 16) and a[3, 4].item() == 10\ntorch.testing.assert_close(e.N @ e.M, torch.eye(2, dtype=e.M.dtype))\nprint(a[2:4, ::4], e.interfaces[-1])",
    },
    {
      id: "f10",
      title: "用 scikit-fem 装配 H8 实体",
      question: "在拿到大型叶盘网格之前，怎样用一个立方体验收三维有限元装配？",
      intuition:
        "给所有节点相同的刚体平移，弹性应变应为零，惯性对应实体总质量。一个八节点单元就能检查坐标单位、局部编号、积分和自由度排列。",
      math: String.raw`M_e=\int_{\Omega_e}\rho N^\mathsf{T}N\,dV,\quad K_e=\int_{\Omega_e}B^\mathsf{T}DB\,dV,\quad u_x^\mathsf{T}M_eu_x=\rho V`,
      derive: [
        '安装可选依赖 python -m pip install -e ".[fem]"。坐标数组每行一个 xyz，单元行使用零基 C3D8 顺序。对每个 Gauss 点检查 Jacobian 行列式为正。',
        "ndcsi4.assemble 采用 E=210 GPa、ν=0.3、ρ=7860 kg/m³。assemble_h8 把局部顺序转换到 scikit-fem 参考单元并构造 ElementVector。",
        "通过 asm 分别积分一致质量与各向同性刚度。返回的 FEMatrices 使用主机上的双精度 SciPy CSR，每个节点按 x、y、z 排列。",
        "把所有节点的 x 分量设为 1，另两个分量为零。检查质量二次型，再把刚体残余力除以矩阵范数与位移范数，避免把刚度量级当作绝对误差。",
      ],
      example:
        "下面的 1 m 单位立方体采用八叶盘材料，预期实体质量为 7860 kg。要对照实际扇区，请按 disk_contact 的说明准备匹配版本的公开输入。这个小例没有读取或下载外部网格。",
      limit:
        "未约束实体存在刚体模态，不能把自由体刚度直接交给假设正定的求解器。单元质量正确也不保证网格或材料模型足够精细。",
      cost: "一个 H8 单元有 24 个位移自由度，局部块上限为 576 个条目。共享节点重复项合并后才得到全局稀疏结构。",
      sources: ["nhp/models/ndcsi4.py", "nhp/fem/assembly.py"],
      refs: ["docs/fem.md", "docs/disk_contact.md"],
      casePath: "research/sector_mesh/run.py",
      test: "tests/test_research_fem.py",
      quiz: {
        q: "给每个节点的三个分量全填 1，质量二次型会得到什么？",
        options: ["实体质量的三分之一", "零", "实体质量的三倍"],
        answer: 2,
        why: "三维平移向量的模平方为 3。要取实体质量应选择一个单位方向，或对三个方向的和除以 3。",
      },
      python:
        'import numpy as np\nfrom nhp.models.ndcsi4 import assemble\nx = np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],\n              [0,0,1],[1,0,1],[1,1,1],[0,1,1]], dtype=float)\nfe = assemble(x, np.arange(8)[None, :], backend="skfem")\nu = np.tile([1., 0., 0.], 8)\nassert fe.K.shape == (24, 24) and fe.K.format == "csr"\nassert np.isclose(u @ (fe.M @ u), 7860.)\nprint(fe.K.nnz, (fe.M.sum()/3).item())',
    },
    {
      id: "f11",
      title: "叶冠接触面积与节点权重",
      question: "把接头面细化为更多节点，如何避免总预载也跟着变大？",
      intuition:
        "压力是单位面积的力。若每个节点都直接施加同一个预载值，总量会随网格改变。先把真实面片面积分配给节点，再确定每个局部接头代表多少接触面。",
      math: String.raw`A_e=\tfrac12\|(x_c-x_a)\times(x_d-x_b)\|,\quad a_i=\sum_{e\ni i} A_e/4,\quad w_i=\frac{a_i}{\sum_j a_j}`,
      derive: [
        "从 H8 的六个候选面取出四个角点都属于目标叶冠面的四边形。patch 要求目标拓扑是规则的 3×3 分区或其均匀细分。",
        "用两条对角矢量的叉积求平面面积，检查面积和每个目标节点的权重为正。对每个单元把四分之一面积分给各角。",
        "np.bincount 按全局节点编号归并，之后按传入的 side 顺序取回结果。若后续配对重排，权重必须跟着节点一起重排。",
        "给定均匀压力时用压力乘节点面积。若输入为总预载，先归一化面积再分配。出口检查节点力总和与目标总量。",
      ],
      example:
        "简化回归网格由宽 1、2、3 和高 2、3、4 的九个矩形组成，总面积 54。左下角点权重为 0.5，内部大节点达到 8.75。试着重排 side 并验证总面积不变。",
      limit:
        "这是平面四角等分的面积近似。强翘曲面、非匹配网格以及非均匀压力场要独立检验面积、合力和力矩。",
      cost: "候选面筛选和节点累加随网格大小增长，几何固定时可在扫频前计算一次，供所有参数点复用。",
      sources: ["nhp/models/ndcsi4.py"],
      refs: ["docs/disk_contact.md", "docs/shroud_patches.md"],
      casePath: "demo/05_disk_contact.ipynb",
      test: "tests/test_shroud_geometry.py",
      quiz: {
        q: "已知总预载为 P，改变接触面网格时应怎样向节点分配？",
        options: ["每个节点都赋值 P", "按 P 乘归一化节点面积分配", "只按节点编号递增分配"],
        answer: 1,
        why: "权重和为 1 才能保持总量。若输入本来就是压力，则应直接乘带量纲的面积。",
      },
      python:
        "import numpy as np\nfrom nhp.models.ndcsi4 import patch\nx = np.array([[i,j,h] for h in (0,1) for j in (0,2,5,9)\n              for i in (0,1,3,6)], dtype=float)\no = np.array([0,1,2,4,5,6,8,9,10])[:, None]\ncells = o + [0,1,5,4,16,17,21,20]\nfaces, area = patch(x, cells, np.arange(16))\nassert len(faces) == 9 and abs(area.sum()-54.) < 1e-12\nprint(area.reshape(4,4), area.sum())",
    },
    {
      id: "f12",
      title: "八叶盘的周期约束与谱",
      question: "扇区相位约定写反时，怎样用两个节点就发现错误？",
      intuition:
        "同一个叶盘可以从盘切面连续条件和叶冠相对运动两个方向描述。将叶冠设为完全刚接时，两种描述必须兼容。数值上可以检验跳量算子是否消去所有受约束位移。",
      math: String.raw`T=T_0+e^{-i\phi}T_1,\quad Bu=Q(u_H-e^{-i\phi}Ru_L),\quad BT=0,\quad (T^\mathrm{H}KT)v=\lambda(T^\mathrm{H}MT)v`,
      derive: [
        "八叶盘节距为 π/4，节径乘节距得到相位 φ。connections 旋转一侧节点再找最近邻，检查一对一匹配和 5 nm 的最大距离要求。",
        "trace 消去固定坐标和配对高侧坐标。shroud_map 在法向压紧、径向和轴向计算相对运动，复力回装需要共轭转置。",
        "完全刚接时用 BT 的范数检查符号与旋转是否一致。自由叶冠仅约束盘切面，叶冠相对运动仍应保留。",
        "spectrum 在各节径上调用 scipy.sparse.linalg.eigsh，设置质量矩阵和零移位。核对正特征值及广义特征残差后将频率转为 Hz。",
      ],
      example:
        "下例只用两个配对节点，取第三节径。T 为 6×3，B 为 3×6，BT 范数应接近双精度噪声。把 T 中指数符号改反，第三节径会暴露错误。零节径无法做这一检查。",
      limit: "叶冠刚接是极限比较。真实摩擦或失谐可能重新耦合节径，单个扇区谱不足以判定整环非线性稳定。",
      cost: "调谐扇区的节径求谱可并行。每个移位分解会消耗内存，要按最大分解占用限制并发数，并控制 BLAS 线程。",
      sources: ["nhp/models/ndcsi4.py", "nhp/fem/cyclic.py"],
      refs: ["docs/disk_contact.md", "docs/shroud_bloch.md"],
      casePath: "research/sector_mesh/benchmark.py",
      test: "tests/test_shroud_geometry.py",
      quiz: {
        q: "为何检验相位符号时应选第三节径而非零节径？",
        options: ["零节径下正负相位因子都等于 1", "第三节径的矩阵一定更小", "零节径没有物理含义"],
        answer: 0,
        why: "非零且不等于 π 的相位能把正负指数分开，暴露旋向不一致。",
      },
      python:
        "import numpy as np\nfrom scipy.sparse.linalg import norm\nfrom nhp.models.ndcsi4 import trace, shroud_map, PITCH\npair = (np.array([0]), np.array([1]))\na, b = trace(2, [], [pair])\nphi = 3*PITCH\nB = shroud_map(2, pair, phi)\nT = a + np.exp(-1j*phi)*b\nerr = norm(B @ T)\nassert err < 1e-12\nprint(T.shape, B.shape, err)",
    },
    {
      id: "f13",
      title: "稀疏平衡中的乘积补偿",
      question: "为什么把同一组位移代回同一个线性系统，会得到两种不同的残差？",
      intuition:
        "一行中相近的大力相减后，真正需要的可能是乘法舍掉的低位。用更准确的求和只能保留输入项已经携带的信息。所以先拆开乘积，再把载荷也放进同一次求和。",
      math: String.raw`p=\operatorname{fl}(uv),\quad p+\varepsilon=uv,\quad r_i=-\operatorname{fsum}\left(-b_i,\{p_{ij},\varepsilon_{ij}\}_{j}\right)`,
      derive: [
        "在正常指数范围的 binary64 运算中，Dekker 拆分使用 2²⁷+1 把乘数分为高低两部分。_product 用这些部分恢复乘积的舍入余项。",
        "accurate_residual 读取真实 CSR 的数据、列索引与行指针。每个乘积保留高、低两项，逐行用 math.fsum 将其与负载荷取和，最后反号。",
        "若解向量也分为高低两部分，传入 low 让两份稀疏作用一起累积。若先把两份位移普通相加，小修正可能再次消失。",
        "比较普通 b−A@x 和补偿结果。对特别敏感的小矩阵，还可用 Python 的精确有理数独立复核输入浮点数代表的方程。",
      ],
      example:
        "令 s=2⁻²⁷。精确乘积 (1+s)(1−s)=1−2⁻⁵⁴，在最近偶数舍入下乘积先变成 1。下例第一行普通残差约 −5.55×10⁻¹⁷，补偿后为零。请比较它相对第一项微小载荷的大小。",
      limit:
        "该技术检查的是已经存入矩阵和状态的数。装配或导入时已丢失的刚度项无法借助补偿恢复，极端上下溢也超出简单拆分的假设。",
      cost: "按完整 CSR 行分批生成补偿项，额外工作随非零元数量增长。适合终点审查和缺陷修正，通常不需要每个 Krylov 内积都使用。",
      sources: ["nhp/_roundoff.py", "nhp/fem/residual.py"],
      refs: ["docs/compensated_csr.md", "docs/csr_batches.md"],
      casePath: "research/sparse_solvers/compensated.py",
      test: "tests/test_residual.py",
      quiz: {
        q: "若先用普通乘法得到一个已经误舍为 1 的数，再用 fsum 减 1，能恢复乘积低位吗？",
        options: ["不能，需要先保留乘法余项", "能，fsum 等价于无限精度乘法", "只要把向量长度加倍就能"],
        answer: 0,
        why: "求和器只接收到两个已存值 1 和 −1。乘法阶段要先恢复遗漏部分。",
      },
      python:
        "import numpy as np\nfrom scipy.sparse import csr_matrix\nfrom nhp.fem import accurate_residual\ns, k = 2.**-27, 2.**-35\nA = csr_matrix([[1+s, -1],[-1, 1-s+k]])\nx, b = np.array([1-s, 1.]), np.array([-s*s, k])\nr = accurate_residual(A, x, b)\nassert np.linalg.norm(r) == 0\nprint(b - A @ x, r)",
    },
    {
      id: "f14",
      title: "同点导数与差分核验",
      question: "如何区分导数公式写错、两组解落在不同支、有限差分步长不合适？",
      intuition:
        "先独立求解观察响应是否一致，再把两套微分都带到同一个状态上。最后用只调用力函数的中心差分作第三条检查路径。",
      math: String.raw`J^{\rm FD}_{:j}=\frac{F(q+h e_j)-F(q-h e_j)}{2h},\qquad e_J=\frac{\|J_1-J_2\|_F}{\max(\|J_1\|_F,\|J_2\|_F)}`,
      derive: [
        "compare 用同一组物理矩阵和外载，把非线性对象独立复制给 analytic 与 ad 后端。两条 Newton 路线先各自启动，记录系数差与迭代次数。",
        "取解析路线的已接受 q 作为共同输入，依次比较力 F、Jacobian J 以及沿给定方向的 Jacobian 变化 DvJ。方向向量要去掉零阶正弦占位。",
        "分别用位移范数的 10⁻⁶ 和 10⁻⁹ 作差分步长。比较两组误差，观察截断误差、相消舍入与接触边界的影响。",
        "每个计时阶段预热两轮，随后交替执行两种后端。重复前重新处理投影，减少缓存造成的偏置。比较阶段中位数及原始波动。",
      ],
      example:
        "下例把标准立方对照缩到 H=2、32 相位点、两轮正式重复。J、DvJ 和 solve 各有两条路线，FD 有一条，共 14 条正式记录。断言导数差和计数，耗时不作通用断言。",
      limit:
        "相同的离散错误可能让 AD 和解析导数一起出错。极窄接触弧上差分可能跨过切换面，应另做变步长和事件序列检查。",
      cost: "n 个未知量的逐列中心差分需要 2n 次力评估。只比较方向导数可减少评估，但不能覆盖未激发的列。",
      sources: ["nhp/tools/DerivativeCheck.py"],
      refs: ["docs/derivatives.md", "docs/examples.md"],
      casePath: "demo/compare_derivatives.py",
      test: "tests/test_derivative_check.py",
      quiz: {
        q: "两套导数在各自收敛点不一致，首先如何分离误差来源？",
        options: [
          "直接比较两者耗时",
          "把两套投影都放到相同 q 和相同离散设置上",
          "每次把步长固定为机器精度",
        ],
        answer: 1,
        why: "不同状态下本来就可能有不同切线。同点复核先排除换支和迭代终点差异。",
      },
      python:
        'from nhp import Model, HarmonicLoad\nfrom nhp.forces import Cubic\nfrom nhp.tools.DerivativeCheck import compare\nm = Model(M=1, C=.4, K=40)\nload = HarmonicLoad((0,), sine=1)\nr, records = compare("mini", m, load, Cubic((0,), k=2),\n                     4., 2, 32, repeat=2)\nassert max(r["rel_J"], r["rel_DvJ"]) < 1e-10\nassert len(records) == 14\nprint(r["rel_J"], r["analytic_fd_6"], len(records))',
    },
    {
      id: "f15",
      title: "嵌套计时与失败成本",
      question: "Newton、力投影和线性求解各自用了多少时间？为什么把计时表各行相加会超过实际运行时间？",
      intuition:
        "把一次校正看成嵌套调用。外层时钟在子任务执行时仍往前走。接受与拒绝的尝试都消耗资源，报告应区分总成本、调用次数与最终接受点数。",
      math: String.raw`\overline t_i=\frac{\sum_{j=1}^{n_i}t_{ij}}{n_i},\qquad t_{\rm self}=t_{\rm parent}-\sum_{\text{children}} t_j`,
      derive: [
        "将 Timings 实例传给 gap_problem 的 timing_hook。装饰器 timed 读取实例上的钩子，未启用时直接调用原方法。",
        "measure 进入时读取 perf_counter，在 finally 中记录耗时。即使求解抛出异常，已经进入的阶段仍有记录。",
        "summary() 的每项依次为调用次数、累计秒数和最长单次秒数。先看次数与均值，长尾可由最长值提示，分位数还需要保留逐次记录。",
        "要算独占时间，须有对应到父调用的直接子段。只有汇总表时，跨调用的嵌套关系无法从总秒数推回。测 GPU 墙钟耗时还须在起止处同步相关设备。",
      ],
      example:
        "下例对间隙模型做一次 ω=6.3 rad/s 的 Newton 校正，核对收敛与外层调用次数。测试另用模拟时钟构造外层 6 s，其中内层 2 s，随后独立失败的内层再用 1 s。两行累计分别为 6 和 3 s，实际被计时覆盖的区间合计 7 s。",
      limit:
        "记录到调用不等于求解成功。不要只统计已收敛的末次尝试，也不要把 CPU 提交 GPU 任务所用时间当作设备计算时间。",
      cost: "每段需要两次读钟与一次汇总。短内核受记录开销影响较大，宜按批次计时，并在相同输入下对照启用与关闭记录时的结果。",
      sources: ["nhp/timing.py", "nhp/tools/Experiment.py", "nhp/models/peaks.py"],
      refs: ["docs/examples.md", "docs/derivatives.md"],
      casePath: "demo/basics/06_gap_peaks.ipynb",
      test: "tests/test_timing.py",
      quiz: {
        q: "外层持续 6 s，内含两个互不重叠的直接子段，分别为 2 s 与 1 s。外层独占时间是多少？",
        options: ["9 s", "6 s", "3 s"],
        answer: 2,
        why: "只从外层跨度扣除其内部直接子段的并集，6−2−1=3 s。",
      },
      python:
        'from nhp import NewtonSolver\nfrom nhp.models.peaks import gap_problem\nfrom nhp.timing import Timings\ntimer = Timings()\np = gap_problem("analytic", timing_hook=timer)\nsolver = NewtonSolver(p)\nq = solver.solve_w_X(6.3)\nstats = timer.summary()\nassert stats["solver.newton"][0] == 1\nassert solver.last_info.converged\nprint(q.norm().item(), sorted(stats))',
    },
    {
      id: "f16",
      title: "并发调度与两种微分的公平比较",
      question:
        "要同时跑多个示例并比较 AD 与解析导数，怎样避免把任务缓存、线程争抢或网格变化误读为算法优势？",
      intuition:
        "把同一算例的两种微分作为一对，固定物理参数、投影方式和输出。并发放在互相独立的算例之间。求解耗时与整个实验批次的完工时间衡量不同的问题。",
      math: String.raw`T_{\rm batch}\ge\max\!\left\{\max_i t_i,\ \frac{1}{p}\sum_i t_i\right\},\qquad t_i=t_{i,\rm AD}+t_{i,\rm analytic}`,
      derive: [
        "在完整仓库中运行 python -m nhp.tools.Benchmark --demo 01 02 --jobs 2。ThreadPoolExecutor 调度两组任务，每组内部按 ad、analytic 的次序依次调用独立 Python 子进程。",
        "子进程将 OMP、MKL 和 OpenBLAS 线程数设为 1，绘图使用 Agg。记录线程配置及主机负载，先用单组复核正确性再扩大并发。",
        "先查求解状态、残差、迭代与重试。逐点比较曲线要求横坐标形状相同，且 np.allclose 通过相对容差 10⁻¹⁰、绝对容差 10⁻¹² 的检验。网格不同就回到同点复算。",
        "已有 summary.json 会被复用。复测选新的 --output 目录，保留旧结果。若关注微分本身，另做交替顺序的重复试验来消除固定顺序的影响。",
      ],
      example:
        "下例只检查参数解析和四个任务的构成，不启动批处理。--derivatives analytic 选择微分方式，--integration event 选择接触力积分方式。研究前者时后者应保持不变。若两组独立任务分别耗时 5 和 9 s，双工作线程理想下界为 9 s。",
      limit:
        "缓存命中不能算作本轮计算提速。两条路径即使峰值接近，也可能经历不同折返、截断或失败位置，必须合看解支与残差。",
      cost: "下界假定各组耗时已给定且无额外争用。子进程的启动、加载、绘图和内存压力会影响实测吞吐率。",
      sources: ["nhp/tools/Benchmark.py", "nhp/tools/Experiment.py"],
      refs: ["docs/examples.md", "docs/architecture.md"],
      casePath: "demo/basics/run.py",
      test: "tests/test_basics.py",
      quiz: {
        q: "两次跑同一批算例，第二次几乎立即结束。先核实哪一项？",
        options: [
          "输出目录是否已有 summary.json",
          "AD 是否突然具有二次收敛性",
          "是否应把两个后端的曲线按频率强制排序",
        ],
        answer: 0,
        why: "_run_pair 会读取已有汇总，复测需要新的输出目录和真实执行记录。",
      },
      python:
        'from nhp.tools import Benchmark, Experiment\nparser = Experiment.argument_parser("compare", integration="aft")\nopt = parser.parse_args(["--derivatives","analytic","--integration","event"])\njobs = [(n, mode) for n in ("01", "02") for mode in Benchmark.BACKENDS]\nassert len(jobs) == 4 and all(i in Benchmark.BOOKS for i,_ in jobs)\nprint(opt.derivatives, opt.integration, jobs)',
    },
    {
      id: "f17",
      title: "扫频数据、接触反力与可追溯导出",
      question:
        "一行结果怎样同时描述位移、接触和收敛？怎样让后来的人区分真实零反力、漏采窄脉冲与中途终止？",
      intuition:
        "位移时程的采样最大值、接触力时程的采样峰值与接触力投影的直流分量有不同含义。把它们连同弧步次序和残差保存，才能重新判断曲线上的每一段。",
      math: String.raw`x_{\rm abs}=\max_j|x(\theta_j)|,\quad F_{\rm grid}=\max_j f_n(\theta_j),\quad F_0=\frac1{2\pi}\int_0^{2\pi}f_n(\theta)\,d\theta`,
      derive: [
        "gap_records 逐步读取 FrequencySweep，要求包含起止点。每行保留 index、刚度、积分方式、谐波阶数、角频率与 residual_inf。",
        "x_abs 和 sampled_peak_normal_force 来自相位采样。mean_normal_force 读取投影向量的直流项。事件积分可纳入两个采样点之间发生的短接触。",
        "首点失败会抛出异常。后续遇到求解失败或步数上限，函数保留已有行并返回原因。应同时检查状态字符串和末点坐标。",
        "write_csv 按首行字段顺序写入非空记录。save_mat 另存扫频对象，坐标形状为 (n,1)，系数为 (n,1,2NhNf)，有时程才增加 x。折返支保留弧长次序。",
      ],
      example:
        "下面在 4 至 4.05 rad/s 的无接触区运行，得到 3 个接受点，法向平均力近零。首点 x_abs 约 4.157382，基频解析幅值约 4.157438。两者的微小差距来自采样相位没有正好命中峰顶。代码仅在内存中读取结果。",
      limit:
        "若 CSV 为空，write_csv 不会刷新旧文件。报告中应记录当前运行目录、终止原因和有效行数。零采样峰值也不能排除短暂接触。",
      cost: "每步保存少量标量，空间随步数线性增加。保留 d 个自由度、Nt 个相位点的完整时程还需约 8ndNt 字节双精度存储。",
      sources: ["nhp/tools/Results.py", "nhp/continuation/branch.py"],
      refs: ["docs/examples.md", "docs/algorithms.md"],
      casePath: "demo/basics/05_gap_1d.ipynb",
      test: "tests/test_sweep.py",
      quiz: {
        q: "事件投影得到正的平均法向力，但时域采样峰值为零。先检查什么？",
        options: ["把直流项全部清零", "接触区间是否落在相邻相位样本之间", "按反力大小重新排序所有弧步"],
        answer: 1,
        why: "事件积分可以检测到网格未采中的区间。核实进入与退出事件，并提高采样密度复查。",
      },
      python:
        'from nhp.models.peaks import gap_problem\nfrom nhp.tools.Results import gap_records\np = gap_problem("analytic")\nrows, status = gap_records(p, 4., 4.05, arc_len=.05)\nassert abs(rows[-1]["omega_rad_s"]-4.05) < 1e-10\nassert max(abs(r["mean_normal_force"]) for r in rows) < 1e-10\nprint(len(rows), status, rows[0]["x_abs"])',
    },
    {
      id: "f18",
      title: "用 Matplotlib 诊断离散峰值",
      question: "一条看似光滑的频响曲线能把峰值位置读到几位有效数字？",
      intuition:
        "从有精确解的线性振子开始，把网格上最大的纵坐标和连续解的驻值放在同一幅图中。这样能将绘图采样误差与方程求解误差分开。",
      math: String.raw`A=\frac{F}{\sqrt{(K-M\omega^2)^2+C^2\omega^2}},\qquad \omega_\star^2=\frac KM-\frac{C^2}{2M^2}`,
      derive: [
        "在导入 Display 前指定 Matplotlib 的 Agg 后端。先用 NumPy 生成 81 个角频率，在相同网格上计算幅值，明确横轴 rad/s 与纵轴 m。",
        "固定正弦力幅值 F>0，令幅值分母的平方对 ω 求导。除去 ω=0 的解，当右侧为正时得到正频率共振峰。",
        "把每条曲线写成 (x,y,label)，再传入 Panel 和 plot_panels。批量绘图用 close=True 释放绘图窗口。可从返回的 Figure 检查坐标轴、线条数和数据点数。",
        "增加网格密度，记录峰位偏差与峰高偏差。非线性弧长法产生的曲线按步序画，另用校正后的峰和折点作标记。",
      ],
      example:
        "取 F=M=1、K=40、C=0.4，ω 从 4 扫到 8 rad/s。网格最大值在 6.30 rad/s，幅值 0.393856 m。连续解的峰位为 6.318228 rad/s，幅值 0.395482 m。试将 81 改成 161，并同步修改点数断言。",
      limit:
        "提高图片分辨率无法弥补频率网格太粗。若阻尼过大，正频率的驻值条件可能无解。多值分支上也不能沿用单值线性峰公式。",
      cost: "给定 n 个样本，线性幅值与最大值查找都只需 O(n) 操作。非线性问题中，每个新增采样点可能还要多次校正。",
      sources: ["nhp/tools/Display.py"],
      refs: ["docs/examples.md", "docs/algorithms.md"],
      casePath: "demo/basics/04_cubic_peaks.ipynb",
      test: "tests/test_display.py",
      quiz: {
        q: "保持原始频率数组不变，把导出分辨率从 100 dpi 调为 400 dpi，会怎样？",
        options: ["网格峰位不变", "峰位误差自动缩小四倍", "图上新增三个可验证的解点"],
        answer: 0,
        why: "渲染改变像素密度。网格峰位取决于数据点，连续峰还需要驻值求解或独立的网格收敛研究。",
      },
      python:
        'import matplotlib\nmatplotlib.use("Agg")\nimport numpy as np\nfrom nhp.tools.Display import Panel, plot_panels\nw = np.linspace(4, 8, 81)\na = 1/np.hypot(40-w*w, .4*w)\npanel = Panel([(w, a, "linear")], "rad/s", "m")\nfig = plot_panels([panel], close=True)\nassert len(fig.axes) == 1 and len(fig.axes[0].lines[0].get_xdata()) == 81\nprint(w[a.argmax()], a.max())',
    },
    {
      id: "f19",
      title: "从 Notebook 到可复算的离线报告",
      question: "怎样判断一张随报告交付的图来自本次运行，并让同学在自己的机器上重做？",
      intuition:
        "把发现算例、执行内核、生成图文与组织目录拆开。目录可以读取历史输出，只有本次执行的源文件、配置和结果对应起来，才能证明某一幅图属于某次试验。",
      math: String.raw`N_{\rm png}=\sum_{c\in\mathcal C}\sum_{o\in O_c}\mathbf1\{\texttt{image/png}\in D_o\}\ \ge 1`,
      derive: [
        '在完整仓库和独立 Python 环境中运行 python -m pip install -e ".[demo,notebooks]"。cases 从每本 Notebook 的 metadata.nhp.source 取稳定名称，不会启动 Jupyter。',
        "执行 python -m demo.basics 01 时，execute 用当前解释器启动新内核，固定数学库线程和内嵌绘图后端。nbclient 的单元超时设置为 1800 秒。只运行来源可信且已审阅的 Notebook。",
        "export 遍历每个单元 c 的输出 O，检查输出数据 D 中的 PNG。至少需要一幅内嵌图，随后保留已运行的 Notebook、独立图片和 HTML。fragment 用 Pandoc 转为含 MathML 的网页，不执行单元。",
        "若只需重算数据，可运行 python -m demo.basics.run 01 --derivatives analytic --no-show，按编号执行代码单元并覆盖参数。记录版本、命令、输出位置与完成状态。",
      ],
      example:
        "下例只列举 14 本基础 Notebook 并构造一个页面，检查标题中的 & 经 HTML 转义，且链接指向 01 的源文件。随后可独立运行上面的 01 命令，将结果目录中的第一张图与原始单元输出核对。",
      limit:
        "catalog 会列入此前已完成的本地输出，目录条数无法证明本轮重算数。page 转义标题和链接，正文按可信 HTML 处理，不能直接拼入不可信内容。",
      cost: "每本书启动独立内核可减少状态串扰，也有额外启动时间。独立图片和嵌入网页的副本会同时占用存储。",
      sources: ["nhp/tools/notebooks.py", "nhp/tools/pages.py"],
      refs: ["docs/examples.md", "docs/methods/README.md"],
      casePath: "demo/basics/__main__.py",
      test: "tests/test_basics.py",
      quiz: {
        q: "本次只选择编号 01，目录却仍有多本可读的报告。最可能是什么原因？",
        options: [
          "每个内核自动执行全部 Notebook",
          "catalog 会纳入其他编号已存在的完成结果",
          "Pandoc 自动求解了其他模型",
        ],
        answer: 1,
        why: "先查本次选择、输出和运行记录。目录负责导航，包含此前生成的报告。",
      },
      python:
        'from pathlib import Path\nfrom nhp.tools.notebooks import cases\nfrom nhp.tools.pages import page\nbooks = cases(Path("demo/basics"))\nassert len(books) == 14\nsource, name = books["01"]\nhtml = page("A & B", "<p>HBM</p>", [(name, source.as_posix())])\nassert "A &amp; B" in html and source.name in html\nprint(len(books), source.name, name)',
    },
    {
      id: "f20",
      title: "从可选依赖到设备端求解",
      question: "安装 Warp 后，装配、约束与线性求解究竟在哪个设备完成？怎样估计加速装配对总耗时的影响？",
      intuition:
        "顺着数组的驻留位置追踪每一步。返回主机 CSR 的装配接口和保留设备块稀疏矩阵的静力接口具有不同的传输成本、约束形式与可复用范围。",
      math: String.raw`S=\frac{1}{(1-f)+f/s+\Delta T/T_0},\qquad S_{\max}\le\frac{1}{1-f}\quad(0\le f<1,\ \Delta T\ge0)`,
      derive: [
        "在仓库根用 Python 3.11 的 tomllib 读取可选依赖。fem 提供 scikit-fem，warp 提供 warp-lang，amg 提供 PyAMG，cuda 包含 nvmath-python 与 CuPy。按需要安装相应组合并保留版本记录。",
        "用同一组小网格、材料和约束做基准。比较 scikit-fem CPU、Warp CPU 与 Warp CUDA 的双精度装配，核对质量、刚体模态与刚度。assemble_h8 和 assemble_t4 返回主机上的 SciPy CSR。",
        "research/cuda_fem/benchmark.py 对三种装配使用相同的 CPU 模态与受迫求解。另一个入口 WarpStatic 在选定设备保留受约束的 BSR 刚度和 Jacobi 预条件器，支持对称正定静力系统的 PCG 求解。",
        "单列首次编译和预热，重复时轮换顺序并同步设备。令基线总时长为 T₀，可加速部分占比为 f，其局部加速比为 s，额外传输与同步耗时为 ΔT。报告端到端速度、真实残差和物理响应。",
      ],
      example:
        "若原流程装配占 30%，装配快 10 倍，而新增传输耗时为原总时长的 5%，则总加速约为 1/(0.7+0.03+0.05)=1.28 倍。这是预算示例。下面的代码只列出依赖及代表模块是否可发现，不进行下载或 GPU 运算。",
      limit:
        "find_spec 无法证明驱动、运行库和硬件可用。WarpStatic 要求适当约束后正定，不能直接替代复动刚度、不定系统或一般非线性 Newton 校正。",
      cost: "重复右端可分摊设备初始化和矩阵构造。若每步都搬回主机，PCIe 传输和同步可能抵消核函数节省的时间。",
      sources: ["nhp/fem/assembly.py", "nhp/fem/warp.py", "nhp/fem/warp_static.py"],
      refs: ["docs/fem.md", "docs/warp_static.md"],
      casePath: "research/cuda_fem/benchmark.py",
      test: "tests/test_fem_backends.py",
      quiz: {
        q: "原流程仅有 20% 在装配。其他步骤不变且没有新增开销，单独优化装配的总加速极限是多少？",
        options: ["5 倍", "无限大", "1.25 倍"],
        answer: 2,
        why: "令装配时间趋近零，仍剩下原总时长的 80%。最大加速为 1/0.8。",
      },
      python:
        'import tomllib\nfrom pathlib import Path\nfrom importlib.util import find_spec\nmeta = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf8"))\nextras = meta["project"]["optional-dependencies"]\nmodules = {"fem":"skfem", "warp":"warp", "amg":"pyamg", "cuda":"cupy"}\nassert set(modules) <= set(extras)\nfor group, module in modules.items():\n    print(group, extras[group], find_spec(module) is not None)',
    },
  ],
);
