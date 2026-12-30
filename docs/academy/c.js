window.COURSE.push(
  ...[
    {
      id: "c01",
      title: "从自由度到局部力谱",
      question: "一个接头只占两个坐标，为什么它的切线会把不同谐波连在一起？",
      intuition:
        "把线性结构想成按谐波分开的振子。局部力元只看连接处的运动，但运动峰值来自所有谐波的叠加。先叠加、再求力，某阶的扰动就可能改写其他阶反力。",
      math: "\\widehat F=S^{\\mathsf T}P\\,f(BSX),\\qquad J=S^{\\mathsf T}P\\,D f\\,BS",
      derive: [
        '取最高阶 $H$。HarmonicProjection 按谐波、余弦或正弦、自由度排列，Nh 等于 $H+1$。直流正弦槽保留并写零。选择矩阵 $S$ 取出力元 DOF 中的通道。 用 projection_for("ad") 或 projection_for("analytic") 选择后端，依次调用 process(X)、get_vector() 和 get_jacobian()。',
        "均匀相位上用 $B$ 重构时程。相位导数对应复系数乘 $ih$，换为物理时间导数还需乘角频率。这里只写位移力，若力有记忆，$Df$ 会跨时间耦合。",
        "每个通道通过 $P$ 取均值和余弦、正弦分量，再由 _store_force 放回相同的全局槽位。上式针对采样投影和互异通道。事件积分可绕过等距投影，force_history 仍只返回采样诊断。",
      ],
      example:
        "在谐波方法示例中对同一组系数切换投影法。另做最小检验，令 $x=2+3\\cos\\theta$，四个相位得到 5、2、−1、2。取均值为 2，余弦内积乘 $2/4$ 得 3，正弦为 0。将 DOF 倒序，核对全局非零行随之置换。",
      limit:
        "能还原保留的位移谱，只要求样本数 $M>2H$，非线性产生的新频率仍可能混叠。两个力元作用于同一点时要跨力元累加，单次 index_copy 不承担重复索引求和。",
      cost: "$d$ 个活动通道用 FFT 重构和分析约需 $O(dM\\log M)$，另计力律与全局写回。显式局部雅可比有约 $d^2(2H+2)^2$ 个条目。",
      sources: [
        "nhp/forces/base.py",
        "nhp/forces/projection.py",
        "nhp/forces/auto/projection.py",
        "nhp/forces/analytic/projection.py",
      ],
      refs: ["docs/architecture.md", "docs/harmonic.md", "docs/algorithms.md"],
      casePath: "demo/harmonic_methods.py",
      test: "tests/test_sampled_force_derivatives.py",
      quiz: {
        q: "同一事件力元的采样时程全零，能否断言事件法反力谱为零？",
        options: ["能，FFT 的输入全为零", "只有直流分量必然为零", "不能，闭合弧可能位于样点之间"],
        answer: 2,
        why: "force_history 与事件投影读取同一条位移轨迹，前者仅取网格点，后者可积分网格间的正穿透。",
      },
    },
    {
      id: "c02",
      title: "立方弹簧与混叠",
      question: "为什么单一正弦输入也会算出错误的基波刚度？",
      intuition:
        "立方项会把频率相加。三次谐波反力即使不列入未知量，也能通过离散采样折回基波。用这个光滑力元可以单独测出混叠，排除粘滑记忆等影响。",
      math: "x=A\\cos\\theta\\ \\Rightarrow\\ kx^3=\\frac{kA^3}{4}(3\\cos\\theta+\\cos3\\theta)",
      derive: [
        "展开三倍角恒等式，基波等效刚度为 $3kA^2/4$，基波力对幅值的导数为 $9kA^2/4$。割线和切线相差三倍。",
        "Cubic 的解析切线是 $P\\,\\mathrm{diag}(3kx^2)B$。沿位移方向 $v$ 再求导，替换对角元为 $6kx(Bv)$，可用雅可比中心差分核验。",
        "CoupledCubic 对两轴使用相对量 $r=x_1-x_2$，输出 $(k_1r^3,-k_2r^3)$。对同向刚体平移求导应得零。若作内力对，还需两个刚度相等。",
      ],
      example:
        "在立方刚度教程的力元上单测 $A=k=1$。四点时 $\\cos3\\theta$ 与 $\\cos\\theta$ 的样值完全相同，得到基波 1。改成八点恢复 0.75，额外保留三阶则还能读取 0.25。可再用两自由度示例检查平移不变量。",
      limit:
        "纯三次、多项式输入带宽为 $H$ 时，要让产物的最高 $3H$ 不折回保留带，等距点数取 $M>4H$ 即足够。这条界不能用于接触截断等非多项式力。",
      cost: "逐样本力和切线因子只需 $O(M)$。显式左右乘稠密基矩阵构造单通道导数约为 $O(MH^2)$。",
      sources: ["nhp/forces/cubic.py", "nhp/forces/analytic/cubic.py", "nhp/forces/analytic/sampled.py"],
      refs: ["docs/harmonic.md", "docs/algorithms.md"],
      casePath: "demo/tutorials/01_cubic.ipynb",
      test: "tests/test_analytic_derivatives.py",
      quiz: {
        q: "在固定刚度下，幅值翻倍会使基波等效刚度增至多少倍？",
        options: ["4 倍", "8 倍", "2 倍"],
        answer: 0,
        why: "基波力随幅值的三次方变化，等效刚度还要除以幅值。",
      },
    },
    {
      id: "c03",
      title: "单侧间隙与对称双限位",
      question: "为什么单侧限位会产生平均反力，双侧限位却可能只有奇次谐波？",
      intuition:
        "同一条正负对称的位移，单侧只在正峰附近产生力。若另一侧有完全对称的限位，两个半周反力相反，偶数阶积分逐项相消。",
      math: "f_+(x)=[k(x-g)]_+,\\qquad f_\\pm(x)=k\\big([x-g]_+-[-x-g]_+\\big)",
      derive: [
        "令 $[z]_+=\\max(z,0)$，$g\\ge0$。取正刚度时，单侧接触条件是 $x>g$，固定活动集内位移斜率为 $k$，对间隙的偏导为 $-k$。",
        "两侧相减后是奇函数。若 $x(\\theta+\\pi)=-x(\\theta)$，则反力满足同一关系。把 Fourier 积分拆成两个半周，得到因子 $1-(-1)^h$。",
        "对称间隙收至零时，两个正部合成线性弹簧。DoubleGap 的事件算法对这个极限单列处理，避免两条 ReLU 在原点都选零斜率。",
      ],
      example:
        "结合双侧间隙 H2 教程做手算。取 $x=\\cos\\theta$、$g=0$、$k=2$。单侧均值为 $2/\\pi$，余弦基波为 1。双侧均值为 0，余弦基波为 2。加一个静态偏置后检查偶次分量是否仍为零。",
      limit:
        "单侧 Gap 把刚度放在正部内部，DoubleGap 把它放在正部外部。测试有符号刚度时不能互换。双侧对称力律本身也不能保证每一条非线性解支都具备半波对称。",
      cost: "每通道 $M$ 个样点的判定为 $O(M)$。事件算法要分别寻找上下限位，代价随窗口数和谐波阶数变化。",
      sources: [
        "nhp/forces/gap.py",
        "nhp/forces/analytic/gap.py",
        "nhp/forces/analytic/sampled.py",
        "nhp/forces/auto/gap.py",
      ],
      refs: ["docs/algorithms.md", "docs/gap_1d_solver.md"],
      casePath: "demo/basics/07_double_gap_h2.ipynb",
      test: "tests/test_double_gap.py",
      quiz: {
        q: "双侧对称限位出现偶次反力，首先检查什么？",
        options: ["是否一定发生了失稳", "位移是否仍满足半波反对称", "是否忘了乘负刚度"],
        answer: 1,
        why: "消去偶次项需要轨道和力律同时满足相应对称性，平均位移偏置就能破坏它。",
      },
    },
    {
      id: "c04",
      title: "转子径向碰摩的方向导数",
      question: "接触刚度是一个标量，为什么径向碰摩的局部雅可比会不对称？",
      intuition:
        "半径决定穿透，当前位置的方向决定接触法向，摩擦项再把法向旋转九十度。即使穿透深度不变，转动法向也会改变力。",
      math: "r=\\|x\\|,\\quad C=I+\\mu\\begin{bmatrix}0&-1\\\\1&0\\end{bmatrix},\\quad f=k\\frac{[r-g]_+}{r}Cx",
      derive: [
        "在 $r>g\\ge0$ 的规则接触内写 $a=1-g/r$。由 $\\delta r=x^\\mathsf T\\delta x/r$ 得 $\\nabla a=gx/r^3$。",
        "对乘积求导得 $D_xf=k[aC+(Cx)(\\nabla a)^\\mathsf T]$。第一项描述方向旋转，第二项是由穿透变化生成的秩一修正。只用径向弹簧会漏掉第一项。",
        "Rub 使用参数名 miu，也就是这里的 $\\mu$。比较解析和自动微分时，分别扰动径向、周向与 miu，保持活动样本不变。半径为零的实现用安全分母避免除零。",
      ],
      example:
        "同步碰摩例可先做局部单测。以 $x=(3,4)$、$g=4$、$k=10$、$\\mu=0.2$ 得 $r=5$，径向力 10，旋转分量 2，合力 $(4.4,9.2)$。把 miu 调为零，合力应回到 $(6,8)$。",
      limit:
        "方向符号由固定旋转矩阵与 miu 决定。模型没有依据相对滑速反转符号，也没有保留粘着偏置。穿越 $r=g$ 时经典切线不唯一。",
      cost: "每样本只需二维向量运算，整周为 $O(M)$。将所有导数列投影到跨阶稠密矩阵后，成本升至 $O(MH^2)$。",
      sources: ["nhp/forces/rub.py", "nhp/forces/analytic/sampled.py"],
      refs: ["docs/algorithms.md", "docs/derivatives.md"],
      casePath: "demo/basics/13_rub_2d.ipynb",
      test: "tests/test_sampled_force_derivatives.py",
      quiz: {
        q: "沿圆周做极小位移，半径一阶不变，接触力如何变化？",
        options: ["一定不变", "只改变法向力的大小", "方向仍可改变，切线含有旋转项"],
        answer: 2,
        why: "此时梯度项与扰动方向正交，但 $kaC\\,\\delta x$ 仍然存在。",
      },
    },
    {
      id: "c05",
      title: "把接触事件夹在两点之间",
      question: "离散样点都在间隙内，怎样判别两个样点中间是否漏掉一次接触？",
      intuition:
        "连续位移是一条有限阶三角多项式，因而有可计算的曲率上界。若端点离零足够远，中间不可能突然越过零。其余区间则需要增加信息。",
      math: "p=x-g,\\quad M_2=\\sum_{h=1}^H h^2\\sqrt{a_h^2+b_h^2},\\quad \\|p-\\ell\\|_\\infty\\le M_2\\Delta^2/8",
      derive: [
        "用端点连线 $\\ell$ 插值穿透 $p$。插值余项含 $(\\theta-a)(\\theta-b)/2$，在区间中点达到绝对上界。两端同号且最小绝对值大于误差界和舍入余量时，整段同号。",
        "若割线斜率绝对值超过 $M_2\\Delta/2$ 并留足舍入余量，整段单调。异号时用 SciPy 的 brentq 在原三角级数上找根，保留根的穿越方向。",
        "find_crossings 对双精度高阶轨迹先尝试 FFT 括区及局部细分。无法判定时令 $z=e^{i\\theta}$，对导数多项式用 numpy.roots，取根的相角补充分割点。零点两侧同号时只分段，不切换状态。",
      ],
      example:
        "用间隙积分实验做反例。取 $p=\\cos(\\theta-\\pi/8)-0.99$，8 个等距点都小于零，最大样值约 −0.0661。两个根在 $\\pi/8\\pm\\arccos(0.99)$，闭合宽度约 0.2831 rad。加密前先用 $M_2=1$ 计算首段误差界约 0.0771，恰好不能排除穿越。",
      limit:
        "求驻点时近重根可能分裂。多分割一段不一定增加一次触碰。把跨过相位零点的首尾闭合段合并，再统计一周期的接触次数。",
      cost: "单次 $M$ 点 FFT 约为 $O(M\\log M)$。阶数至少为 12 且类型为 float64 时才试快速括区。回退的稠密多项式求根通常为 $O(H^3)$。",
      sources: ["nhp/forces/events.py"],
      refs: ["docs/algorithms.md", "docs/contact_replay.md"],
      casePath: "docs/methods/01_gap_integration.ipynb",
      test: "tests/test_event_brackets.py",
      quiz: {
        q: "端点同为负，最小绝对值 0.05，插值误差上界 0.08，能作何结论？",
        options: ["区间必为负", "已有两个穿越根", "仍需补充分割或搜索驻点"],
        answer: 2,
        why: "误差界大于离零的距离，只表示现有信息不足，无法推出一定有根。",
      },
    },
    {
      id: "c06",
      title: "区间矩与移动端点",
      question: "力在闭合边界恰好为零，为什么二阶导数仍可能在擦边处急剧增长？",
      intuition:
        "把一段闭合相位看成会移动的积分域。反力恰好在边缘消失，但增量刚度在边缘仍可为有限值。对它再求一次导数就会感受到边缘移动。",
      math: "W_{ab}=\\operatorname{diag}(w)\\int_a^b B^\\mathsf T B\\,d\\theta,\\quad F=kW_{ab}(X-ge_0),\\quad F_X=kW_{ab}",
      derive: [
        "取正刚度单侧限位。实基 $B=[1,0,\\cos\\theta,\\sin\\theta,\\ldots]$，权重依次为 $1/(2\\pi),0,1/\\pi,1/\\pi,\\ldots$。积化和差把每个矩阵元化为和频与差频的区间矩。",
        "对 $F$ 用 Leibniz 法则。端点满足 $BX-g=0$，边界项消失。多个接触弧的 $W$ 可以直接相加，前提是同一条规则轨道。",
        "对 $F_X$ 再沿 $v$ 求导。由根方程得 $\\delta a=-(B(a)v-\\delta g)/x'(a)$，右端类似。上端点项取正号、下端点取负号，分别乘该端的加权基外积。",
      ],
      example:
        "取 $x=d+\\cos\\theta$、$g=0$、$k=1$。在 $|d|<1$ 时，平均力对 $d$ 的导数为 $\\arccos(-d)/\\pi$，再求导得 $1/(\\pi\\sqrt{1-d^2})$。在 $d=0$ 验算 0.5 和 $1/\\pi$。用事件导数实验对照固定采样活动集的零曲率。",
      limit:
        "当 $x'=0$ 出现擦边，隐函数求导条件失效。不要把跳过退化端点后得到的有限结果解释成唯一的二阶导数。",
      cost: "$K$ 个活动区间显式累加矩阵为 $O(KH^2)$。每个规则端点对切线变化只贡献一个秩一项，适合先与指定方向收缩。",
      sources: [
        "nhp/forces/analytic/fourier.py",
        "nhp/forces/analytic/gap.py",
        "nhp/forces/auto/gap.py",
      ],
      refs: ["docs/derivatives.md", "docs/algorithms.md"],
      casePath: "docs/methods/07_event_derivatives.ipynb",
      test: "tests/test_analytic_derivatives.py",
      quiz: {
        q: "对正刚度单侧限位求一阶位移切线，哪个量使移动边界项消掉？",
        options: ["端点穿透量为零", "端点速度为零", "积分窗长度恒定"],
        answer: 0,
        why: "乘在端点速度上的被积函数含穿透量。二阶求导时该因子已经被基函数替代。",
      },
    },
    {
      id: "c07",
      title: "单谐波的极短圆弧",
      question: "位移峰值仅比间隙高一个浮点间隔时，如何保留极小的平均反力？",
      intuition:
        "把相位原点移到位移峰值。决定积分精度的是露出间隙的那一小段圆弧高度，直接相减两个几乎相等的大数会把它抹掉。",
      math: "\\delta=A-(g-d)>0,\\quad \\alpha=2\\arcsin\\sqrt{\\delta/(2A)},\\quad \\bar f=\\frac{kA}{\\pi}(\\sin\\alpha-\\alpha\\cos\\alpha)",
      derive: [
        "取 $x=d+A\\cos\\theta$、$0\\le g-d<A$、$k>0$。在 $[-\\alpha,\\alpha]$ 内积分穿透，得到上式。余弦基波为 $kA(\\alpha-\\sin\\alpha\\cos\\alpha)/\\pi$。",
        "小角度时两式括号内分别趋于 $\\alpha^3/3$ 和 $2\\alpha^3/3$。cap_factors 对平方角做 Horner 求值，避免直接相减两个一阶小量。",
        "若 $A=\\sqrt{a^2+b^2}$ 与 $|d-g|$ 极接近，geometry 先用二进制浮点数对应的精确分数计算 $a^2+b^2-(d-g)^2$，再除以两者之和。接触占大半周期时改算短暂开离并从全周期扣除。",
      ],
      example:
        "用单谐波回归的极限思路，在 demo/gap_short_arc.py 中固定 $A=k=1$、$d=0$、$g=1-2^{-53}$。得到 $\\alpha\\approx2^{-26}$，余弦基波约 $7.021327\\times10^{-25}$。将结果除以 $\\alpha^3$ 应接近 $2/(3\\pi)$。",
      limit:
        "精确分数只能保存传入的浮点数。若输入时已经把间隙舍入成 1，无法从这条轨迹恢复非零高度。临界极限也不能替代接触刚度的物理标定。",
      cost: "单谐波只有常数个系数与端点。精确分数有额外开销，仅在半径与距离接近时启用。",
      sources: ["nhp/forces/gap_first.py", "nhp/forces/analytic/gap.py", "nhp/forces/auto/gap.py"],
      refs: ["docs/short_arc.md", "docs/algorithms.md"],
      casePath: "demo/gap_short_arc.py",
      test: "tests/test_gap_first_harmonic.py",
      quiz: {
        q: "擦边附近，穿透高度缩小到原值四分之一，平均力约变为原来的几分之几？",
        options: ["四分之一", "八分之一", "二分之一"],
        answer: 1,
        why: "穿透高度为 $\\delta$，接触宽度为 $O(\\sqrt\\delta)$。平均力的主项正比于 $\\delta^{3/2}$。",
      },
    },
    {
      id: "c08",
      title: "多谐波的局部相位缩放",
      question: "给同一条余弦轨迹补几个零系数，为什么反力计算也需要单独测试？",
      intuition:
        "补零不会改变物理轨迹，却会让程序从单谐波闭式公式切到多阶算法。若极小脉冲的高度与均值舍入误差同量级，常规积分可能丢失信号。",
      math: "p(\\theta_*+t)=p_*+\\sum_{h=1}^H\\left[a_h^*(\\cos ht-1)+b_h^*(\\sin ht-ht)\\right]",
      derive: [
        "以短接触为例，在规则极大值 $\\theta_*$ 处旋转各阶 Fourier 系数。因 $\\sum h b_h^*=0$，可在计算前消去线性项。用 $-2\\sin^2(ht/2)$ 求余弦增量，正弦余项在小量区展开。",
        "令 $\\kappa=\\sum h^2a_h^*>0$，将位相差写为 $t=z\\sqrt{2p_*/\\kappa}$。对缩放后的穿透除以 $p_*$，两侧零点落在接近 ±1 的尺度上，用 Brent 法分别求根。",
        "在局部弧内做 Gauss 求积。解析导数保留边界基函数，自动微分从精确的前向数值重新引入系数扰动。补零测试应同时比较力、切线及切线的方向导数。",
      ],
      example:
        "沿用极短弧示例，$g=1-2^{-53}$、$x=\\cos\\theta+\\varepsilon\\cos2\\theta$。H4 下取 $\\varepsilon=-2^{-54},0,2^{-54}$，文档的高精度基波依次为 2.482414、7.021327、12.899002，单位均为 $10^{-25}$。微小二次项改变了穿透峰高，不能一概删掉。",
      limit:
        "short_arc 只接受能辨识单个短脉冲或短开离的轨迹。高阶振幅加权和 $\\sum_{h\\ge2}h^2A_h\\le A_1/4$ 只是筛选条件之一。多窗口和不确定情形回到普通事件算法。",
      cost: "若弧内有 $Q$ 个求积点，重构和一次方向作用为 $O(QH)$，显式矩阵为 $O(QH^2)$，另计极值定位和高精度计算。",
      sources: ["nhp/forces/gap_arc.py", "nhp/forces/analytic/gap.py", "nhp/forces/auto/gap.py"],
      refs: ["docs/short_arc.md"],
      casePath: "demo/gap_short_arc.py",
      test: "tests/test_gap_short_arc.py",
      quiz: {
        q: "多阶轨迹在极值处为什么可以减去所有正弦项的一次部分？",
        options: ["每一个正弦系数均为零", "短弧没有奇函数分量", "各阶的一次部分相加等于该处的一阶导数"],
        answer: 2,
        why: "驻点只要求一阶导数之和为零。单个谐波可以有非零斜率，三次以上的正弦余项仍需保留。",
      },
    },
    {
      id: "c09",
      title: "区间卷积与矩阵自由切线",
      question: "谐波阶数达到数百时，怎样避免为每个接触点保存一块稠密雅可比？",
      intuition:
        "线性化后，接触区间在本次方向作用中固定。时域把增量乘一个开关函数，频域就变成与该开关精确 Fourier 矩的卷积。",
      math: "y_j=k\\sum_{r=-H}^{H}v_r m_{j-r},\\quad m_s=\\frac{1}{2\\pi}\\int_a^b e^{-is\\theta}\\,d\\theta,\\quad |j|\\le H",
      derive: [
        "把余弦和正弦幅值变为正频复系数 $(a_h-i b_h)/2$，负频取共轭，直流保持原值。因 $|j-r|\\le 2H$，开关只需存储从 $-2H$ 到 $2H$ 的矩。",
        "IntervalAction 用区间中点相位和 sinc 因子计算矩，调用 scipy.fft.next_fast_len 选择不少于 $4H+1$ 的长度。卷积输出只取中带，回卷不会污染目标频率。",
        "GapAction 对每个通道冻结本轮活动区间。普通多窗情形可把同侧频谱相加再作用于方向。双侧限位的位移切线将两个贡献相加，更新轨迹后要重新判断活动集。",
      ],
      example:
        "用刚性限位的 Krylov 例核验算子。令 $H=3$、$k=2$、闭合半周 $[-\\pi/2,\\pi/2]$、方向为常数 1。此时 $m_0=1/2$、$m_1=1/\\pi$，输出直流为 1，实余弦基波为 $4/\\pi$。可用显式区间矩逐项比对。",
      limit:
        "这里的 FFT 加速的是已知区间矩的离散卷积，根定位误差仍由事件算法决定。极短弧与单谐波另有专门路径，不能只靠扩大卷积长度补救。",
      cost: "固定区间核后，普通路径的每次作用从 $O(H^2)$ 降到 $O(H\\log H)$，每通道频谱存储为 $O(H)$。总求解代价还受 Krylov 迭代次数影响。",
      sources: [
        "nhp/forces/analytic/gap_action.py",
        "nhp/forces/analytic/fourier.py",
        "nhp/forces/analytic/gap.py",
      ],
      refs: ["docs/contact_krylov.md", "docs/short_arc.md"],
      casePath: "docs/methods/13_contact_krylov.ipynb",
      test: "tests/test_gap_krylov.py",
      quiz: {
        q: "若保留 H=5，卷积核最远所需的频率差是多少？",
        options: ["10", "5", "15"],
        answer: 0,
        why: "输出最高正阶与输入最低负阶的差为 $5-(-5)=10$。",
      },
    },
    {
      id: "c10",
      title: "单切向摩擦的周期记忆",
      question: "给定位移和法向力，为什么第一采样点的切力不能随手设成零？",
      intuition:
        "Jenkins 元件由弹簧与滑块串联。弹簧存储可恢复变形，滑块记录过去的不可逆位移。周期稳态要求这份记忆经过最后一个采样点再回到第一个时仍然一致。",
      math: "E_i=k_x(x_i-x_0),\\quad R_i=\\mu N_i,\\quad c_i=\\Pi_{[-R_i-E_i,R_i-E_i]}(c_{i-1}),\\quad T_i=E_i+c_i",
      derive: [
        "Friction 的局部顺序为切向、法向。耦合法向力为 $N_i=[n_0+k_y y_i]_+$。若指定 a0，则改用 $[n_0+a_0\\sin(\\theta_i+\\phi)]_+$。前者返回切力和相对静态预载的法向增量，后者只返回切力。",
        "标量区间投影是单调的限幅映射。把首区间的左右端分别沿时间顺序投影，末端区间给出周期不动点集合。区间未缩成一点时，Friction 选中点作代表。",
        "再走一圈，保留限制偏置的历史样本下标。固定这些下标时，可通过 $k_x(x_i-x_r)\\pm\\mu N_r$ 对位移和参数求导。若两个参考端点不同，对两项求平均。",
      ],
      example:
        "取摩擦教程的简化三点历史，令 $R_i=1$、$E=(0,0.5,0)$。全粘可行偏置为 $[-1,0.5]$，程序选 −0.25，切力为 −0.25、0.25、−0.25。再将中间法向力降到零，两个端点合一，重接时原有偏置不再自由。",
      limit:
        "全粘的中点选择是一种静态记忆约定。切换点附近样本下标可能突变，固定分支的导数需要与单侧扰动对照。离散闭合也不能排除漏掉短滑移。",
      cost: "一次区间传播和一次重放均为 $O(M)$。解析导数可重用索引，形成全部 $p$ 列样本切线需要约 $O(Mp)$ 空间。",
      sources: ["nhp/forces/friction.py", "nhp/forces/analytic/sampled_friction.py"],
      refs: ["docs/warp_contact.md", "docs/derivatives.md"],
      casePath: "demo/tutorials/03_friction.ipynb",
      test: "tests/test_sampled_friction_derivatives.py",
      quiz: {
        q: "三点手算中为什么 −0.25 和 0 都能产生周期切力？",
        options: ["二者都在全粘可行区间内", "二者都会令法向力为零", "二者总给出相同切力均值"],
        answer: 0,
        why: "只要所有样点都满足限幅条件，任一可行常偏置都能重放一周。中点规则从中选取一个代表。",
      },
    },
    {
      id: "c11",
      title: "用单调段找粘滑与分离",
      question: "变法向载荷下，为什么切向位移还没到极值，滑块就可能开始滑动？",
      intuition:
        "提供摩擦能力的边界本身也在移动。位移缓慢变化时，快速卸载仍可能使现有切力超过收缩后的限值。跟踪两条偏置边界就能同时处理这两种变化。",
      math: "b_\\pm(\\theta)=-E(\\theta)\\pm\\mu N(\\theta),\\qquad b_-\\le c\\le b_+",
      derive: [
        "先找到 $N>0$ 的所有闭合窗口。跨过零相位的闭合段要拼接。重接时 $N=0$，两条边界合并到 $c=-E$，于是 $T=0$。",
        "用 $b_\\pm'=0$ 的变号点将区间切成单调段。粘着时保留 $c$，首次边界追上它时解 $b_\\pm=c$，滑移时沿边界推进，边界反向后可恢复粘着。",
        '令 Friction 的 integration 为 "event"，在粘着段对 $E+c$ 积分，滑移段积分 $\\pm\\mu N$。可用独立的 scipy.integrate.quad_vec 逐段核对。state_durations 还给出耦合接触状态的相位长度和梯度。',
      ],
      example:
        "取摩擦事件实验的恒载特例，令 $k_x=1$、$\\mu N=1$、$x=2\\cos\\theta$。正峰后 $T=2\\cos\\theta-1$，到 $\\pi/2$ 达到 −1，随后滑移到 $\\pi$。后半周反号。积分 $\\oint T\\,dx$ 得 4，等于两段滑移中各 2 个单位的耗散。",
      limit:
        "释放相位与开离相位含义不同。前者可发生在正压力下，后者清除切力。退化极值、同时切换或一对事件的生成会改变区间结构。",
      cost: "显式区间矩按段通常需要 $O(KH^2)$ 算术量，另有根定位。耦合法切向可用 prepare 的 matrix_free 选项只给出 product，按需核对方向作用。",
      sources: [
        "nhp/forces/friction.py",
        "nhp/forces/analytic/friction.py",
        "nhp/forces/auto/friction.py",
        "nhp/forces/events.py",
      ],
      refs: ["docs/algorithms.md", "docs/contact_krylov.md"],
      casePath: "docs/methods/05_friction_events.ipynb",
      test: "tests/test_friction_events.py",
      quiz: {
        q: "在 $N>0$ 时，切向位移不动能否触发滑移？",
        options: [
          "不能，滑移只看位移极值",
          "能，法向卸载可能使摩擦限值穿过原切力",
          "能，但必须同时开离",
        ],
        answer: 1,
        why: "原有弹簧储能可在摩擦限值收缩时释放。越过边界后滑块调整，切力随降低的限值变化。",
      },
    },
    {
      id: "c12",
      title: "给数值事件根补上导数",
      question: "根由 SciPy 找到，PyTorch 怎么知道事件时刻随预载移动？",
      intuition:
        "求根器交出数值相位时，梯度图通常已断开。可以保留这个准确值，再用事件方程本身把局部导数接回去。由此也能明确何时不存在光滑导数。",
      math: "G(\\tau,y)=0,\\quad \\tau_y=-G_y/G_\\tau,\\quad D_v\\tau_y=-\\frac{D_v G_y+\\tau_yD_v G_\\tau}{G_\\tau}",
      derive: [
        "在固定事件顺序和简单根条件下，对隐式方程微分。若事件目标是前一段保存的偏置 $c(y)$，$G_y$ 中还要扣除这份历史对参数的偏导。",
        "auto.friction 的 _implicit_phase 用 $G-\\operatorname{stopgrad}(G)$ 形成前向值为零的修正。除以非零斜率后从根上减去该项，重复两次，使一、二阶微分都能感知端点变化。",
        "手推路径将端点与偏置导数分别缓存。AutoAFT 用 torch.autograd.grad 对单位输出方向分块反传。比较时用同一轨迹，核对力、$Jv$ 和 $D_vJ$，改变参数后重新建立投影。",
      ],
      example:
        "对接触灵敏度示例先单测 $G=\\cos\\tau-p$ 在上半周的根。$p=0.5$ 时 $\\tau=\\pi/3$，一阶导数约 −1.1547，二阶约 −0.7698。用两个步长差分，再令 $p$ 靠近 1，观察误差与根斜率之间的关系。",
      limit:
        "退化根处解析摩擦路径可能对一阶采用固定相位约定，并拒绝未定义的二阶导数。两个后端若共用错误的分段，同样可能给出一致结果，故还需事件时刻的独立核验。",
      cost: "AutoAFT 一组最多处理 16 个输出方向，可控制反传临时内存。手推方法减少重复求根，若要全部二阶张量，存储仍随变量数快速增长。",
      sources: [
        "nhp/forces/auto/friction.py",
        "nhp/forces/analytic/friction.py",
        "nhp/forces/auto/projection.py",
        "nhp/forces/analytic/projection.py",
      ],
      refs: ["docs/derivatives.md", "docs/reuse_and_checks.md"],
      casePath: "demo/contact_sensitivity.py",
      test: "tests/test_event_reuse.py",
      quiz: {
        q: "若把外部求得的事件相位直接当作常数，哪一项最容易丢失？",
        options: ["力律显含的刚度项", "已给定的位移均值", "前一切换相位对后续粘着偏置的影响"],
        answer: 2,
        why: "偏置含 $E(\\tau(y),y)$，链式法则中有 $E_\\tau\\tau_y$。固定相位会漏掉这一项，即使力本身连续。",
      },
    },
    {
      id: "c13",
      title: "匀速漂移叠加周期运动",
      question: "轴持续转动、相对位移逐圈增长，还能对切力做谐波平衡吗？",
      intuition:
        "滑块可以吸收每圈的净位移，弹簧力却能够周期重复。把匀速部分保留为真实的斜坡，可避免强行拼接位移末端而产生虚假的反向滑移。",
      math: "y(\\theta)=B(\\theta)q+d\\theta,\\quad d=v/\\omega,\\quad T_b=\\Pi_{[-L,L]}\\!\\left(T_a+k(y_b-y_a)\\right)",
      derive: [
        "drifting_slider 在恒定摩擦限 $L$ 下求 $B'q+d=0$ 的变号点。每个单调段只需检查终点试算力，越界时再用 Brent 反求首个饱和时刻。",
        "一周力映射由平移和截断组成。正漂移从正饱和端推进得到周期初值，负向同理。零漂移时取两端推进结果的中点。",
        "粘着段用区间矩投影周期部分，_ramp 单独积分 $\\theta-a$，其未归一化零阶积分为 $(b-a)^2/2$。滑移段的限值是常数。切力连续使相邻段的移动端点贡献相消。",
      ],
      example:
        "高能碰摩的回归特例用 $q=[0,0,1,2]$、$d=4$、$k=100$、$L=240$。因 $y'\\ge4-\\sqrt5>0$，周期切力恒为 240，交流项及固定漂移下对 $q$ 的切线均为零。把 $d$ 降到 1 再检查换向段。",
      limit:
        "函数给出固定漂移下的切线。若固定线速度做频率延拓，还要计入 $\\partial d/\\partial\\omega=-v/\\omega^2$。这里没有时变法向限值。",
      cost: "若有 $K$ 个单调段，稠密投影约需 $O(KH^2)$，另计转向寻根。全程单向饱和的力谱有解析基准，可用作快速自检。",
      sources: ["nhp/forces/drift.py", "nhp/forces/analytic/fourier.py", "nhp/forces/events.py"],
      refs: ["papers/2019_high_energy_rubbing/README.md", "docs/petrov.md", "docs/algorithms.md"],
      casePath: "papers/2019_high_energy_rubbing/run.py",
      test: "tests/test_drifting_and_transient.py",
      quiz: {
        q: "每圈的相对位移增加 $2\\pi d$，哪个量仍可周期重复？",
        options: ["切向弹簧力", "绝对相对位移", "滑块累计行程"],
        answer: 0,
        why: "滑块可承担净漂移，弹性变形在下一圈重复。周期条件施加于力的状态。",
      },
    },
    {
      id: "c14",
      title: "微凸体的隐式时域更新",
      question: "切向刚度随时间变化，直接把上一时刻的切力加上新弹性增量会错在哪里？",
      intuition:
        "同一弹性变形在不同刚度下对应不同力。先把旧力还原成变形，再用新刚度预测受力，才会保留刚度变化的贡献。正则化滑移提供一个可逐步求解的瞬态模型。",
      math: "t^*=k_i(f_{i-1}/k_{i-1}+\\Delta u),\\quad (\\|t^*\\|-Ls)\\cos(\\pi s/2)=\\frac{k_i\\Delta t}{c}\\sin(\\pi s/2)",
      derive: [
        "asperity_force 采用步末法向载荷和刚度。若 $L=\\mu N\\le0$，当前力直接清零。其余时刻沿预测方向对力幅求一个标量根 $s=\\|f_i\\|/L$。",
        "正则化滑速为 $\\tan(\\pi s/2)/c$。把隐式方程两边乘余弦，消去靠近饱和端的极点。正预测幅值下，残差在 0 为正，在 1 为负，可用 brentq 求解。",
        "把求得的 $Ls$ 乘回单位方向。在平面且提供 orientation 时还会按预测方向调整限值。用 $u_i-f_i/k_i$ 还原滑块位置，与正切滑速作独立比较。",
      ],
      example:
        "结合时域摩擦微凸体例做一步反算。取旧力 0、$\\Delta u=2$、$k_i=1$、$L=2$、$\\Delta t/c=1$，有 $\\|t^*\\|=2$，代入 $s=1/2$ 两边相等，故当前力为 1。下一步让法向力归零，检查记忆复位。",
      limit:
        "零初始剪力、给定位移、步末隐式离散是本例假设。单圈结果可能仍含瞬态。减小时间步时需同时看滑移功和峰值，不能将有限正则化参数下的结果当作理想库仑约束。",
      cost: "时间步依赖前一步的记忆，$M$ 个样点平均每步 $r$ 次标量残差评估，工作量约为 $O(Mr)$。互相独立的轨迹可并行。",
      sources: ["nhp/forces/transient.py"],
      refs: ["papers/2003_time_domain_friction/README.md", "docs/petrov.md", "docs/implementations.md"],
      casePath: "papers/2003_time_domain_friction/run.py",
      test: "tests/test_drifting_and_transient.py",
      quiz: {
        q: "原位移不变，若刚度翻倍且暂时忽略滑移，预测力会如何变化？",
        options: ["保持不变", "翻倍", "减半"],
        answer: 1,
        why: "旧力除以旧刚度给出弹性变形。变形不变时乘新刚度，预测力也翻倍。",
      },
    },
    {
      id: "c15",
      title: "双切向摩擦圆与周期闭合",
      question: "同时有径向和轴向切力时，能把一个摩擦接头拆成两个独立滑块吗？",
      intuition:
        "同一法向载荷只提供一个总摩擦预算。两个切向共同消耗它，一个方向的运动足以改变另一个方向可承担的力。记忆由一个标量变为平面内的偏置向量。",
      math: "s_i=E_i+c_{i-1},\\quad T_i=\\Pi_{\\|t\\|\\le R_i}(s_i),\\quad c_i=T_i-E_i,\\quad c_M=c_0",
      derive: [
        "jenkins.project 输入形状为点数、3、$2H+1$，三行依次为法向和两个切向，已乘刚度、未乘面积，直流没有正弦占位。试算法向力加预载，开离时圆盘半径为零。 project 返回的是法向增量，扣去预载只改直流。",
        "恒偏置存在的条件是所有以 $-E_i$ 为圆心、$R_i$ 为半径的圆盘有公共交集。程序仅采样交流切力，把试算直流投影到可行交集，保留最接近该目标的均值。必要时加入违反最大的圆盘并检查圆周交点。",
        "若两个圆盘分离，_pair_seed 尝试用两圆最近点给出相互切换的偏置。只有中间全部圆盘都容纳对应偏置才采用候选，随后仍用 _periodic 重放全周期。",
        "弱收缩时有限差分两个偏置方向，利用 $(I-D\\Phi)^+(\\Phi(c)-c)$ 修正初值。重放后缺陷没有降至原值的 90% 以下就用普通周期推进，预算用尽抛出 ClosureError。",
      ],
      example:
        "单位摩擦限下 $(1,1)$ N 返回 $(1,1)/\\sqrt2$ N。再读闭合测试，32 点、$E=((1+6\\times10^{-5})\\cos\\theta,5\\times10^{-4})$ N。两峰各滑一次，横向切力应为零。改变恒定横向偏置不应改变周期力。",
      limit:
        "两个圆盘互相分离足以排除全粘，反过来所有圆盘两两相交未必有公共点。离散历史闭合只验证这层局部状态，结构平衡另行计算。",
      cost: "每圈每点 $O(M)$，$K$ 次迭代约 $O(KM)$，活动圆盘交集搜索另计。返回法可在小力尺度下归一化，最终缺陷换回力单位。",
      sources: ["nhp/forces/jenkins.py"],
      refs: ["docs/jenkins_closure.md", "docs/shroud_patches.md"],
      casePath: "research/blade_contact/study.py",
      test: "tests/test_jenkins_closure.py",
      quiz: {
        q: "单位圆盘上把 $(1,1)$ 逐分量裁剪到 ±1，会有什么问题？",
        options: ["被错误地裁到零", "合力仍为 $\\sqrt2$，超过摩擦限", "两个切向交换了顺序"],
        answer: 1,
        why: "两个方向独立裁剪隐含的是正方形可行域，角点落在圆盘外。",
      },
    },
    {
      id: "c16",
      title: "沿直线弦精确推进滑移",
      question: "已知两个相位处的试算切力，仅投影终点会错过什么？",
      intuition:
        "滑移一旦开始，切力沿圆周旋转。只把终点径向压回圆盘丢失了这段方向演化。若区间内的弹性试力和摩擦半径可按直线插值，滑动角能够直接积分。",
      math: "\\tan\\frac{\\phi_1}{2}=\\tan\\frac{\\phi_*}{2}\\exp\\!\\left(-\\|\\Delta E\\|\\int_{s_*}^1\\frac{ds}{R(s)}\\right)",
      derive: [
        "将一小段写成 $E(s)=E_0+s\\Delta E$、$R(s)=R_0+s(R_1-R_0)$。从粘着试力 $T_0+s\\Delta E$ 出发，与圆周求交，选择向外越界的根 $s_*$。",
        "以弦方向为极轴，投影切向增量到圆周切向，得 $d\\phi/ds=-\\|\\Delta E\\|\\sin\\phi/R(s)$。分离变量可得半角公式。半径线性变化时，积分用对数差求值。",
        "_slide 用 log1p 处理近等半径，按与弦的夹角选择数值稳定的半角分量。cycle 还要连接最后一点与第一点，开弧首点用零半径重置。",
      ],
      example:
        "对照叶片接触弦积分测试。取 $R_0=R_1=1$、$T_0=(0,1)$、$\\Delta E=(1,0)$。从起点即进入滑移，末角为 $2\\arctan(e^{-1})$，约 40.4°。只投影终点会给 45°。用独立笛卡尔方程积分检查末端力。",
      limit:
        "直弦精确性只对应所设插值。若中途存在未取样的反向运动，弦不会记住它。method 为 chord 时，局部解析返回切线不直接适用。",
      cost: "同样为每圈 $O(M)$，滑动区间增加二次根、对数与指数计算。与离散返回对比应固定点数，再单独加密相位。",
      sources: ["nhp/forces/chord.py", "nhp/forces/jenkins.py"],
      refs: ["docs/jenkins_reference.md", "docs/shroud_patches.md"],
      casePath: "research/blade_contact/study.py",
      test: "tests/test_contact_chord.py",
      quiz: {
        q: "对固定两端点，若真实路径中间折返一次，增加弦内公式的精度能否保证恢复这次折返？",
        options: ["能，求根已精确", "能，因为半径恒定", "不能，需要补充路径信息"],
        answer: 2,
        why: "两条不同中间路径可以有完全相同的端点，线性插值无法区分它们。",
      },
    },
    {
      id: "c17",
      title: "批量定位法向开闭弧",
      question: "上千个接触点只有一条闭合弧时，怎样少算驻点而不跳过第二条弧？",
      intuition:
        "若一阶谐波不仅振幅占优，连零点附近的斜率也压过所有高阶扰动，就能提前证明每个半周只有一次穿越。这个证明决定哪些接头可以批量求两根。",
      math: "N=P+A\\cos(\\theta-\\phi)+r,\\quad C=|P|+\\|r\\|_\\infty+t,\\quad \\sqrt{A^2-C^2}>\\|r'\\|_\\infty+t",
      derive: [
        "取高阶幅值和与按阶次加权的幅值和，分别作余项和余项斜率的上界。若 $C<A$，主峰与主谷必异号。$t$ 包含缩放后的容差和舍入余量。",
        "在近零区域，一阶项的导数绝对值至少为 $\\sqrt{A^2-C^2}$。满足上式时每个半周的穿越方向一致，因此每个半周仅有一个简单根。",
        "single_windows 以单谐波根为初值，批量做限步 Newton 修正，再核验根残差、斜率方向和周期切口。未被接受的行交给完整事件搜索。重接弧上法向力用区间矩，切向力按各弧的局部网格推进。 在 project_and_tangent 中用 fast_windows=True 试验这条路径。",
      ],
      example:
        "令 $N=\\cos\\theta+0.03\\sin2\\theta=\\cos\\theta(1+0.06\\sin\\theta)$。第二因子恒正。测试中的闭合窗口为 $[3\\pi/2,5\\pi/2]$，长度 $\\pi$。符号反转后变为 $[\\pi/2,3\\pi/2]$，两者开离占比均为 0.5。",
      limit:
        "该批量判据只用于候选阶次 $2\\le H<64$。近擦边、多窗口、靠近周期切口的根都可能被拒绝。未进入快路径的行仍可能只有一条闭合弧。",
      cost: "对 $p$ 个点，数次批量评估共约 $O(pH)$，暂存一批点的三角函数。未通过筛选的点还要付出通用定位代价。",
      sources: [
        "nhp/forces/jenkins_windows.py",
        "nhp/forces/jenkins_tangent.py",
        "nhp/forces/events.py",
        "nhp/forces/jenkins.py",
      ],
      refs: ["docs/jenkins_tangent.md", "docs/jenkins_open.md"],
      casePath: "research/cuda_fem/warp_distributed_scale.py",
      test: "tests/test_jenkins_windows.py",
      quiz: {
        q: "若二次谐波较大，斜率优势判据没有通过，该怎么办？",
        options: ["沿用普通事件算法逐点判定", "直接判为两个闭合弧", "强制删掉二次谐波"],
        answer: 0,
        why: "判据是充分条件，未通过只说明无法用它证明单弧。",
      },
    },
    {
      id: "c18",
      title: "离散返回映射的整块切线",
      question: "怎样让一个点的全部谐波扰动共用同一条摩擦历史？",
      intuition:
        "先算准一个周期的力，再沿选定的粘滑序列传播微扰。每一步的二维返回只需要一个局部线性算子。额外保留两列，就能处理未知初始切力的变化。",
      math: "\\delta T_j=A_j(\\delta T_{j-1}+\\delta E_j-\\delta E_{j-1})+u_j\\delta R_j,\\quad A_j=\\frac{R_j}{\\|s_j\\|}(I-u_ju_j^\\mathsf T)",
      derive: [
        "上式写滑移步，$s_j$ 是试力，$u_j=s_j/\\|s_j\\|$。沿半径的试力变化被限幅消掉，切向扰动按 $R_j/\\|s_j\\|$ 缩放。粘着步改用 $A_j=I$ 且不加半径项。",
        "周期滑移时给输入的 $3w$ 列附加两个单位方向，其中 $w=2H+1$。走完一周得到 $\\delta T_M=B\\delta q+Q\\delta T_0$，解 $(I-Q)C=B$ 再把 $C$ 回代到每个样本。",
        "开弧端点力恒零，内部网格会随法向事件移动，需同时微分采样位置、投影基和积分宽度。全粘且均值落在活动圆盘边界时，还要微分选取均值的几何约束。 在多阶闭合弧内，程序精确投影粘着基准，再用梯形法积分剩余项。",
      ],
      example:
        "在分布式接触例中先抽一滑移步。$s=(3,4)$、$R=2$，单位径向扰动给零，单位周向扰动模为 0.4。将周期切线与相同轨迹选择下的中心差分对比。若只改变预载，用法向直流输入列并在法向直流输出减 1。",
      limit:
        "切换相等、擦边及 $I-Q$ 病态都可能触发 TangentError。显式指定 fallback 时用力单位的中心差分，所得结果仍需报告步长与分支。它不能证明经典导数存在。",
      cost: "局部传播随样本数 $M$ 和列数 $3w+2$ 线性增长。全部列投影约为 $O(Mw^2)$，每点输出 $3w$ 阶稠密块，按点分批控制暂存。",
      sources: ["nhp/forces/jenkins_tangent.py", "nhp/forces/jenkins.py"],
      refs: ["docs/jenkins_tangent.md", "docs/distributed_balance.md"],
      casePath: "research/cuda_fem/warp_distributed.py",
      test: "tests/test_jenkins_tangent.py",
      quiz: {
        q: "整周传播多出的两列用于求什么？",
        options: ["两个额外的谐波", "两个切向初值的周期导数", "两个法向刚度"],
        answer: 1,
        why: "初始切力会随着输入变化。两列给出一周期对初值的齐次传播，用来闭合所有参数方向。",
      },
    },
    {
      id: "c19",
      title: "正压接触的连续参考解",
      question: "64 步结果比 128 步更接近参考，是否表示继续加密反而有害？",
      intuition:
        "同一条位移下，滑移轨道本身有演化误差，轨道投影到谐波又有积分误差。这两项有符号，可能恰巧相消。把连续轨道重新采样可以拆开它们。",
      math: "\\mathcal P_M T_M-\\mathcal PT=(\\mathcal P_MT-\\mathcal PT)+\\mathcal P_M(T_M-T)",
      derive: [
        "在 $R>0$ 的滑移弧上设 $T=Ru$、$u=(\\cos\\phi,\\sin\\phi)$。分解 $T'=E'-\\lambda u$ 得 $\\phi'=u_\\perp^\\mathsf TE'/R$ 与 $\\lambda=u^\\mathsf TE'-R'$。当滑移率从正转负，寻找卸载切换。",
        "持续粘着时检查连续相位上的可行偏置。滑移时用角度常微分方程和周期射击闭合初始偏置。jenkins_reference 不依赖离散返回历史，可在固定输入下提供交叉核验。",
        "保持位移、相位和面积份额不变。先用连续积分求 $\\mathcal PT$，再设 sample_count 得 $\\mathcal P_M T$，最后从离散法取 $\\mathcal P_M T_M$。这时每周期功对力线性，故两种功差可以代数相加。",
      ],
      example:
        "文档固定采用八节点六面体的八叶盘、EO4、H3、3 N 的输入轨道。64 步时两项功差分别约 +1.46 和 −7.09 nJ，合计 −5.63 nJ。128 步时变为 −1.44 和 −7.07 nJ，合计 −8.51 nJ。局部力误差在下降，功差却暂时增大。",
      limit:
        "这是法向始终严格为正的连续参考。若法向过零，应改用包含重接的积分。给定位移上的力验证还不包括结构反馈、谐波截断与网格误差。",
      cost: "每个候选初值需传播一圈，成本取决于射击次数、事件数和自适应 ODE 步数。可先对少量代表接头检验，再扩大到整个接触面。",
      sources: ["nhp/forces/jenkins_reference.py", "nhp/forces/jenkins.py"],
      refs: ["docs/jenkins_reference.md", "docs/shroud_patches.md"],
      casePath: "docs/methods/18_shroud_stick.ipynb",
      test: "tests/test_jenkins_reference.py",
      quiz: {
        q: "要单独测量等距投影误差，应该固定什么？",
        options: [
          "仅固定步数，重新求结构响应",
          "用两种不同接触模型各求一次",
          "固定连续力轨道，只改变最后的积分规则",
        ],
        answer: 2,
        why: "用同一条 $T$ 比较 $\\mathcal P_M T$ 与 $\\mathcal PT$，才能避免混入演化误差。",
      },
    },
    {
      id: "c20",
      title: "分离再接触的奇异端点",
      question: "摩擦半径和切力在重接瞬间都为零，第一步的滑移方向怎样确定？",
      intuition:
        "先比两个增长速度。弹性试算切力若比摩擦圆扩得更快，切力一开始就被迫沿圆周运动。界面在空中飞行的那一段已经抹去了先前的切向记忆。",
      math: "r=R'(a)>0,\\quad v=E'(a),\\quad \\nu=\\|v\\|,\\qquad \\lambda(a^+)=\\nu-r\\quad(\\nu>r)",
      derive: [
        "闭合弧为 $[a,b]$。令 $s=\\theta-a$，则 $R=rs+O(s^2)$，$E-E(a)=vs+O(s^2)$。若 $\\nu<r$，先粘着且 $c=-E(a)$。若 $\\nu>r$，取 $u_0=v/\\nu$。",
        "立即滑移时将 $\\phi=\\phi_0+\\gamma s+O(s^2)$ 代入角度方程，得到 $\\gamma=u_{0\\perp}^{\\mathsf T}E''(a)/(\\nu+r)$，可从距重接点一个极小相位的位置起算。",
        "用 $z=\\log((\\theta-a)/(b-\\theta))$ 推进滑移。雅可比 $J=d\\theta/dz=(\\theta-a)(b-\\theta)/(b-a)$ 与 $R$ 在简单端点同步趋零，$J/R$ 有限。积分力矩时也要乘 $J$。 在分区叶冠例中提取有开离的点，将位移乘刚度后传给 jenkins_open.reference。",
      ],
      example:
        "按分离轨道测试构造 $N=\\sin\\theta$、$\\mu=1$、$u=(\\cos2\\theta,\\sin2\\theta)$、$E=Nu-0.1u_\\perp/2$。正半周的精确解为 $T=Nu$。在 0 处 $r=1$、$\\nu=1.1$，立即滑移，滑移率为 0.1。用独立求积比较力谱。",
      limit:
        "$\\nu=r$ 时一阶信息不能判定先粘还是先滑。参考算法拒绝退化情形。这里处理的是弹性脱离与重接，模型没有速度冲量或恢复系数。",
      cost: "每个闭合弧可以从自己的零切力独立起算。对数坐标减少端点奇异造成的步长限制，但仍需改变 ODE 容差和最大步长交叉检验。",
      sources: ["nhp/forces/jenkins_open.py", "nhp/forces/jenkins_reference.py"],
      refs: ["docs/jenkins_open.md"],
      casePath: "papers/2020_blade_root_joint/patches.py",
      test: "tests/test_jenkins_open.py",
      quiz: {
        q: "若重接时试力增长率为 0.8 N/rad，半径增长率为 1 N/rad，先出现什么？",
        options: ["粘着", "立即滑移", "保持上一段滑移方向"],
        answer: 0,
        why: "试力增长慢于容许半径，从零力开始的粘着试解在最初小段内可行。",
      },
    },
    {
      id: "c21",
      title: "连续变分与共享 Gauss 配点",
      question: "连续轨道有几十个输入系数，求导需要重新射击几十次吗？",
      intuition:
        "滑移方向只有一个角度自由度。把微小角度变化乘以摩擦半径，得到有力单位的横向扰动。所有参数方向遵循同一个衰减算子，区别只在右端。",
      math: "\\eta=R\\,\\delta\\phi,\\qquad \\eta'+\\frac{\\lambda}{R}\\eta=u_\\perp^\\mathsf T\\delta E'-\\phi'\\delta R,\\quad \\delta T=u\\,\\delta R+u_\\perp\\eta",
      derive: [
        "在固定物理相位微分 $\\phi'=u_\\perp^\\mathsf TE'/R$。利用 $\\delta u_\\perp=-u\\,\\delta\\phi$ 和 $\\lambda=u^\\mathsf TE'-R'$，整理出上式。正滑移率使初始角度扰动逐步衰减。",
        "记 $d=\\lambda/R$，所有列右端构成矩阵 $G$。在半宽 $h$ 的面板上，把 Lagrange 基函数积分至每个 Gauss 节点，构成 $C$，解 $(I+hC\\operatorname{diag}d)Y=\\mathbf1\\eta_0+hCG$。",
        'jenkins_quadrature 在衰减过快的区间继续细分，numpy.linalg.solve 对同一系数矩阵解多列。持续正压滑移的周期变分还要解初值闭合，再投影到谐波。全粘有活动约束时另算静态偏置导数。 使用 method="continuous" 的 Law 时，continuous_tangent 按点分流正压和开离问题。',
      ],
      example:
        "取单位摩擦半径，$E=a(\\cos\\theta,\\sin\\theta)$、$a>1$。第一切向的基波余弦系数为 $1/a$，正弦系数为 $-\\sqrt{1-a^{-2}}$。令 $a=2$，两者对幅值的导数为 −0.25 和约 −0.14434。沿两切向一起放大的方向乘局部切线核对。",
      limit:
        "$a$ 从右侧趋于 1 时，正弦系数的斜率发散。力值准确并不保证灵敏度可靠。连续变分假定当前事件类型固定。",
      cost: "每段 $s$ 个 Gauss 节点、$p$ 列右端时，分解与回代约需 $O(s^3+s^2p)$。共享分解避免为每列重复求名义轨道。",
      sources: [
        "nhp/forces/jenkins_variation.py",
        "nhp/forces/jenkins_quadrature.py",
        "nhp/forces/jenkins_reference.py",
      ],
      refs: ["docs/jenkins_variation.md"],
      casePath: "papers/2018_instability_boundary/work_sensitivity.py",
      test: "tests/test_jenkins_variation.py",
      quiz: {
        q: "为什么多个扰动列可以共用一次线性分解？",
        options: ["输入系数全相同", "同一条名义轨迹决定公共衰减系数", "因为接触永远粘着"],
        answer: 1,
        why: "在同一轨道上，$d=\\lambda/R$ 对所有列相同。列与列的输入变化进入右端或初值。",
      },
    },
    {
      id: "c22",
      title: "开离切线与尾段补偿",
      question: "末端切力已经小到可忽略，为什么灵敏度仍然不能截掉？",
      intuition:
        "相位端点随输入改变。越接近脱离，切力方向对历史的依赖越可能慢慢衰减。积分力大小的误差界无法自动约束其导数。",
      math: "\\delta b=-\\frac{\\delta N(b)}{N'(b)},\\quad H_\\perp=\\eta+R\\phi'\\delta b,\\quad \\int_0^\\varepsilon H_\\perp\\,ds\\approx\\frac{\\varepsilon H_\\perp(\\varepsilon)}{1+\\kappa}",
      derive: [
        "简单重接根 $a$ 同样满足 $\\delta a=-\\delta N(a)/N'(a)$。若先粘着，初始偏置为 $-E(a)$，其导数含 $-E'(a)\\delta a$，这项影响后续整段切力。",
        "固定物理相位建立变分，再在名义对数坐标上积分。如果只积分到 $b-\\varepsilon$，移动截面的上边界项仍含 $T(b-\\varepsilon)B(b-\\varepsilon)\\delta b$，不能用 $T(b)=0$ 取代。",
        "取距端点距离 $s=b-\\theta$，把方向变化改写为固定 $s$ 的横向分量 $H_\\perp$。若滑移率有正极限，齐次项可按 $s^\\kappa$ 衰减，其中 $\\kappa=\\lambda(b^-)/|R'(b)|$。积分该幂函数即得尾段近似。 对分区叶冠中确有分离的点使用 open_tangent，可对照下一段的制造解验证端点处理。",
      ],
      example:
        "用开离切线文档中的 H3 制造解，$N=\\sin\\theta$，滑移率 0.01，方向旋转阶次 2。只开关横向尾段补偿，最大绝对误差从约 $4.53\\times10^{-7}$ 降至 $3.49\\times10^{-13}$ 以内。独立参照由不完全 Beta 函数与向量求积给出。",
      limit:
        "当 $\\kappa$ 接近零，尾项衰减很慢。该补偿依赖简单开离和末端渐近假设。缩小中心差分步长也可能因截断与相消得到假平台。",
      cost: "沿用已接受的角度轨迹和多右端配点。尾段补偿只增加端点评估及对各输入列的投影，适合与多档截断长度对照。",
      sources: [
        "nhp/forces/jenkins_open_tangent.py",
        "nhp/forces/jenkins_open.py",
        "nhp/forces/jenkins_variation.py",
      ],
      refs: ["docs/jenkins_open_tangent.md", "docs/jenkins_open.md"],
      casePath: "papers/2020_blade_root_joint/patches.py",
      test: "tests/test_jenkins_open_tangent.py",
      quiz: {
        q: "若 $\\kappa=0.01$，把 $s$ 缩小十倍，齐次扰动约为原值的多少？",
        options: ["0.1", "0.01", "0.977"],
        answer: 2,
        why: "$10^{-0.01}\\approx0.977$，即使端点距离缩小十倍，扰动幅度也只下降约 2.3%。",
      },
    },
    {
      id: "c23",
      title: "半角向量与周期传递",
      question: "反复试探初始偏置时，哪些滑移计算可以复用？",
      intuition:
        "不同初值改变入滑时间和方向。若位移与法向压力固定，方向演化却可以提升成同一个二维线性系统。用传递矩阵搬运半角向量，避开每轮射击都从头积分同一组系数。",
      math: "U'=\\frac{1}{2R}\\begin{bmatrix}E'_1&E'_2\\\\E'_2&-E'_1\\end{bmatrix}U,\\quad U(0)=I,\\quad u=\\frac{(v_1^2-v_2^2,\\,2v_1v_2)}{v^\\mathsf T v}",
      derive: [
        "令 $v=\\rho(\\cos(\\phi/2),\\sin(\\phi/2))$。代入方向方程，可选一个长度演化使 $v'=Av$，其中 $A$ 就是上式的系数。正负两个向量表示同一物理方向，不必在半周处跳角。",
        "jenkins_half_angle 只试算连续力。在有开离的弧内改用对数坐标并给 $A$ 乘坐标雅可比。jenkins_transfer 则在严格正压时预先用 Gauss 配点得到全周期前缀 $U$。",
        "若相位 $s$ 入滑，解小系统 $U(s)p=v_s$，随后取 $v(\\theta)=U(\\theta)p$。重新找首个卸载根，粘着段按偏置推进。仅在射击接受后做最终投影和变分。",
      ],
      example:
        "手算 $v=(1,1)$ 与 $v=(-2,-2)$，都给 $u=(0,1)$。再用 jenkins_feedback.py 中的严格正压制造轨迹比较 Law 的 continuous 模式下 transfer 开关前后的整块导数。因 $\\operatorname{tr}A=0$，理论上 $\\det U=1$，这是验证每段传播的一项不变量。",
      limit:
        "行列式接近 1 仍可能病态，例如 $\\operatorname{diag}(100,0.01)$。实现还限制 Frobenius 范数。存在分离或传递病态时应回到相应的连续参考路径。",
      cost: "每点一次建立前缀，后续射击可重用，代价是保存各面板的矩阵和插值节点。若只试一次初值，预计算未必合算。",
      sources: [
        "nhp/forces/jenkins_half_angle.py",
        "nhp/forces/jenkins_transfer.py",
        "nhp/forces/jenkins_variation.py",
      ],
      refs: ["docs/jenkins_half_angle.md", "docs/jenkins_transfer.md"],
      casePath: "papers/2018_instability_boundary/jenkins_feedback.py",
      test: "tests/test_jenkins_transfer.py",
      quiz: {
        q: "同一轨迹换了初始偏置，哪一项可以复用？",
        options: ["正压轨道的基本矩阵", "每次入滑的相位和方向", "最终接触力谱"],
        answer: 0,
        why: "基本矩阵由规定的弹性试算力和摩擦半径决定。入滑与卸载条件依赖偏置，仍须重算。",
      },
    },
    {
      id: "c24",
      title: "结构反馈、Anderson 混合与假全粘",
      question: "每个接触点都已周期闭合，怎样知道整副叶冠也算对了？",
      intuition:
        "接触点把力传回结构，结构柔度再改变每一点的相对位移。外层要闭合这一反馈回路。即便反馈残差已小，离散相位仍可能把一次极短滑移误判为全粘。",
      math: "r_h=g_h-G_hF_h(q)-q_h,\\qquad W=\\pi\\sum_{h\\ge1}h\\,\\operatorname{Im}\\!\\left(T_h^\\mathsf T\\overline{q_{t,h}}\\right)",
      derive: [
        "solve_jenkins 使用 $a_h-i b_h$ 复幅。先按全粘刚度为有激励的谐波生成初值，$g_h$ 是自由响应，$G_h$ 为接头柔度。功公式只配对切力与切向位移。局部输入乘相应刚度得到力尺度，传回结构时只乘一次接触面积份额。面积份额为正且总和为 1。",
        "设混合系数 $\\beta$，先算 $x=q+\\beta r$。以近几步的残差差向量为列，对 $-r$ 做最小二乘，用同一组合修正 $x$。_anderson 检查未乘 $\\beta$ 的残差，避免极小松弛制造假收敛。",
        "对全周期全粘，常偏置要求任意两相位满足 $\\|E_i-E_j\\|\\le R_i+R_j$。有分离时则逐条闭合弧检查两端能否同时为零切力。正违反量可以反证全粘。",
        "refine_jenkins 固定谐波阶数并倍增切向步数，比较位移、反力、各接头功、滑移与开离集合和全粘反证。默认连续两次达标才通过。应检查最后一个 PhaseCheck 的 passed。",
      ],
      example:
        "沿用全粘回归，$E_1=1.0006\\cos(\\theta-\\pi/64)$，$E_2=0$、$R=1$。64 个相位的最大样值约 0.9994，程序可能报告粘着。相反两峰相距 2.0012，两个半径和只有 2，故至少还差 0.0006 的摩擦半径，连续全粘不成立。",
      limit:
        "反证为零不能证明全粘。两次加密一致也只针对当前谐波表示和所求分支。还需另做谐波升阶、网格收敛和扰动稳定性检验。",
      cost: "$p$ 个接头对应每阶 $3p$ 维柔度，稠密作用约为 $O(Hp^2)$，全粘种子每个受激阶还需线性求解。相位加密提高局部推进成本。",
      sources: ["nhp/harmonic/jenkins.py", "nhp/forces/jenkins.py"],
      refs: ["docs/shroud_patches.md", "docs/distributed_balance.md"],
      casePath: "docs/methods/18_shroud_stick.ipynb",
      test: "tests/test_stick_violation.py",
      quiz: {
        q: "为什么不能用松弛更新量很小作为唯一停机标准？",
        options: ["因为松弛总会让解发散", "松弛系数很小也会让更新量很小", "因为摩擦功一定非零"],
        answer: 1,
        why: "更新量约为 $\\beta r$，减小 $\\beta$ 就能让它变小。应独立检查原方程残差。",
      },
    },
    {
      id: "c25",
      title: "Warp 如何并行推进摩擦记忆",
      question: "每个相位都依赖上一个相位，GPU 还能从哪里获得并行度？",
      intuition:
        "单个摩擦点的时间历史有先后顺序。不同点在给定结构位移后彼此独立，同一点上不同导数列也能并行。选择合适的线程索引比简单地把时间循环移到设备更重要。",
      math: "D_j=A_j+B_jC,\\qquad (I-B_M)C=A_M,\\qquad PD=PA+(PB)C",
      derive: [
        '在仓库根目录用 python -m pip install ".[warp]" 安装可选依赖。先用 WarpReturn("cpu")核对双精度圆盘投影，具备 CUDA 时再切到可用设备。_cycle 按接触点分线程，每个线程仍按相位顺序更新两个偏置。',
        "_sweep 按接触点和导数列分线程，另带两列初始记忆。上式中 $A_j$ 表示直接输入扰动，$B_j$ 表示两列初值传播。因周期初值导数 $C$ 不随样点变化，可先在设备投影再由主机解末端小系统。",
        "WarpPeriodic 针对持续贴合且滑移的点，先试最多八轮设备闭合，再重放整周。检查失败会请求主机按原闭合算法重算。开离弧仍由 WarpReturn 推进，不能在弧间继承切向记忆。 在 WarpJenkinsBalance 设置 resident=True 可试验常驻路径。",
      ],
      example:
        "在分布式规模实验中，取 $H=3$，则 $w=7$，每点有 $3w+2=23$ 个传播方向。若选 128 个全周期滑移点，_sweep 有 2944 个逻辑线程。每线程内部顺序走完相位，不能将此数直接换算为加速倍数。",
      limit:
        "设备执行也必须复核力谱、导数、滑移标志、闭合缺陷和回退次数。Warp 的 CPU 设备可检验算法，无法证明 GPU 性能或硬件可用性。",
      cost: "$n$ 个点、$M$ 个样点和 $p$ 个输入列的双向导数暂存约为 $16nM(p+2)$ 字节。分批限制峰值内存，设备内投影减少跨设备传回的时间序列。",
      sources: [
        "nhp/forces/warp_jenkins.py",
        "nhp/forces/warp_periodic.py",
        "nhp/forces/jenkins_tangent.py",
      ],
      refs: ["docs/warp_distributed.md", "docs/warp_contact.md"],
      casePath: "research/cuda_fem/warp_distributed_scale.py",
      test: "tests/test_warp_periodic.py",
      quiz: {
        q: "为什么能先分别投影 $A$ 与 $B$，最后才乘 $C$？",
        options: ["相位顺序可以打乱", "切向力是常量", "投影线性，且初始记忆导数在整圈相同"],
        answer: 2,
        why: "$C$ 是这圈同一个初值的导数。对时间求和时它可以提到和式之外。",
      },
    },
    {
      id: "c26",
      title: "同一切线方程的后端选择",
      question: "Warp 已经计算了接触力，Newton 线性校正也应始终留在设备上吗？",
      intuition:
        "接触传播和线性校正是两项不同的工作。两者的并行度、数据移动和收敛步数各异。JenkinsPolicy 在同一线性化处比较 CPU 与 Warp 求解器，先验收结果，再根据计时选择。",
      math: "\\rho=\\frac{\\|Ax-b\\|_2}{\\|b\\|_2}\\le2\\,\\mathrm{rtol},\\qquad t_{\\rm CPU}<(1-m)t_{\\rm Warp}",
      derive: [
        "对一个 WarpJenkinsBalance 绑定独立的 policy=JenkinsPolicy(repeat=3, margin=0.1)。Newton 用 $A=J$，伴随用 $A=J^\\mathsf T$，两种方向分别决策。零右端直接返回零，不触发校准。",
        "在首个非零右端上，两端各预热一次，随后交替先后次序，默认正式测量三次取中位数。每次都将返回值放回原量纲，借主机算子独立计算真残差，检查有限性、形状和容差。核验耗时计入比较。",
        "若两端均合格，默认余量 $m=0.1$，只有 CPU 节省超过 10% 时间才切换。缓存仅保留后端选择。后续解仍逐次核对，容差改变时重新校准，模型工况显著变化时调用 reset。 可从 policy.choices[False] 和 policy.choices[True] 分别取正向及转置的选择记录。",
      ],
      example:
        "策略回归使用模拟时钟。正向 CPU 中位数 5 ms、Warp 10 ms，选择 CPU。转置 CPU 9.5 ms、Warp 10 ms，仅快 5%，仍选 Warp。上述数字用于检验规则，不代表任何型号设备的实测速度。",
      limit:
        "选择 CPU 线性求解时，接触推进仍可用 Warp。切线残差合格不能替代非线性收敛或物理解支验证。两端都未通过独立检查时要报告失败。",
      cost: "每个方向首次校准正常需要 $2(1+\\mathrm{repeat})$ 次求解。若该方向只解一次，校准成本可能大于节省。比较整批时间时要单列首次编译与预热。",
      sources: ["nhp/harmonic/jenkins_policy.py", "nhp/forces/warp_periodic.py"],
      refs: ["docs/warp_distributed.md"],
      casePath: "research/cuda_fem/warp_distributed.py",
      test: "tests/test_jenkins_policy.py",
      quiz: {
        q: "默认策略下，两端都通过校验，CPU 为 9 ms，Warp 为 10 ms，应选择哪个？",
        options: ["Warp", "CPU", "任意，两者必然都被缓存"],
        answer: 0,
        why: "判据使用严格小于。9 ms 恰好等于 90% 的 Warp 时间，尚未超过默认节省余量。",
      },
    },
  ],
);
