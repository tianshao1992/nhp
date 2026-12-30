window.COURSE.push(
  ...[
    {
      id: "b01",
      title: "阻尼 Newton 与平衡验收",
      question: "同一个谐波平衡方程，为什么直接迈出整步会把解推得更远？",
      intuition:
        "把一个周期的位移展开系数排成向量 q。定频后，残差 R 是每个谐波上尚未抵消的力。切线只近似当前接触序列附近的力学关系。试步跨过限位时，需要回到原方程判断方向是否仍有用。",
      math: String.raw`J\Delta q=-R,\qquad \|D^{-1}R(q+\alpha\Delta q)\|_2\le(1-10^{-4}\alpha)\|D^{-1}R(q)\|_2`,
      derive: [
        "在固定角频率下组装平衡残差，先检验有限性。按 NewtonSolver 的普通定频设置，力分量的尺度取 1 与外力系数最大绝对值中的较大者，组成对角阵 D。",
        "对状态线性化得到 J。用线性求解器计算修正，或传入复用分解的回调。不要显式形成 J 的逆。",
        "先试整步，再逐次减半。在同一次线搜索中固定尺度，要求试点可行且缩放残差二范数充分下降。最多试 20 个步长。",
        "最终用缩放残差的无穷范数逐分量验收。核对 NewtonSolver.last_info 中的物理残差、缩放残差和失败原因，再单独加阶。",
      ],
      example:
        "手算 R=x²−1，起点 0.2。整步修正 2.4 把残差绝对值从 0.96 放大到 5.76，半步到 1.4 仍有 0.96，四分之一步到 0.8 时只剩 0.36。对照立方振子教程，试着减少 max_iter，让未平衡状态触发 SolverError。",
      limit: "平衡只约束保留的谐波。不同初值可能落入不同解支，奇异切线处还需更换坐标。",
      cost: "若有 n 个系数，稠密分解通常耗时 O(n³)，每个回溯试点只评估残差。精细事件积分可能让回溯比线性求解更贵。",
      sources: ["nhp/local/newton.py"],
      refs: ["docs/algorithms.md", "docs/harmonic.md"],
      casePath: "demo/tutorials/01_cubic.ipynb",
      test: "tests/test_teaching_regressions.py",
      quiz: {
        q: "若整步不可行，当前实现如何处理？",
        options: ["从原点重新求解", "缩小同一修正方向的步长", "直接舍弃误差最大的谐波"],
        answer: 1,
        why: "回溯从当前接受状态出发，逐次减半，直到试点可行且残差有足够下降。",
      },
    },
    {
      id: "b02",
      title: "LM 最小二乘与舍入修正",
      question: "为何 SciPy 报告优化结束，NHP 仍会拒收该结果？",
      intuition:
        "Levenberg–Marquardt 在局部线性模型和步长限制之间折中。最小二乘的驻点可能仍有不平衡力。把终止原因和力学验收分开，尤其适合接触刚度相差多个数量级的系统。",
      math: String.raw`\min_d \frac12\|R+Jd\|_2^2+\frac{\lambda}{2}\|D d\|_2^2,\qquad J^\mathsf{T}R=0\ \not\Rightarrow\ R=0`,
      derive: [
        "局部二次模型的驻点满足带正则项的正规方程。D 按未知量调尺度。阻尼越强，模型越抑制大步长。公式用于解释，实际交给 scipy.optimize.least_squares 的 lm 方法及所给 Jacobian。",
        "solve_lm 接受平坦 NumPy 初值，要求方程数不小于未知数。直接接口检查残差绝对值。LMSolver 则使用与定频 Newton 一致的外力尺度。",
        "开启 polish 后，方阵小步退出才可能追加校正。用浮点数真正保存的增量重算线性缺陷，选择预测平方残差降幅最大的切线列补偿。",
        "额外校正至多四次，仍受剩余函数调用预算限制。每次都要重新评价非线性残差，误差不降便退出。",
      ],
      example:
        "回归例 R=x²+1 在 x=0 处满足驻点条件，残差却等于 1。运行 test_lm_rejects_stationary_nonroot。再看四质量算例，凝聚方程通过后还要恢复四个物理位移并检查全系统残差。",
      limit: "过多方程可能根本不相容。补偿能找回舍入丢失的有效增量，不能修复错误模型或证明有根。",
      cost: "m 行 n 列的稠密最小二乘分解约 O(mn²)。max_nfev 限制函数调用数，不能直接与 Newton 迭代数比较。",
      sources: ["nhp/local/lm.py"],
      refs: ["docs/algorithms.md", "docs/cubic_isola.md"],
      casePath: "demo/cubic_multistart.py",
      test: "tests/test_discovery.py",
      quiz: {
        q: "最小二乘残差为 1，梯度为 0，要求残差小于 10⁻⁸，应该怎样判定？",
        options: ["拒绝平衡解", "用更小步长标记通过", "接受为精确平衡"],
        answer: 0,
        why: "目标函数驻定只说明一阶下降方向消失。平衡还要满足原方程残差阈值。",
      },
    },
    {
      id: "b03",
      title: "加权伪弧长预测与校正",
      question: "频率走到折点后开始回退，如何让算法继续沿原分支前进？",
      intuition:
        "折点让把位移写成频率函数的表示失效。在位移和频率组成的空间里，分支仍可能是一条光滑曲线。给曲线增加一张横截面，就能把下一步定位为孤立交点。",
      math: String.raw`\delta=W(z-z_0),\quad R_zW^{-1}\tau=0,\quad \|\tau\|_2=1,\quad \tau^{\mathsf T}(\delta-\Delta s\,\tau)=0`,
      derive: [
        "将状态与自由参数拼成 z，用正对角权重 W 统一量级。雅可比按列除以权重，得到缩放坐标的切线方程。",
        "附加上一切向的定向行求零向量，再归一化。参考方向与真切向接近正交时，_tangent 尝试完整 SVD，并检验矩形 Jacobian 行秩。",
        "沿单位切向预测一步，在切平面法向约束下同时修正平衡和截面误差。检查新切向与步进弦线的夹角。",
        "急转弯且原校正过远时，代码尝试前向球面截面。失败会缩步，顺利且近直线的步可适当放大至设定上限。",
      ],
      example:
        "手算 R=x²+p−1。折点 (0,1) 的固定参数切线为零，但矩形导数为 [0,1]。取单位权、切向 (1,0)、步长 0.1，预测点 (0.1,1) 校正到 (0.1,0.99)。在刚性限位算例中按步号观察频率反向的位置。",
      limit: "权重改变步长的几何意义。矩形导数也丢失行秩时，单一切向不能唯一指定分支。",
      cost: "每次校正多一个未知量和一个约束。稠密代价仍为 O(n³)，SVD 回退只在定向不可靠时使用。",
      sources: ["nhp/continuation/arclength.py", "nhp/local/newton.py"],
      refs: ["docs/algorithms.md"],
      casePath: "demo/02_stiff_stops.ipynb",
      test: "tests/test_teaching_regressions.py",
      quiz: {
        q: "在简单折点处仍可延拓的核心条件是什么？",
        options: [
          "固定参数下 J 必须可逆",
          "必须把弧长调到机器精度",
          "包含自由参数的导数仍满行秩，截面横切分支",
        ],
        answer: 2,
        why: "额外参数列可以补足缺失的秩，再由横截面固定曲线上的一个点。",
      },
    },
    {
      id: "b04",
      title: "扫频、扫参与独立工况",
      question: "参数相同，为什么网格计算与顺序延拓会返回不同响应？",
      intuition:
        "延拓继承邻近解的相位和接触状态。独立工况可以从不同吸引域出发。数值比较时要记录求解路线和分支坐标，避免把换支误当作参数效应。",
      math: String.raw`\Delta s_0^2=\|W_q(q_1-q_0)\|_2^2+w_\omega^2(\omega_1-\omega_0)^2`,
      derive: [
        "FrequencySweep 先在起点做定频校正。可显式给 arc_len，或给探测频率估算初始加权弦长，两种选项互斥。",
        "默认探测点只用于估步。secant=True 时，沿局部切向预测并校正第二个种子，需要时内部细分。两端种子留下，内部细分不发表。",
        "沿弧长接受的点依次写入 Sweep。endpoints=True 且跨过目标时，先用夹点插值作为校正初值，再尝试较近状态。读取结果前检查 failure。",
        "定频下 ParameterSweep 释放一个力律参数。ParameterGrid 通过笛卡尔积建立独立模型并逐个返回结果，适合分配给不同进程。",
      ],
      example:
        "demo/workflow.py 在 4 到 8 rad/s 扫频，以 0.15 为弧长。另在 6.4 rad/s 把刚度从 2 追踪至 4。网格中两档间隙乘两档刚度共四条独立频响。对照相同参数附近的全系数和接触时长。",
      limit: "把频率列排序会打乱折返顺序。相同频率的多个交点仍须分别校正，不宜用最近一行代替截面解。",
      cost: "相邻弧步之间有依赖。独立网格有各轴长度乘积个任务，可并行计算。逐步消费生成器能减少内存，一次转换成列表则保留所有结果。",
      sources: [
        "nhp/continuation/frequency.py",
        "nhp/continuation/branch.py",
        "nhp/continuation/parameter.py",
      ],
      refs: ["docs/architecture.md", "docs/algorithms.md"],
      casePath: "demo/workflow.py",
      test: "tests/test_workflow.py",
      quiz: {
        q: "希望扫频跨过终点后返回恰好位于目标频率的解，应选择哪项？",
        options: ["增大探测间隔", "启用 endpoints 并核对终点校正状态", "按频率对全部状态排序"],
        answer: 1,
        why: "endpoints 在跨越后会重新求解目标频率方程。排序和插值都无法替代这个步骤。",
      },
    },
    {
      id: "b05",
      title: "矩阵自由截面与事件定位",
      question: "Jacobian 只提供向量积时，怎样在折点附近找两个相邻的目标交点？",
      intuition:
        "在短弧上用弦方向给解编号，每个编号对应一次真实的截面校正。若曲线先升后降，两个端点的事件函数可能同号。先找到内部极值，再分别搜索两边。",
      math: String.raw`\begin{bmatrix}J&g\\a^{\mathsf T}&c\end{bmatrix}\binom{v}{s}=\binom{b}{d},\quad (v,s)\mapsto (Jv+gs,\ a^{\mathsf T}v+cs)`,
      derive: [
        "将物理量无量纲化。linearize 给出平衡残差、状态切线 J 与参数列 g。用 scipy.sparse.linalg.LinearOperator 封装增广乘积。",
        "bordered 用 GMRES 直接解扩展系统，不要求固定参数的 J 单独可逆。除求解状态外重新计算矩阵作用后的真残差。",
        "correct_section 迭代至平衡与截面误差合格，再求定向单位切线。trace_sections 在弯曲严重或校正过远时减半。",
        "section_events 在参数切向变号的步内先定位折点。locate_section 用 Brent 法找事件零点，每次试探都在横截面重解平衡，最后再次检验事件值。",
      ],
      example:
        "取简化弧 p=1−x²，从 −0.2 走到 0.2，两端 p 都为 0.96。目标 p=0.99 在两端同号，插入转折点 (0,1) 后可分别找到 x=−0.1 和 0.1。对照法向打靶脚本中如何用 section_events 定位翻转事件。",
      limit:
        "每步至多按一个简单参数折点分割。同号相切、一步跨过多个折返和不连续斜率都需另做加密或单侧检验。",
      cost: "重启长度为 50 的 GMRES 主要保存 Krylov 向量。每次 Brent 试点又有自己的 Newton 和线性迭代，须分层统计。",
      sources: ["nhp/continuation/section.py"],
      refs: ["docs/normal_shooting.md", "docs/contact_survey.md"],
      casePath: "papers/2003_friction_interface/normal_shooting.py",
      test: "tests/test_section.py",
      quiz: {
        q: "Brent 把变号区间缩得很窄却仍有较大的事件残差，最值得检查什么？",
        options: ["切线发生跳变，变号没有经过零值", "截面编号必须是整数", "端点平衡误差一定为零"],
        answer: 0,
        why: "变号夹逼依赖连续性。接触切换可能造成跳变，最终仍要验算事件函数。",
      },
    },
    {
      id: "b06",
      title: "折点校正与光滑性检查",
      question: "如何区别真正的频率折返和接触状态切换产生的尖角？",
      intuition:
        "光滑简单折点可从两个方向辨认。固定频率的状态 Jacobian 出现零方向，或曲线在局部弧坐标上的频率导数经过零。后者只依赖一阶导数，也需要验证单侧斜率确实趋零。",
      math: String.raw`R(q,\omega)=0,\qquad R_qv=0,\qquad v^{\mathsf T} v=1`,
      derive: [
        "correct_fold 从物理子块的最小右奇异向量初始化 v。剔除零阶正弦占位，防止数值尺度把它选为物理零模。",
        "联立三个条件，得到 2n+1 个未知量。对 Jv 求导时使用 Hessian 与 v 的收缩，按力尺度和位移长度归一化。",
        "另一条路线 refine_turn 取同一短弧的两端，沿弦构造一族平行截面。每次重解平衡、统一切向方向，再对最后一坐标的切向分量作 Brent 搜索。",
        "turn_sections 把左右探针间距缩至原来的四分之一。光滑简单折点两侧斜率应趋零，若仍有显著跳跃就拒绝判定。",
      ],
      example:
        "test_turn.py 用 p=1−x²，端点为 (−0.3,0.91) 和 (0.1,0.99)。按任一方向走都应恢复 (0,1)，仅定向切线改变符号。用同一思路检查升阶后刚度截面的交点数。",
      limit: "零奇异值本身不区分简单折点和分支交叉。两侧探针只给局部证据，过长的弦可能离开当前解支。",
      cost: "直接校正需要更大的稠密线性系统及二阶作用。弦截面法重复解小系统，邻近截面可用已收敛切向预测。",
      sources: ["nhp/continuation/fold.py"],
      refs: ["docs/cubic_isola.md", "docs/contact_survey.md"],
      casePath: "docs/methods/11_contact_turns.ipynb",
      test: "tests/test_turn.py",
      quiz: {
        q: "把两侧距离缩小四倍，斜率绝对值几乎不变且明显大于容差，如何处理？",
        options: ["直接归类为简单折点", "只要端点变号便接受", "检查尖角与事件切换，暂不接受光滑折点"],
        answer: 2,
        why: "光滑简单折点附近斜率随弧距离线性减小，持续跳跃需要重新分段。",
      },
    },
    {
      id: "b07",
      title: "折返值的伴随灵敏度",
      question: "参数很多时，怎样只用一次伴随求解得到临界刚度的梯度？",
      intuition:
        "折点的状态随设计变化时，沿弧滑动多少取决于坐标选取。临界值在该点沿切线的一阶变化却为零，因此可用任一横截面消掉切向自由度。",
      math: String.raw`\begin{bmatrix}R_z\\t^{\mathsf T}\end{bmatrix}^{\!\mathsf T}\binom{w}{\eta}=e_{\rm last},\qquad \nabla_p z_{\rm last}^*=-w^{\mathsf T} R_p`,
      derive: [
        "设 z 的最后一项是刚度等临界量。先由弧长定位光滑极值，检查单位切线 t 满足 R_z t=0 且末分量为零。",
        "对平衡求导得 R_z z_p=−R_p。加一行切线正交约束，暂时固定 z_p 中未定的切向分量。",
        "转置增广系统并用最后一坐标单位向量作右端。两边左乘切线可知附加乘子 η 为零，临界值导数与所选切向分量无关。",
        "turn_gradient 检查伴随残差和舍入误差上界，再与每个参数列作内积。用重新定位后的两侧极值做差分核验。",
      ],
      example:
        "回归方程 b−p=0，k+(x−q)²+2b−3q=0。在 x=q 时达到 k*=−2p+3q，故梯度为 (−2,3)。倒转 t 或整体缩放某条方程，结果应保持不变。",
      limit:
        "该方法只求折返值。若要求极值位置对参数的全部导数，还要对驻值条件求导。多重转折或切换尖角不适用。",
      cost: "若设计参数有 m 个，稠密增广分解约 O(n³)，随后 m 个列内积约 O(nm)。形成全部参数偏导仍有代价。",
      sources: ["nhp/continuation/fold.py"],
      refs: ["docs/contact_family.md"],
      casePath: "docs/methods/14_turn_sensitivity.ipynb",
      test: "tests/test_turn.py",
      quiz: {
        q: "为什么人为固定切向分量不影响临界值的一阶导数？",
        options: ["因为外力恒为零", "因为该处目标坐标沿切向的一阶导数为零", "因为伴随方法忽略状态变化"],
        answer: 1,
        why: "两种横截面求得的状态导数只相差零空间分量，该分量的最后坐标恰为零。",
      },
    },
    {
      id: "b08",
      title: "小幅解支与双右端校正",
      question: "倍周期支很弱时，怎样防止迭代掉回原来的单周期解？",
      intuition:
        "用两倍激励周期作展开基准，单周期解只占偶次槽位。固定某些奇次实系数的范数，释放一个模型参数，就能直接追踪弱交替分量。",
      math: String.raw`h=\frac{\|Pq\|_2^2-A^2}{2A},\quad u=J^{-1}b,\ v=J^{-1}g,\quad s=\frac{a^{\mathsf T}u-c}{a^{\mathsf T}v},\quad x=u-sv`,
      derive: [
        "选取不含自由参数的系数掩码 P，将非零种子等比缩放到目标 A。除以 2A 后，约束梯度 a 在解附近保持单位量级。",
        "correct_amplitude 用半球内积为正的约束保留初始方向，阻止迭代取相反符号。平衡方程和幅值截面同时校正。",
        "若固定参数切线 J 可逆，AmplitudeTangent 用相同求解器处理 b 和参数列 g。代入末行约束得到标量增量 s 和状态增量 x。",
        "检查主元相对向量范数是否可分辨。固定参数切线奇异时转用完整增广系统，再比较相邻状态和接触事件。",
      ],
      example:
        "手算 J=2，g=1，a=1，b=3，c=1。两次求解给 u=1.5、v=0.5，结果 s=1、x=1，回代 2x+s=3。实验 16 可进一步比较不同幅值截面的交替成分。",
      limit: "范数相同的解可能有不同相位与事件序列。A=0 时归一化无定义，过小的目标也会被求解容差淹没。",
      cost: "双右端复用分解或预条件器，额外增加一个标量 Schur 补。若迭代求解两列，其误差都会进入最终主元。",
      sources: ["nhp/continuation/amplitude.py"],
      refs: ["docs/contact_limits.md", "docs/contact_adaptive.md"],
      casePath: "docs/methods/16_contact_amplitude.ipynb",
      test: "tests/test_amplitude.py",
      quiz: {
        q: "当 J 奇异而完整增广矩阵可逆时，宜选哪条路径？",
        options: ["直接解完整增广系统", "先显式求 J 的逆", "让目标幅值等于零"],
        answer: 0,
        why: "两次固定参数求解依赖 J 可逆，增广约束本身却可能补足缺失的秩。",
      },
    },
    {
      id: "b09",
      title: "单个立方弹簧的降维枚举",
      question: "四个质量的非线性方程，为什么能先解一个三次多项式？",
      intuition:
        "只有一个立方弹簧时，所有非线性都沿同一个空间方向 b 作用。线性结构只需回答两个问题，外载会拉伸弹簧多少，单位弹簧力又会把结构推开多少。",
      math: String.raw`D[u,v]=[F,b],\quad G=\tfrac34k\,b^{\mathsf T}v,\quad d=b^{\mathsf T}u,\quad s|1+Gs|^2=|d|^2`,
      derive: [
        "采用复数约定 X=a₁−ib₁，动刚度 D=K−ω²M+iωC。令弹簧伸长 r=bᵀX。零均值单谐波的立方项基波系数为 3|r|²r/4。",
        "联解两个右端，回代到弹簧方向得 r(1+G|r|²)=d。取模平方后，只需找非负标量 s=|r|²。",
        "令 y=|G|s，方程成为首一三次式。按驻点划分单调区间，处理端点重根，区间内部用 Brent 求根。G 为零时直接返回 |d|²。",
        "恢复复相位及各质量的实系数。CubicSearch.seeds 生成初值，roots 在目标谐波阶数上重新做 Newton 校正并按全状态去重。",
      ],
      example:
        "无量纲手算 G=−1、|d|²=0.1。函数 s(1−s)² 在 1/3 处为 4/27，在 1 处为零。因此 (0,1/3)、(1/3,1)、(1,∞) 各有一根。四质量库例用 b=(0,0,−1,1)，按 2π×70 rad/s 复核三条候选。",
      limit:
        "假设一个接地或相对立方弹簧、纯基频载荷及可逆动刚度。H=1 零均值枚举的完备性不能推广到高阶。实现还要求相位样本数大于 4H。",
      cost: "每个频率分解一次物理动刚度并解两个右端，随后是标量求根。高阶校正按实际候选数另计。",
      sources: ["nhp/discovery/polynomial.py"],
      refs: ["docs/cubic_isola.md"],
      casePath: "demo/cubic_isola.py",
      test: "tests/test_cubic_isola.py",
      quiz: {
        q: "把三个 H=1 初值都成功校正到 H=10，能否宣布 H=10 只有三根？",
        options: [
          "可以，因为三次式至多三根",
          "可以，只要残差足够小",
          "不能，高阶系统可能有其他解或不同初值合并到同一根",
        ],
        answer: 2,
        why: "三次式只消去了零均值单谐波模型中的自由度，升阶后方程结构已经改变。",
      },
    },
    {
      id: "b10",
      title: "分层多起点与全状态聚类",
      question: "如何在不预先知道孤立环位置的条件下，独立挑战已有根集？",
      intuition:
        "在主支解周围安排由近到远的初值。径向覆盖负责跨越吸引域，方向权重减少高次谐波上不现实的惯性力。最后比较完整 Fourier 向量，包括相位和平均量。",
      math: String.raw`x_0=x_c+r\,\frac{W^{-1}u}{\|W^{-1}u\|_2},\qquad \|x-y\|_\infty\le a+r_{\rm tol}\max(\|x\|_\infty,\|y\|_\infty)`,
      derive: [
        "在每个半径层用 SciPy 的 LatinHypercube 生成一个半径坐标和多维方向坐标。ndtri 将方向分量映射到正态分位数，归一化后取规定长度。",
        "给定权重时，保留每层前约三分之一的各向同性方向。其余方向按权重逐分量相除，立方振子脚本用阶次平方压低高阶扰动。",
        "凝聚线性质量后只求弹簧伸长的实谐波系数。每次 LM 校正完成，恢复全状态并检验四质量物理残差。",
        "multistart 逐个归并到首个相近根，保留命中次数。改变随机种子、层数和权重后，比较全状态根集是否一致。",
      ],
      example:
        "demo/cubic_multistart.py 从 60 Hz 的唯一单谐波种子走到 70 Hz。三个等宽半径层各 150 次，共 450 次试算，半径上限 1 mm。全系统残差上限 10⁻⁸ N，用绝对距离 10⁻¹¹ 对系数聚类。",
      limit: "命中率依赖初值分布、尺度和校正器。它既不等同于动态稳定性，也无法给出漏解概率的普适上界。",
      cost: "每个种子可独立求解。并行时应先固定随机设计，隔离各进程的模型和缓存，按原始样本顺序收集后再去重。K 个已知根的逐个比较约 O(Kn)。",
      sources: ["nhp/discovery/multistart.py", "nhp/local/lm.py"],
      refs: ["docs/cubic_isola.md"],
      casePath: "demo/cubic_multistart.py",
      test: "tests/test_discovery.py",
      quiz: {
        q: "两组系数的基波幅值相等，相位却不同，是否合并？",
        options: ["先在固定激励相位下比较全状态", "按幅值直接合并", "按命中次数决定"],
        answer: 0,
        why: "受迫系统的外力给出了相位基准。只比较幅值会丢掉相位和高阶信息。",
      },
    },
    {
      id: "b11",
      title: "已知解消去与极点保护",
      question: "多次校正总回到同一个根，如何让附近的搜索转向别处？",
      intuition:
        "在已知正则根附近给残差乘上发散因子。原残差沿距离一阶减小，逆平方因子增长更快，已知根附近就不再提供低残差终点。",
      math: String.raw`m=\prod_i\left(1+\frac{s^2}{\|x-r_i\|_2^2}\right),\qquad \widetilde J=m[J+R(\nabla\log m)^{\mathsf T}]`,
      derive: [
        "先用原系统取得已知根 rᵢ。选与状态同量纲的正尺度 s，构造无量纲距离。远处各因子趋近 1。",
        "对乘积求对数导数以避免反复展开乘积。对 mR 使用乘积法则，附加一个残差与对数梯度构成的秩一项。",
        "deflate 返回新残差和新 Jacobian。命中极点或因子溢出会触发 DeflationPole，multistart 能跳过该初值。",
        "在改造方程上校正后，回原方程查残差，同时量出与已知根的距离。改变尺度并与单谐波枚举比较。",
      ],
      example:
        "按 docs/algorithms.md 的 Duffing 例取 M=K=1、C=0.1、立方刚度 1、余弦载荷 0.3、ω=1.4、H=1。从已知根的 0.5 倍和 1.2 倍启动，回归测试要求恢复另外两根。课程关联的四质量例可用于比较不消去时的多起点路线。",
      limit:
        "重根附近残差衰减阶数可能不同。根越多，乘积越容易溢出。过小尺度几乎不改变吸引域，过大则可能恶化条件数。",
      cost: "已知 K 个 n 维根，每次附加距离和梯度计算约 O(Kn)。显式生成秩一修正占 O(n²)，向量作用可改为先内积再缩放。",
      sources: ["nhp/discovery/deflation.py", "nhp/discovery/multistart.py"],
      refs: ["docs/algorithms.md"],
      casePath: "demo/cubic_multistart.py",
      test: "tests/test_discovery.py",
      quiz: {
        q: "直接把旧 Jacobian 乘 m 是否得到新残差的精确导数？",
        options: ["是，m 只是标量", "不是，还需残差乘乘子梯度的外积", "仅当 s=1 就是"],
        answer: 1,
        why: "m 随状态变化。漏掉乘积法则的第二项会改变 Newton 方向。",
      },
    },
    {
      id: "b12",
      title: "刚度同伦与失败回退",
      question: "硬接触很难启动时，如何用一列软接触平衡引导第一步？",
      intuition:
        "先解决约束较软、接触窗较宽的问题，再把刚度按比例逐渐提高。相邻模型的状态可互作初值，最终仍要在真实刚度处检验位移与接触力。",
      math: String.raw`k(t)=k_0(k_*/k_0)^t,\quad R(q(t),\omega;k(t))=0,\quad t\in[0,1]`,
      derive: [
        "构造 family(t)，保持自由度、谐波布局、外载和频率不变。对数插值使等间距 t 对应等倍数增刚。",
        "homotopy 先校正 t=0，再将最近一次接受的解交给下一模型。只在 SolverError 时减半步长，模型定义错误直接暴露。",
        "成功后将步长最多放大一倍，但不超过初始步长。跌破 min_step 后显式失败，保留最后可信点。",
        "目标处另用区间 Gauss 积分检查接触反力，再与直接 Newton、直接 LM 作相同阶数和力投影的对照。",
      ],
      example:
        "research/stiff_contact/run.py 取 ω=20 rad/s、H=10、零间隙、k₀=5。目标若为 2.4×10⁶，则 t=1/2 时刚度为 √(5×2.4×10⁶)≈3464.1。记录每步迭代数，并比较最终闭合占空比。",
      limit:
        "实参数路径在折点处可能中断，应改用弧长。独立 Gauss 积分与主计算共用接触窗，不能发现共同漏掉的整段事件。",
      cost: "把一次困难校正拆成多个小问题。各步彼此依赖，比较成本时要包括失败重试、模型重建和终点独立核验。",
      sources: ["nhp/discovery/homotopy.py", "nhp/local/newton.py"],
      refs: ["docs/algorithms.md"],
      casePath: "research/stiff_contact/run.py",
      test: "tests/test_research_stiff_contact.py",
      quiz: {
        q: "目标步求解失败后，应从哪一个状态重试？",
        options: ["失败时最后一次迭代", "线性初值且直接跳到终点", "最近一次接受解，减半参数步长"],
        answer: 2,
        why: "失败状态未满足平衡。沿已校正的路径缩短参数增量，能降低换支和误差累积风险。",
      },
    },
    {
      id: "b13",
      title: "孤立环与有向回归",
      question: "同一频率出现三根，如何判断它们属于一条折返曲线还是两条彼此分离的支？",
      intuition:
        "先在频率截面找齐候选，再追踪每个未知交点的去向。曲线在二维投影里相交并不意味着状态相等。完整闭环需要离开种子后沿同一方向返回，且全向量重合。",
      math: String.raw`h(z)=\sigma(\omega-\omega_0),\qquad h_{j-1}<0\le h_j,\qquad q_{\rm hit}\simeq q_0`,
      derive: [
        "沿主支按接受顺序保存曲线。Sweep.crossings 在目标同频夹段重新校正，按完整系数去重。CubicSearch.uncovered 再比较独立枚举的根。",
        "从尚未被主支覆盖的种子调用 solve_loop。令 σ 代表初始扫频方向，离开截面后遇到反向穿越仍继续追踪。",
        "正向穿越时插值求种子，若与起点足够邻近，重新解初始频率并调用 same_state。达到保护边界仍不闭合则报告 SweepLimit。",
        "矩阵自由版本 first_return 改用起点切向作为平面法向，要求近邻、定向及重新校正的状态同时合格。最后缩小弧步长复查。",
      ],
      example:
        "四质量教学例的 70 Hz 截面有主支一个交点、孤立环两个交点。80 Hz 也有三个交点，却都在主支。对照两处截面，逐个追踪解的来源，再把相对位移基频幅值换成整周峰值观察投影变化。",
      limit:
        "频率截面必须横切局部分支。相切、一步跨过两根和高阶新增分支会导致漏检。局部闭合也无法排除其他未发现的环。",
      cost: "主支一次延拓加每条候选环的完整追踪，截面还需做定频校正。保留所有全系数的存储量与步数和状态维数成正比。",
      sources: [
        "nhp/continuation/isola.py",
        "nhp/continuation/branch.py",
        "nhp/continuation/section.py",
        "nhp/discovery/polynomial.py",
      ],
      refs: ["docs/cubic_isola.md"],
      casePath: "docs/methods/08_cubic_isola.ipynb",
      test: "tests/test_cubic_isola.py",
      quiz: {
        q: "第一次反向穿过起始频率，振幅很接近起点，是否可停止？",
        options: [
          "不能，须等有向返回并检查完整状态",
          "可以，因为频率相同",
          "只要曲线图看起来闭合就可以",
        ],
        answer: 0,
        why: "反向交点常是同频另一解。频率、振幅相近都不足以确认原状态沿原方向返回。",
      },
    },
    {
      id: "b14",
      title: "响应灵敏度与移动峰相位",
      question: "改变刚度后，如何预测整条波形及其最大值的变化？",
      intuition:
        "在同一条正则解支上，平衡残差始终为零。对这条恒等式求导只需当前切线和新右端。若观察的是波形峰值，达到峰值的相位也会移动，二阶预测必须保留这部分。",
      math: String.raw`\begin{aligned}JX_p&=-R_p,\\JX_{pr}&=-R_{pr}-R_{Xr}X_p-R_{Xp}X_r-R_{XX}[X_p,X_r],\\A_{pr}&=s(x_{pr}-x_{\theta p}x_{\theta r}/x_{\theta\theta}).\end{aligned}`,
      derive: [
        "把频率、刚度等视为参数 p 和 r。沿分支求全导数，分清固定状态的偏导与响应变化。若外载随频率改变，R 的频率偏导必须扣除载荷导数。",
        "SensitivitySolver.solve2 对同一 J 用 torch.linalg.lu_factor 分解，先解一阶右端，再用 Hessian 方向收缩构造混合二阶右端。",
        "对孤立波峰，驻相位条件给出相位导数 −xθp/xθθ。一阶振幅导数只保留显式项，二阶加上相位漂移项。绝对峰用 s 标记符号。",
        "Sensitivity.solve 按接受步号取状态，扫参时逐点恢复力律参数。用参数正负扰动重新收敛，并比较一阶响应和混合导数。",
      ],
      example:
        "手算 x=cos θ+p sin θ。最大值为 √(1+p²)，在 p=0 的二阶导数是 1。若始终取 θ=0 会得到零。实验 02 把刚度从 60 改至 65，比较一次、二次预测及重新求解的幅值。",
      limit: "折点处 J 可能奇异。峰值换位、零曲率和接触序列改变都会破坏当前局部导数的解释。",
      cost: "每个参数对的 solve2 在内部复用一次 LU。稠密一次分解约 O(n³)，后续右端约 O(n²)，二阶力导数成本另计。",
      sources: ["nhp/analysis/sensitivity.py", "nhp/analysis/response.py"],
      refs: ["docs/derivatives.md", "docs/theory.md"],
      casePath: "docs/methods/02_sensitivity.ipynb",
      test: "tests/test_analysis.py",
      quiz: {
        q: "x=cos θ+p sin θ 在 p=0 的波形最大值二阶导数来自哪里？",
        options: ["外力直流项", "达到峰值的相位随参数移动", "频率采样步长"],
        answer: 1,
        why: "固定相位的二阶偏导为零，但相位校正项为 −1/(−1)=1。",
      },
    },
    {
      id: "b15",
      title: "非光滑共振峰与局部搜索",
      question: "接触模式改变时，峰顶可能没有零斜率，该怎样定位并验证？",
      intuition:
        "峰左上升、峰右下降。这条几何信息在折角处仍然有用。只有两侧邻点确实靠近同一状态，变号才可能代表真实局部峰。",
      math: String.raw`g=\frac{\mathrm d}{\mathrm d\omega}\frac{\|Pq\|^2}{2}=(Pq)^{\mathsf T} Pq_\omega,\qquad g_- >0>g_+`,
      derive: [
        "PeakSearch.sample 先做定频校正，再解频率灵敏度。P 选择指定自由度及一对谐波系数。harmonic=None 时改看有符号波形最大值。",
        "从预测频率向上坡方向扩大搜索间隔，找到反号区间后用 Brent 缩小范围。区间内每次重解平衡并优先借用最近接受状态。",
        "分别在检查距离和其十分之一处求左右邻点。要有相反的单侧斜率、更低的邻点幅值，以及随距离缩小而趋近峰点的系数。",
        "若近距离斜率差仍超过原差的一半，代码标记为 corner。光滑候选还须满足驻值容差。频率折返附近可用 solve_arc 改沿局部弦坐标搜索单谐波峰。",
      ],
      example:
        "实验 06 的二次谐波峰两侧，半幅值平方对频率的导数约为 +260.59 和 −46.95。改变 check_step，并观察对应的新滑移段。若离散峰来自换支，缩步后的全系数通常难以靠拢。",
      limit:
        "分类阈值是数值诊断。狭窄光滑峰、强噪声与相邻多峰仍会混淆。沿弧的局部极大也不必对应单值频响上的全局最大。",
      cost: "每次试探都涉及平衡校正和灵敏度求解，双尺度验收至少追加四个邻点。沿参数追峰可用相邻工况给出起始预测。",
      sources: ["nhp/analysis/peak_search.py", "nhp/analysis/sensitivity.py"],
      refs: ["docs/algorithms.md", "docs/methods/README.md"],
      casePath: "docs/methods/06_nonsmooth_resonance.ipynb",
      test: "tests/test_peak_search.py",
      quiz: {
        q: "斜率始终从正值跳到负值且幅值连续，何种证据支持折角峰？",
        options: [
          "中心斜率必须精确为零",
          "只需一个小的夹逼区间",
          "双尺度斜率跳跃持续存在，邻点都较低且状态趋近",
        ],
        answer: 2,
        why: "折角的两侧斜率不必趋于同一个数。复核状态连续性可排查不同解支间的跳跃。",
      },
    },
    {
      id: "b16",
      title: "直接追峰与预载寻优",
      question: "怎样改变接头预载，使每次重新求出的共振峰尽量低？",
      intuition:
        "调节预载时，共振频率通常也在漂移。把峰频作为未知量，沿满足平衡和峰值驻点条件的曲线延拓，可免去每个参数点的密集扫频。",
      math: String.raw`R(q,\omega,p)=0,\quad g=(Pq)^{\mathsf T} Pq_\omega=0,\quad \frac{d A_*}{dp}=\frac{(Pq)^{\mathsf T} Pq_p}{A_*}`,
      derive: [
        "从扫频的离散最大值取种子。固定 p 联立校正 q 和 ω，其中 A 为目标谐波系数对的范数。对驻值条件求导需要二阶方向信息。",
        "check_maximum 要求幅值正且曲率负。额外传入 dw 时，还会在两侧定频求解，核对幅值严格下降。",
        "PeakTrack 释放 p，用伪弧长更新 q、ω、p，逐点重验曲率。跨过目标参数时校正到指定截面。",
        "沿峰轨迹，频率漂移乘以零频率斜率，因此局部寻优只需定频偏导。minimum_peak 要求内部候选且参数递增、左右导数由负变正，否则只返回最佳样本及未细化标记。",
      ],
      example:
        "实验 04 对摩擦预载作局部寻优，给出约 410.17 的参数值。取其左右相邻预载，分别重新求峰并比较高度。另对照实验 20，检查固定旧峰频时曲率为什么可能改变符号。",
      limit:
        "尖角、消失的谐波以及多峰高度交叉都需要单独处理。只优化一条局部峰轨迹，无法保证全频窗最坏响应最小。",
      cost: "一次增广校正比单个定频平衡更贵，但沿单条平滑峰轨迹通常可减少频率试点。应统计校正次数、失败重试和二阶作用。",
      sources: ["nhp/analysis/resonance.py", "nhp/local/newton.py", "nhp/continuation/arclength.py"],
      refs: ["docs/algorithms.md", "docs/shroud_pressure.md", "docs/methods/README.md"],
      casePath: "docs/methods/04_resonance.ipynb",
      test: "tests/test_resonance.py",
      quiz: {
        q: "沿光滑峰轨迹求一阶峰值导数时，为何频率漂移项消失？",
        options: ["峰点满足对频率的驻值条件", "峰频在所有工况恒定", "预载不影响刚度"],
        answer: 0,
        why: "对复合函数求导后，频率偏导在该峰处为零。二阶导数一般仍含漂移效应。",
      },
    },
    {
      id: "b17",
      title: "Hill 谱与物理模态筛选",
      question: "离散后出现许多相似特征值，哪几个决定周期轨道是否稳定？",
      intuition:
        "给周期解施加微扰，把它拆为指数包络与周期波形。指数实部描述增长，虚部平移一个整数倍基频后，周期因子可反向平移，物理扰动保持不变。",
      math: String.raw`\delta x=e^{\lambda t}u(\omega t),\qquad (B_0+\lambda B_1+\lambda^2 B_2)v=0,\qquad \mu=e^{\lambda T}`,
      derive: [
        "对于切线由瞬时位移决定的模型，沿已平衡轨道线性化。B₀ 包含动刚度和非线性力 Jacobian。先去掉没有物理运动的直流正弦槽。",
        "用增广向量 (v,λv) 把二次特征值问题线性化，交由 scipy.linalg.eig 求广义谱。一个物理模态可出现多个虚部相差整数倍 ω 的副本。",
        "pick_omega 将实基系数变为正负阶复系数，优先选能量集中在低阶的向量。结合频移差和对齐后的向量重合度去重，选取 2 倍物理自由度个代表。",
        "Stability.solve 按曲线步号取最大实部。超过正阈值判失稳，小于负阈值判稳定，阈值内列为临界，需升阶并与时域变分交叉核验。",
      ],
      example:
        "线性手算 M=1、K=40、C=0.4，增长率为 −0.2。改成 C=−0.4 则为 +0.2。test_analysis.py 同时覆盖零阻尼。实验 03 再检查同频三条非线性轨道中哪一条失稳。",
      limit:
        "有限截断破坏频移副本的精确等价。模态近重时要跟踪向量与跨阶变化。含滑块记忆的力律被显式拒绝，须扩展时域状态。",
      cost: "物理 Fourier 维数为 m=(2H+1)N，线性化后稠密矩阵阶数为 2m。完整谱分解耗时随 m³ 增长，内存约 O(m²)。",
      sources: ["nhp/analysis/stability.py", "nhp/analysis/response.py"],
      refs: ["docs/theory.md", "docs/methods/README.md"],
      casePath: "docs/methods/03_stability.ipynb",
      test: "tests/test_analysis.py",
      quiz: {
        q: "λ 与 λ+iω 为什么可能描述同一扰动？",
        options: [
          "实部相同时所有模态都相等",
          "周期因子可反向移阶，且一个周期后的乘子相同",
          "较高频率的模态均无能量",
        ],
        answer: 1,
        why: "有 exp(iωT)=1。还要检查移阶后特征向量是否重合，避免误删真正独立的模态。",
      },
    },
    {
      id: "b18",
      title: "Hill 指数的左右特征向量导数",
      question: "改变结构参数时，为什么只对矩阵的显式参数项求导会漏掉稳定性变化？",
      intuition:
        "外力和非线性参数会先移动平衡轨道，再改变轨道上的切线。广义特征值对参数的全导数必须把这条间接路径算进去。",
      math: String.raw`Ar=\lambda Br,\qquad \lambda_p=\frac{\ell^{\mathrm H}(A_p-\lambda B_p)r}{\ell^{\mathrm H}Br}`,
      derive: [
        "设 λ 为简单特征值。对广义特征方程求导并左乘共轭左特征向量，含有右向量导数的两项相消。",
        "沿原平衡分支求 X 的参数导数，用非线性力的二阶方向收缩补足 B₀ 的总变化。若参数是频率，还要包含频变载荷和 B₁ 的导数。",
        "StabilitySolver.solve_sensitive 在质量固定的实现中处理右侧广义矩阵不变的情形。用 np.vdot 完成复共轭内积。",
        "核对分母相对向量范数的大小。重新求解前后两个参数点，匹配同一物理模态，再用中心差分检查实部和虚部。",
      ],
      example:
        "测试用不平衡力随 ω² 增长的立方振子，M=1、C=0.4、K=40、立方刚度 2。在 4 rad/s 左右各偏移 10⁻⁴，重解平衡后取正虚部代表。论文算例还可比较不同力律参数的导数。",
      limit:
        "近重特征值、接触序列改变及临界模态换序会破坏简单根公式。最大增长率即使由两条光滑模态给出，也可能出现折角。",
      cost: "需要左右特征向量和一组平衡灵敏度。完整稠密求谱仍是主要成本，对多参数研究可考虑在同一点复用已求出的特征基。",
      sources: ["nhp/analysis/stability.py", "nhp/analysis/sensitivity.py"],
      refs: ["docs/derivatives.md", "docs/theory.md"],
      casePath: "papers/2017_stability_sensitivity/run.py",
      test: "tests/test_analysis.py",
      quiz: {
        q: "分母的模相对于左右向量尺度非常小时，哪种处理更可靠？",
        options: ["只保留特征值实部", "直接将分母截断到 1", "标记导数病态，并复核模态间距与数值精度"],
        answer: 2,
        why: "近乎正交的左右向量使标量导数对扰动高度敏感。更换归一化无法消除内在的病态性。",
      },
    },
    {
      id: "b19",
      title: "分段解析传播与周期打靶",
      question: "如何用另一条计算路线复核谐波平衡得到的接触边界？",
      intuition:
        "给定每次接触和开离的时刻，单自由度法向振动的每一段都可能是线性仿射系统。先写出每段精确解，再把未知事件时刻、初始状态和周期闭合放进同一组方程。",
      math: String.raw`y(t)=y_p(\phi+\omega t)+e^{At}\big[y(0)-y_p(\phi)\big],\quad A=\begin{bmatrix}0&1\\-k&-c\end{bmatrix}`,
      derive: [
        "在单位质量段令 y=(x,v)。对正弦驱动，特解复幅值取 −iF/(k−ω²+icω)，位移再加直流项 bias/k。导数给物理速度。",
        "linear_segment 对欠阻尼情况构造实转移矩阵，衰减率 c/2、阻尼振频 √(k−c²/4)。每段初始相位承接前一段末相位。",
        "以开闭边界处的位置和速度拼接，闭合时把周期末状态减去初态。checked_root 调用 scipy.optimize.root 后重算所有匹配残差。",
        "逐段检查接触不等式和方向，另选小扰动初态，用 solve_ivp 积分核对转移矩阵。wave 的导数是相位导数，转成物理速度须乘 ω。",
      ],
      example:
        "demo/contact_boundary.py 的法向闭合段刚度为 80+kᵧ，开离段为 80，阻尼为 0.4。若闭合相位为 π/2，闭合时间为 π/(2ω)，另一段为 3π/(2ω)。把段长与实际事件角度逐项对应。",
      limit:
        "linear_segment 只覆盖欠阻尼且排除无阻尼精确共振。段长为负、段内额外过零或错误的事件排列都能让形式闭合失去物理意义。",
      cost: "固定事件数时，每次残差评估只需少量二阶状态传播。增加未知切换点会增大匹配系统，事件顺序存疑时还要试验不同分段。",
      sources: ["nhp/shooting.py"],
      refs: ["docs/contact_survey.md", "docs/normal_shooting.md"],
      casePath: "demo/contact_boundary.py",
      test: "tests/test_shooting.py",
      quiz: {
        q: "wave(q,θ,1) 返回相位导数，如何换成时间导数？",
        options: ["除以角频率", "乘以角频率", "加上直流位移"],
        answer: 1,
        why: "由于 θ=ωt，链式法则给出 dx/dt=ω dx/dθ。",
      },
    },
    {
      id: "b20",
      title: "接触周期功与未解析力",
      question: "一个周期的净功正好为零，能否证明各阶谐波都满足能量平衡？",
      intuition:
        "不同频率之间可以交换能量。相反符号的误差加总后会相消。既要看逐阶功，也要检查保留带外的力以及接触峰值。",
      math: String.raw`W_h=\pi h\,\operatorname{Im}(\overline{d_h}F_h),\qquad E_{\rm tail}^2=\frac1{2\pi}\int_0^{2\pi}(F-F_H)^2\,d\theta`,
      derive: [
        "取实运动的复幅值 a−ib。将一个周期内的恢复力乘位移微分积分，谐波正交性消去不同阶交叉项，直流不做功。",
        "harmonic_work 逐谐波逐方向返回有符号功。各项相加得到周期功，再除以周期得到平均功率。",
        "contact_cycle 在事件段内检查端点和驻相位，计算总法向峰值、切向峰值、开离和滑移比例。仍处在开离区的试算法向力极值也用于评估擦边余量。",
        "将每段力与截断投影之差平方后积分。若区间矩计算有严重相消，改用 Gauss 求积直接累加非负误差平方。",
      ],
      example:
        "test_contact_cycle.py 给出 d=(1,1,−2i)、F=(7,i,−0.25)。逐阶功是 0、π、−π。净功为零时两条非零谐波的贡献依然存在。用 contact_order.py 对照 work_defect 和 harmonic_defect。",
      limit:
        "尾部力均方根量化给定位移上的力投影误差。要判断位移影响，还要看带外动柔度，尤其是弱阻尼共振附近。",
      cost: "直接在很多相位计算高阶序列需要大量基函数。实现对大批量点在邻近 FFT 网格做局部 Taylor 展开，避免构造巨大的相位乘谐波阵列。",
      sources: ["nhp/analysis/contact_cycle.py"],
      refs: ["docs/contact_discovery.md", "docs/contact_survey.md"],
      casePath: "research/sparse_solvers/contact_order.py",
      test: "tests/test_contact_cycle.py",
      quiz: {
        q: "将时间原点移动相位 φ，位移和力同时平移，逐阶功有什么变化？",
        options: ["保持不变", "相位移动使周期功加倍", "高次贡献全部为零"],
        answer: 0,
        why: "复幅值都乘以相同的相位因子，位移共轭与力的乘积消去了该因子。",
      },
    },
    {
      id: "b21",
      title: "规定运动的摩擦时程重放",
      question: "两次计算的耗能完全一致，为什么仍可能漏掉整个接触段？",
      intuition:
        "在给定 Fourier 位移上重新逐步更新摩擦弹簧，能独立检查事件投影。只有在采样捕捉到狭窄的闭合弧时，围绕开闭边界的加密才会开始。",
      math: String.raw`N_j=\max(0,P+k_y y_j),\qquad T_j=\operatorname{clip}(T_{j-1}+k_x\Delta x_{\rm closed},-\mu N_j,\mu N_j)`,
      derive: [
        "从移相等距网格开始，用逆 FFT 恢复运动，选择试算法向力最小的开离样本作为初始截面。此处切向记忆清零。",
        "跨越接触边界的弦只保留受压比例对应的切向增量。极短弦使用半角差公式，避免两个近等位移相减丢失精度。",
        "每轮对已见切换和相邻区间二分。turn_levels 还会在法向试力或屈服余量的极值附近加密，以发现两端同号的短窗。",
        "指定 resolution 后还要看局部网格跨度、连续两轮的事件相位和相对时长变化。更换起始网格及 offset，再和连续事件法比对。",
      ],
      example:
        "回归例取单位法向刚度、零预载，y=cos θ−cos(0.001)，接触宽度只有 0.002 rad。32 点且偏移半格时，单靠切换加密完全漏检。加入 8 轮极值探查可恢复两条边界。切向输入为零，两次耗能都为零。实验 12 可对照自由积分漏检的另一种机制。",
      limit:
        "replay_contact 要求周期内存在能被采到的开离区。它检验给定位移下的力律，无法单独验证自由响应的平衡或稳定性。",
      cost: "初始等距重构可用 FFT，后续只处理局部新增相位。每次重新遍历历史仍有顺序依赖，记录总访问量和最终样本数才便于比较。",
      sources: ["nhp/analysis/contact_replay.py", "nhp/analysis/contact_order.py"],
      refs: ["docs/contact_replay.md", "docs/friction_replay.md"],
      casePath: "docs/methods/12_event_replay.ipynb",
      test: "tests/test_contact_replay.py",
      quiz: {
        q: "开始时没有任何样本落在短接触内，只加密已见切换会怎样？",
        options: ["必然在第二轮发现接触", "只要把最大层数设大就能保证发现", "可能没有任何区间触发加密"],
        answer: 2,
        why: "缺少可观测切换时，局部二分没有起点。极值探针、不同偏移和独立事件检测可提供额外证据。",
      },
    },
    {
      id: "b22",
      title: "自适应选阶与共振探针",
      question: "H1、H3、H5 连续相互吻合，哪个物理机制仍可能推翻停阶决定？",
      intuition:
        "高阶反力虽小，若遗漏频率靠近弱阻尼模态，动柔度就会把它放大。跨阶一致性只覆盖已经进入方程的频带。停阶前向外再试探一段，并以接触事件衡量影响。",
      math: String.raw`H_{\rm probe}=\max(H+p,P),\qquad P=\left\lceil\frac{\omega_{\max}}{\Omega}\right\rceil,\qquad e_d=\max_j\frac{|d_j-\hat d_j|}{\max(d_j,\hat d_j)}`,
      derive: [
        "AdaptiveContact 在每个候选 H 重新求平衡。对齐周期内的事件序列，只允许循环重排，保留相对激振的物理相位。dⱼ 表示每段持续相位。",
        "比较全系数、各方向去均值运动、每段相位和时长、峰值及耗能。可选擦边判据用驻点余量与其跨阶漂移作比较。",
        "达到连续确认次数后，在更高阶重投影，用相同切线做两次试修正。若预测残差和周期量检查不合格便继续升阶。探针不替代正式求解。",
        "把 Ω 取为实际 Fourier 基频。两周期轨道允许平移一个激振周期，并可用奇次弱信号尺度检查全部系数漂移。若跳过失败阶次，后续需重建确认链。",
      ],
      example:
        "实验 10 的法向模态位于第七谐波。H5 平衡残差很小，接触时长误差仍约 4.23%。向前试两阶后继续解到 H11。若已知频率上界为 57.5 rad/s、基频为 1.25 rad/s，应把绝对探测阶设到至少 46。",
      limit:
        "两阶也可能同时漏掉整段接触。已知模态带宽可能忽视非线性频移，探针通过仍建议用独立时域积分核验临界工况。",
      cost: "更宽探针需要额外频率块和切线作用，可复用已有因子。比较策略时分别列出正式平衡阶数、探测带宽和分解次数。",
      sources: ["nhp/analysis/contact_order.py", "nhp/analysis/contact_cycle.py"],
      refs: ["docs/contact_survey.md", "docs/contact_adaptive.md"],
      casePath: "docs/methods/10_omitted_resonance.ipynb",
      test: "tests/test_adaptive_contact.py",
      quiz: {
        q: "激励为 2.5 rad/s，响应基底取两倍激励周期，要覆盖 57.5 rad/s 应取哪一阶？",
        options: ["23", "46", "12"],
        answer: 1,
        why: "两周期基频只有 1.25 rad/s。除以激励角频率只会得到实际所需阶数的一半。",
      },
    },
    {
      id: "b23",
      title: "单切向接触的分块 Floquet 映射",
      question: "切向受法向压力影响，为什么有时只求两个小矩阵就能算稳定性？",
      intuition:
        "若法向运动不受切向反馈，变分方程按两轴排列后具有块三角结构。耦合会影响模态形状，但机械乘子由两个对角块决定。粘着段还要记住入段时的切向位移。",
      math: String.raw`\Phi=\begin{bmatrix}\Phi_x&*\\0&\Phi_y\end{bmatrix},\quad \Phi_j=F_{j,m}\cdots F_{j,1},\quad \sigma=\frac{\log\rho(\Phi)}{T}`,
      derive: [
        "从事件型两轴摩擦轨道重建每段持续角，除以角频率得到物理时间。闭合法向段加入法向刚度，开离段只保留支承。",
        "切向粘着增量为 kₓ(δx−δx_entry)。为此增加段内常量状态存入段位移扰动，传播后取回机械两行。",
        "用 scipy.linalg.expm 求段转移矩阵，按时间由右向左相乘。contact_growth 只要求谱半径，contact_modes 另求各轴模态和参数导数。",
        "参数改变也会移动开闭和粘滑时刻。段导数包括时长变动和刚度显式导数，后者用矩阵指数的 Fréchet 导数计算。",
      ],
      example:
        "全开极限的回归模型取预载 −1200，两轴增长率回到 −0.2。预载 4000 的永久粘着对照会被拒绝，因为每周期不再重置滑块记忆。运行接触灵敏度示例，对照带记忆的返回矩阵与频域近似。",
      limit:
        "限于两自由度、对角 M/C/K、单向法向耦合，且存在滑移或分离。contact_modes 还要求正预载及可分辨的非零简单乘子。",
      cost: "每段只传播小型矩阵，随事件数线性增长。模态导数还要先解平衡响应导数，常占更大开销。",
      sources: ["nhp/analysis/contact_stability.py", "nhp/analysis/sensitivity.py"],
      refs: ["docs/theory.md", "docs/derivatives.md"],
      casePath: "demo/contact_sensitivity.py",
      test: "tests/test_contact_flow.py",
      quiz: {
        q: "忽略块三角矩阵中的非对角耦合，可以直接获得什么？",
        options: ["两个对角块的特征值并集", "全部耦合特征向量", "所有双切向模型的稳定性"],
        answer: 0,
        why: "块三角行列式可分解，所以特征值由对角块确定。特征向量通常依赖耦合项。",
      },
    },
    {
      id: "b24",
      title: "双切向摩擦记忆与可观测性",
      question: "测得的切力几乎不变化，是否说明接头已忘记初始状态？",
      intuition:
        "固定接头运动，只扰动切向偏置。记忆可能被滑移耗散、被分离清零，也可能完整保留却落在当前传感量的盲区。把周期映射与观测映射分开，才能区分这些情况。",
      math: String.raw`\delta c_{n+1}=M\delta c_n,\quad \delta\widehat T_n=C\delta c_n,\quad \mathcal O=\begin{bmatrix}C\\ CM\end{bmatrix}`,
      derive: [
        "memory 接受三行力单位的系数，分别为不含预载的法向压缩和两个切向分量。在给定运动上重建连续接触史。",
        "严格全粘时偏置保持不变，M 为单位阵。若每周发生真实分离，在开离段内选取截面，偏置被清零，M 为零阵。",
        "入滑时去掉摩擦圆径向扰动。滑移段将横向扰动乘以指数衰减因子，跟随圆切向旋转，并把力变化投影到各谐波。",
        "observed_rank 取两个周期的观测矩阵秩。尝试只保留一个切向分量或删掉直流，检查尚有几个初始方向能被辨识。",
      ],
      example:
        "test_jenkins_memory.py 的全粘例保留两轴直流时观测秩为 2，只测一个分量为 1，去掉直流后为 0，记忆矩阵一直是单位阵。再看 jenkins_feedback.py，压力反馈会改变耦合结构的稳定性。",
      limit:
        "给定位移时得到的记忆谱只描述局部扰动。恢复结构动力反馈后必须求新的耦合返回矩阵。切换点擦边或截面压在入滑时刻时需另选截面。",
      cost: "记忆本身只有二维，谱和秩求解很小。主要成本在连续滑移史、薄衰减层求积和切力系数投影。",
      sources: ["nhp/analysis/jenkins_memory.py"],
      refs: ["docs/jenkins_memory.md", "docs/jenkins_variation.md"],
      casePath: "papers/2018_instability_boundary/jenkins_feedback.py",
      test: "tests/test_jenkins_memory.py",
      quiz: {
        q: "全粘且去掉所有直流观测后，观测秩为零说明什么？",
        options: ["初始偏置已消失", "结构一定渐近稳定", "当前观测对静态偏置不敏感"],
        answer: 2,
        why: "全粘使偏置常量一直保留，只有剔除掉的直流项携带这部分信息。",
      },
    },
    {
      id: "b25",
      title: "混合周期射击与入滑盐跃",
      question: "周期位移已经闭合，为什么漏掉一次入滑投影就可能把稳定算成失稳？",
      intuition:
        "两个邻近初态通常在不同的相位进入滑移。把两条轨道拉回同一观察相位比较时，偏置扰动需要一次投影。状态连续并不能保证变分也连续。",
      math: String.raw`h=\|T\|-R,\quad \delta\theta_s=-\delta h^-/\lambda,\quad \delta c^+=\delta c^- -u\,\delta h^-,\quad (I-\Phi)\Delta y=P(y)-y`,
      derive: [
        "在正压双切向模型中以相位积分模态位移、相位速度和滑块偏置 c。切力 T=E+c，R 为摩擦圆半径，u 为切力单位方向。",
        "入滑时粘着侧穿越速度 λ=uᵀE′−R′ 为正。因切换时间漂移，入滑后的变分必须满足 uᵀδT=δR。Variation.entry 同时投影所有初值方向。",
        "Variation.slide 在滑移段传播切向旋转和偏置变分。释放时滑移速率归零，偏置速度连续，无需重复入滑投影。",
        "Cycle.shoot 用周期映射 P 和导数 Φ 校正闭合误差，检查每个接头的滑移段数与射击矩阵的最小奇异值。再与扰动初态的直接积分对照。",
      ],
      example:
        "解析回归例开启入滑投影时最大乘子模约 0.20858，故意移除投影后变为 2.06273，而两次闭合误差都小于 10⁻¹⁰。八叶盘示例的受限波数子空间也出现 1.092895 到 0.981972 的判定翻转。",
      limit:
        "这里要求正压、正规横穿和可重复的滑移拓扑。永久粘着会留下自由记忆。八叶盘示例仅考察周向波数 0 与 4 组成的扰动子空间。",
      cost: "若扩展状态维数为 n，传播完整初值变分需要 n² 个附加量，射击校正还需稠密分解。批量更新事件投影能避免逐列重复定位事件。",
      sources: ["nhp/analysis/jenkins_cycle.py"],
      refs: ["docs/jenkins_cycle.md"],
      casePath: "papers/2018_instability_boundary/jenkins_modes.py",
      test: "tests/test_jenkins_cycle.py",
      quiz: {
        q: "射击闭合误差很小，仍能因什么原因得到错误的最大乘子？",
        options: ["输出相位点太多", "变分遗漏了事件时刻移动引起的跳跃", "调用了矩阵乘法"],
        answer: 1,
        why: "闭合检查的是原轨道，乘子来自轨道对初态的导数。后者还依赖切换时间的变化。",
      },
    },
    {
      id: "b26",
      title: "倍周期切支与多点打靶",
      question: "激励始终为 106 Hz，怎样找到 53 Hz 或 26.5 Hz 的响应并避免重复计数？",
      intuition:
        "周期映射的简单乘子穿过 −1 时，某个扰动每隔一个基准周期变号。以相反方向扰动相邻两个打靶点，再约束交替量，可以把试探解从重复的短周期轨道上分离出来。",
      math: String.raw`P(a,\eta)-b=0,\quad P(b,\eta)-a=0,\quad v^{\mathsf T}(a-b)=2\epsilon,\quad \Phi_{2T}=\Phi_b\Phi_a`,
      derive: [
        "沿单周期分支定位简单翻转事件。对 Φ+I 取近零右奇异向量 v，以 x*±εv 预测两个打靶点，释放对数刚度 η 并约束投影差。",
        "每段都积分一个激励周期 T，检查状态、速度和事件拼接。两段闭合后恢复伪弧长延拓。交换 a 与 b 等价于延时 T，只计一条轨道。",
        "在双周期支再遇翻转时，取双段乘积加单位阵的近零方向 v，令 w=Φₐv。用 (v,w,−v,−w) 构造四段反对称预测，排除重复的两段解。",
        "对四个起点做循环移位匹配并拒绝更短周期。用独立的 4T 连续积分逐个核对拼接点，稳定性取整段有序转移矩阵乘积的谱。",
      ],
      example:
        "三自由度无摩擦双斑块例以 106 Hz 加载，2T 基底下外载占第 2 阶，4T 基底下占第 4 阶。据双周期方法页，在法向刚度 192 N/μm 的已追踪截面有三条不同的双周期响应。进一步检查有无半频分量，以及相邻两周期状态是否真的不同。",
      limit:
        "单个 −1 乘子穿越只提供切支线索。分支方向、区间和稳定性都要实际校正。一个激励周期内发生四次接触，也不意味着响应周期等于 4T。",
      cost: "三自由度机械状态每段有 6 个未知量，四段共 24 个，另加对数刚度。各段可独立积分后统一组装块循环 Jacobian，避免长时间误差在一次试算中连续放大。",
      sources: ["nhp/continuation/section.py"],
      refs: ["docs/period_doubling.md", "docs/period_four.md"],
      casePath: "papers/2003_friction_interface/period_doubling.py",
      test: "tests/test_period_doubling.py",
      quiz: {
        q: "只要求 P(P(a))=a，为什么不足以证明找到了真正的双周期响应？",
        options: ["所有单周期不动点也满足该式", "公式排除了所有单周期解", "频率必须先除以四"],
        answer: 0,
        why: "还须排除 P(a)=a，并把相差一个激励周期的两种截面表示视作同一轨道。",
      },
    },
  ],
);
