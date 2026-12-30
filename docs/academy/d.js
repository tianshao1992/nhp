window.COURSE.push(
  ...[
    {
      id: "d01",
      title: "方程编号与稀疏矩阵导入",
      question: "质量矩阵少了一行，怎样判断缺的是方程还是零项？",
      intuition:
        "把同一物理自由度当作三张表的主键。只看矩阵大小，无法辨别载荷是否加到了正确的节点。先固定方程顺序，才能谈对称性、质量和固有频率。",
      math: String.raw`A' = P^{\mathsf T} A P,\quad b'=P^{\mathsf T} b,\quad u=P u',\quad A\in\{M,C,K\}`,
      derive: [
        "read_abaqus 对五列文件先收集各矩阵的节点与分量并集，保留负的内部节点号。默认对标签排序，重复三元组在 CSR 装配时相加。",
        "三列坐标文件按从 1 开始的方程号读取。若所有文件都省去末尾的全零行，要用 size 或 dofs 明示维数。",
        "read_ansys 保留求解器的方程顺序，把 Fortran 的 D 指数转换后交给 scipy.io.mmread。对称 MMF 已由库展开。Abaqus 半存储则按选定顺序只镜像严格三角部分。",
        "给定同一物理载荷，按上式对算子和载荷同时置换，再把解还原。比较物理测点位移和外力功。",
      ],
      example:
        "test_abaqus 中节点 21 的第 2 分量有两条质量贡献，1.2 与 0.8 相加得 2。另两个标签仅在刚度或阻尼中出现，故最终质量对角为 (0,0,2)。对照 test_ansys 的 4.0D+01，读取值应为 40。",
      limit:
        "这些适配器接收实数已组装矩阵。缺省阻尼得到零矩阵。输入前仍须确认单位、约束和生成工步一致。不要将一般非对称阻尼强行镜像。",
      cost: "三元组空间随记录数线性增长。共享索引只需每个标签一项，默认排序约需 O(n log n)。",
      sources: ["nhp/fem/abaqus.py", "nhp/fem/ansys.py", "nhp/fem/matrices.py"],
      refs: ["docs/fem.md"],
      casePath: "research/blade_contact/modes.py",
      test: "tests/test_abaqus.py",
      quiz: {
        q: "一份对称 MMF 已经用 mmread 读完，此时应如何处理非对角项？",
        options: ["再加转置", "沿用已展开的矩阵", "统一减半"],
        answer: 1,
        why: "再次叠加会重复计入耦合刚度。先检查 MMF 头的对称标识和求解器给出的行映射。",
      },
    },
    {
      id: "d02",
      title: "T4 单元与一致质量",
      question: "怎样用一个四面体同时检查装配的质量、剪切和拉伸项？",
      intuition:
        "在单元内给定一个仿射位移场，线性形函数会精确复制它。应变常量让连续体能量成为独立标尺，还能把剪切应变的二倍因子错误暴露出来。",
      math: String.raw`K_e=\int_{\Omega_e}B^\mathsf T D B\,dV,\qquad M_e=\frac{\rho V}{20}(I_4+\mathbf1\mathbf1^\mathsf T)\otimes I_3`,
      derive: [
        String.raw`取边向量组成雅可比矩阵。若 $\det J\le0$ 则拒绝此连接顺序。正向单元体积为 $\det J/6$。`,
        String.raw`由 $\mu=E/[2(1+\nu)]$ 与 $\lambda=2\mu\nu/(1-2\nu)$ 得各向同性本构。形函数梯度给出应变矩阵 $B$，积分质量要保留二次项 $N_iN_j$。`,
        "assemble_t4 在 CPU 上用 scikit-fem 的 ElementTetP1 与 ElementVector 组装。选择 Warp 时也返回主机上的双精度 CSR，节点内按 xyz 排列。",
        String.raw`先检查三种平移与三种小转动使 $Ku\approx0$，再用非刚体场比较 $u^\mathsf T K u=2U$。最后施加支承。`,
      ],
      example:
        "test_fem_assembly 的单位轴四面体体积为 1/6，密度 6，两项 Lamé 常数均为 4。质量块对角为 0.1、非对角为 0.05。令 x 方向位移等于坐标 x，二倍应变能为 12/6=2。改为 y 方向位移等于 x，则为 4/6。",
      limit:
        "适用三维小应变各向同性实体。泊松比趋于 0.5 时，低阶位移单元可能体积锁死，能量单测通过仍需评估网格偏差。",
      cost: "每个单元有 12 个局部自由度。固定阶下局部积分工作与单元数成正比，重复索引的合并及数据搬运另计。",
      sources: ["nhp/fem/assembly.py"],
      refs: ["docs/fem.md", "docs/warp_t4.md"],
      casePath: "research/cuda_fem/benchmark.py",
      test: "tests/test_fem_assembly.py",
      quiz: {
        q: "这个单位轴 T4 沿单个方向平移 1，质量二次型是多少？",
        options: ["0", "1/6", "1"],
        answer: 2,
        why: "每行质量和为 1/4，四个节点的平移质量和等于密度乘体积。",
      },
    },
    {
      id: "d03",
      title: "H8 积分与接触面加密",
      question: "加密后，原来能分离的两张接触面为什么可能被焊死？",
      intuition:
        "两个节点坐标相等时，它们仍可携带独立位移。构造细网格要继承父网格的连接关系，才能保留真实的接触开闭。",
      math: String.raw`N_a(\xi,\eta,\zeta)=\tfrac18(1+\xi_a\xi)(1+\eta_a\eta)(1+\zeta_a\zeta),\qquad x_f=\sum_a N_a x_a`,
      derive: [
        String.raw`assemble_h8 接受 C3D8 次序，在各方向 $\pm1/\sqrt3$ 的八个积分点检查雅可比符号。映射到 scikit-fem 时只调整局部节点次序。`,
        String.raw`refine_h8 将每条参考边分为 $s$ 段。子节点坐标的插值权重写成分母统一为 $s^3$ 的有理数。`,
        "对非零权重构成的父节点号与整数分子配对排序。公共面的局部顺序可以相反，拓扑一致时仍生成相同索引，独立接触面保持两套索引。",
        "只有全部支撑角点都在指定节点集内，新节点才继承该标签。检查两侧交集、边界标签、总质量，再比较细化前后的峰频和接触面积。",
      ],
      example:
        "test_shroud_refinement 的两个相连方块各三等分，得到 54 个单元、7×4×4=112 个节点和 16 个共享面节点。改用两套独立父节点后各二等分，得到 54 个节点，虽只有 45 个不同坐标，仍不能合并。",
      limit: "需要共形 H8 父网格。积分点处的正雅可比只覆盖受检位置，严重畸变还要做额外质量评估。",
      cost: "每个父单元产生 s³ 个子单元和 (s+1)³ 个候选节点。细化使装配量和分解填充都增加。",
      sources: ["nhp/fem/assembly.py", "nhp/fem/refinement.py"],
      refs: ["docs/disk_refinement.md", "docs/shroud_patches.md"],
      casePath: "papers/geometry.py",
      test: "tests/test_shroud_refinement.py",
      quiz: {
        q: "两个相贴但不连接的面，细化时应按什么判定共享节点？",
        options: ["父节点编号和插值权重", "三维坐标的距离", "材料常数"],
        answer: 0,
        why: "独立面可有完全相同的位置和材料，却须允许不同位移。",
      },
    },
    {
      id: "d04",
      title: "约束消元与 Galerkin 投影",
      question: "为什么降低物理自由度之前，要先确定载荷和测点怎样随基底变换？",
      intuition:
        "降阶用少量坐标描述位移，同时要求在允许的虚位移上保持功平衡。一个基底既决定能看见哪些运动，也决定哪些外力能进入方程。",
      math: String.raw`u=Vq,\quad V^\mathsf T(MV\ddot q+CV\dot q+KVq-f)=0,\quad y=HVq`,
      derive: [
        "先用 FEMatrices.restrict(free) 保留指定顺序的自由行列。被移除的自由度默认是零位移约束。有支座输入时须另行移项。",
        String.raw`将试探位移 $Vq$ 代入，左乘 $V^\mathsf T$。FEMatrices.project 同时投影三个实算子，投影坐标不沿用原来的节点标签。`,
        String.raw`外力映射为 $V^\mathsf T f$，接触读取 $BVq$，接触反力回传为 $V^\mathsf T B^\mathsf T F$。用这对互伴映射检验功是否一致。`,
        "投影后再调用 to_model 转为稠密 HB 模型。回代全阶方程，区分投影残差和被舍弃方向上的残差。",
      ],
      example:
        "取两自由度单位质量，刚度对角为 2、6，基向量为 (1,1)。降阶质量为 2、刚度为 8。施加 (1,−1) 时投影载荷为零，静态降阶位移为零，但全阶位移是 (1/2,−1/6)。把遗漏方向加入基底后复查。",
      limit:
        "project 只接受实基。使用复行波要单独处理共轭转置。to_model 的单矩阵字节上限无法涵盖整个 HB 求解过程。",
      cost: "n 行 r 列稠密基需 8nr 字节。单个实矩阵投影约需 O(nnz(A)r+nr²) 运算。一个 r 阶稠密矩阵占 8r² 字节。",
      sources: ["nhp/fem/matrices.py"],
      refs: ["docs/fem.md", "docs/architecture.md"],
      casePath: "papers/2010_reduced_frf/run.py",
      test: "tests/test_fem.py",
      quiz: {
        q: "静力投影方程完全平衡，哪一项必然成立？",
        options: ["全阶残差为零", "全阶残差与试探空间正交", "每个测点误差为零"],
        answer: 1,
        why: "Galerkin 条件只在基底张成的方向上强制零虚功。",
      },
    },
    {
      id: "d05",
      title: "稀疏直接法与 PARDISO 复用",
      question: "一百个频点，每个频点有八列载荷，哪些工作可以只做一次？",
      intuition:
        "矩阵的非零图决定消元可能带来的新连接。系数决定消元的数值，载荷则只进入最后的回代。把三种变化分开，才能判断复用边界。",
      math: String.raw`P^\mathsf T A P=LL^\mathsf T,\qquad L Y=P^\mathsf T B,\quad L^\mathsf T U=Y,\quad X=PU`,
      derive: [
        "实对称正定系统可按上式理解 Cholesky 消元。pardiso_sequence 接收完整双精度 CSR，检查对称性后保留上三角。复数一般系统保留双侧条目并使用一般分解。",
        "阶段 11 做排序和符号分析，阶段 22 做数值分解，阶段 33 接受列主序多右端。上下文结束时阶段 −1 释放资源。",
        "同一矩阵的后续载荷直接调用 solve。若系数改变，用 solve.refactor 检查 CSR 模式并重做阶段 22。耦合恰好为零时也要保留对应的结构位置。",
        "用原矩阵逐列回代。对复数伴随问题区分 trans='T' 与 'H'。估算内存可先用 pardiso_memory，其符号阶段不能证明矩阵正定。",
      ],
      example:
        "理想化的 100 个同模式矩阵、每个八列载荷，按块提交可用 1 次分析、100 次分解、100 次块回代。若两个频点之间只换了载荷，还能省一次分解。用 sequence_benchmark 对照重复建因子和复用分析的总成本。",
      limit:
        "须配置匹配的 oneMKL LP64 运行库及 MKL_RT，句柄归创建线程所有。该接口拒绝复数分解中受扰动的主元。重分解失败后要重新打开上下文，不沿用旧因子。",
      cost: "分解受填充支配。实 SPD 的每列回代约 O(nnz(L))。内存预估取分析峰值和保留区加数值区的较大者，不含调用者缓冲。",
      sources: ["nhp/fem/_pardiso.py", "nhp/fem/_symmetry.py"],
      refs: ["docs/fem.md", "docs/reuse_and_checks.md"],
      casePath: "research/sparse_solvers/sequence_benchmark.py",
      test: "tests/test_pardiso.py",
      quiz: {
        q: "非零位置相同但刚度值改变，通常可保留什么？",
        options: ["符号分析", "上一步的数值因子", "上一步的位移作为精确解"],
        answer: 0,
        why: "更新系数会改变消元乘子。模式相同允许保留结构分析，仍须重分解。",
      },
    },
    {
      id: "d06",
      title: "cuDSS 的设备工作区与批量回代",
      question: "怎样在 GPU 上兼顾单列特征迭代和多列端口求解？",
      intuition:
        "描述符描述数组的地址、形状和布局。让不同列宽共享一片稳定的显存，同一个因子便能服务不同的右端，减少重新分析和配置开销。",
      math: String.raw`A X=B,\quad B\in\mathbb R^{n\times w},\qquad S_{B,X}=2\cdot8nw\ \mathrm{bytes}`,
      derive: [
        "cudss_sequence(first,width=w) 将主机上的实 SPD 全量 float64 CSR 规范化，合并重复项但保留结构零。通过 CuPy 把指针、列号和数值传至当前 GPU。",
        "利用 nvmath 绑定建立 cuDSS 句柄，将其绑定到当前流。为宽度 1 与 w 建立列主序描述符，共享 rhs 和 out 两块数组。",
        "分析与分解完成后可交替提交一列和整块。换系数时先核对稀疏模式，再向原显存地址更新数值并重新分解。同步后检查 INFO，并用原始矩阵核实每列残差。",
        "比较时把初次分析、数值分解、主机往返、重复回代分别计时，再给出同一工作量的端到端耗时。",
      ],
      example:
        "设 n=100000、w=8，输入输出工作区共 12,800,000 字节，尚未计入稀疏因子。若最后只剩三列，可仿照 solve_layers 将尾块补零到八列，取前三列。直接传三列不符合这个接口的描述符约定。",
      limit:
        "此封装只支持单 GPU 上的实 SPD 系统，要求同一线程和设备。配置了 CUDA 也不能据此求一般复动刚度。设备更新或求解失败后需要重建序列。",
      cost: "固定因子可摊薄分析成本。每次 w 列主机接口的载荷上传和结果下载总量约 16nw 字节。并行收益取决于填充、列宽和带宽。",
      sources: ["nhp/fem/_cudss.py", "nhp/fem/layers.py"],
      refs: ["docs/reuse_and_checks.md", "docs/fem.md"],
      casePath: "research/sparse_solvers/sequence_benchmark.py",
      test: "tests/test_cudss_sequence.py",
      quiz: {
        q: "width=8 时怎样提交三个新右端？",
        options: ["直接传 n×3 主机数组", "把列号改成三列", "补成八列再取前三列"],
        answer: 2,
        why: "此实现只为单列和整块建立稠密描述符。补零不会改变原三列的线性方程。",
      },
    },
    {
      id: "d07",
      title: "PCG 的双残差停止条件",
      question: "相对残差只有十亿分之一，为什么迭代器仍拒绝停止？",
      intuition:
        "一个大刚度方向足以遮蔽软方程上的不平衡。PCG 沿共轭方向降低能量，每次验收还要独立检查原单位与对角归一化后的方程。",
      math: String.raw`\alpha_k=\frac{r_k^\mathsf T z_k}{p_k^\mathsf T A p_k},\qquad \eta=\frac{\|r\|_2}{\|b\|_2},\quad \eta_D=\frac{\|D^{-1/2}r\|_2}{\|D^{-1/2}b\|_2}`,
      derive: [
        String.raw`设 $A$ 实对称正定，$D=\operatorname{diag}(A)$。取残差 $r=b-Ax$，用固定线性正定预条件器算 $z$，首方向 $p=z$。`,
        String.raw`对能量 $\tfrac12 x^\mathsf T A x-b^\mathsf T x$ 沿 $p$ 做线搜索。更新 $x\gets x+\alpha p$、$r\gets r-\alpha Ap$。若曲率非正，检查支承和预条件器。`,
        String.raw`令 $\rho=r^\mathsf T z$，下一方向为 $z_{\rm new}+(\rho_{\rm new}/\rho)p$。小的递推残差只触发验收。`,
        "PCG.solve 在主机上用原矩阵回代。对可能改变停止结论的舍入误差重算缺陷，双指标未过时从真实缺陷重新启动。读取 converged 和 restarts。",
      ],
      example:
        "test_pcg 取刚度的两行分别为 (10¹²,10³)、(10³,1)，载荷为 (10¹²,0)。零初值配 Jacobi，一步到 (1,0)，残差为 (0,−10³)。原相对值 10⁻⁹，缩放相对值 10⁻³，默认阈值 10⁻⁸ 下不能停。",
      limit:
        "对称且对角为正不能保证正定。检查原始方程也不能直接给出病态系统的位移误差界。无外载时实现直接返回零解。",
      cost: "Jacobi 预条件的每步主要是一次稀疏矩阵向量乘和若干内积，约 O(nnz(A)+n)。GPU 上标量归约和主机复核也会产生同步成本。",
      sources: ["nhp/fem/pcg.py", "nhp/fem/_symmetry.py", "nhp/fem/residual.py"],
      refs: ["docs/fem.md", "docs/csr_batches.md"],
      casePath: "research/sparse_solvers/verification.py",
      test: "tests/test_pcg.py",
      quiz: {
        q: "本例若只看原单位残差，哪项会被漏掉？",
        options: ["第一条方程上 10¹² 的误差", "第二条方程上 10³ 的不平衡", "两条方程均无误差"],
        answer: 1,
        why: "大载荷进入分母后把第二行的绝对不平衡缩小到阈值以下。",
      },
    },
    {
      id: "d08",
      title: "弱模态与平衡粗空间",
      question: "极小的力怎样激发主导位移？",
      intuition:
        "沿柔软方向，位移等于该方向上的力除以很小的刚度。可以把已知的软方向单独解准，让其余迭代专注于补空间。",
      math: String.raw`T^\mathsf T A T=I,\quad Q=TT^\mathsf T,\quad B=Q+(I-QA)B_0(I-AQ)`,
      derive: [
        String.raw`取少量独立方向 $Z$，形成能量矩阵 $Z^\mathsf T A Z$。PCG 的粗空间构造先按列能量归一，再用 Cholesky 得到 $T$。`,
        String.raw`用 $Q(b-Ax_0)$ 修正初猜。左乘 $T^\mathsf T$ 可见该次校正使粗空间上的残差为零。`,
        String.raw`对新残差先施加右投影，再用基本预条件器 $B_0$，最后左投影防止重复引入粗方向。验证 $BAT=T$，并说明两侧互为转置。`,
        "对三维实体，rigid_body_modes 用相对形心坐标构造三平移、三转动。依照保留自由度切行并检查列秩。对近零空间，另可将这些列作为 AMG 候选。",
      ],
      example:
        "在模态坐标下取刚度对角 (1,10⁻¹²)，外力 (1,10⁻¹⁰)，位移应为 (1,100)。忽略第二模态仅产生约 10⁻¹⁰ 的原相对残差。对照 test_pcg 中 weak_mode(30)，有无 coarse 都可收敛，但无粗方向时位移相对误差断言大于 0.95，加入后小于 10⁻⁶。",
      limit:
        "刚体候选无法替代支承。算子若仍有零模态，能量归一会退化。已知方向上的精确校正也不解决基底之外的柔软模态。",
      cost: "有 r 个粗方向时存储 T 与 AT 约需 16nr 字节，预处理增加稀疏乘、Gram 矩阵及小型分解，每步增加 O(nr) 投影。",
      sources: ["nhp/fem/pcg.py"],
      refs: ["docs/fem.md"],
      casePath: "research/sparse_solvers/verification.py",
      test: "tests/test_pcg.py",
      quiz: {
        q: "为什么要在基本预条件器的两侧都投影？",
        options: ["强制全部特征值相同", "消除物理边界条件", "保持对称并避免粗方向污染"],
        answer: 2,
        why: "左右投影互为转置。右侧先扣去粗残差，左侧再移除基本校正中的粗分量。",
      },
    },
    {
      id: "d09",
      title: "节点块 Jacobi 与弹性多重网格",
      question: "弹性体的平移和转动很柔软，逐分量平滑为什么不够？",
      intuition:
        "同一节点的三个方向常强烈耦合。局部小块负责节点内耦合，粗网格负责跨节点的长波运动。组合时须保持 PCG 所要求的对称正定性。",
      math: String.raw`A_c=P^\mathsf T A P,\qquad B=2W-WAW+(I-WA)P B_c P^\mathsf T(I-AW)`,
      derive: [
        "nodal3 将连续三个坐标作为一组，通过 3×3 Cholesky 形成局部逆。用 elastic 模式时，PyAMG 在 CPU 上按完整节点聚合，利用三列或六列候选构造插值，首层保留局部支撑。",
        String.raw`预平滑 $x=Wr$ 后限制残差 $P^\mathsf T(r-Ax)$，递归求粗校正并延拓，再用同一个 $W$ 后平滑。展开即得上式。`,
        String.raw`标量平滑用 $W_{ii}=4/(3\sum_j |A_{ij}|)$，故 $\rho(WA)\le4/3<2$，配对平滑项为正定。elastic-block 用经局部 Cholesky 缩放的邻块范数估计阻尼。`,
        "elastic-additive 在多层时把最细层换成逆对角与半权粗校正相加。比较总步数、每步时间和末端挠度，区分减少稀疏乘和改善谱分布两件事。",
      ],
      example:
        "将单节点刚度取为左上块 [[2,1],[1,2]]，第三向对角为 4。载荷 (1,−1,0) 下，逐分量 Jacobi 给出 (0.5,−0.5,0)，完整节点逆给出 (1,−1,0)。再看 test_multigrid 的旋转梁，检查旋转坐标前后的位移。",
      limit:
        "消去零散分量后不一定仍有连续的 xyz 三元组。构造层级后要保持算子与预条件器固定。最粗层若仍超过 96 个标量未知量，代码会拒绝稠密化。",
      cost: "单次 V 循环成本取决于各层算子和插值矩阵非零元之和。GPU 路径建层后在同一设备上执行循环，短任务还须计入构造和传输。",
      sources: ["nhp/fem/_nodal.py", "nhp/fem/multigrid.py", "nhp/fem/pcg.py"],
      refs: ["docs/fem.md"],
      casePath: "research/sparse_solvers/compliance.py",
      test: "tests/test_multigrid.py",
      quiz: {
        q: "把 xyz 按所有 x、所有 y、所有 z 重排后直接指定 nodal3，会怎样？",
        options: ["相邻三行可能来自三个不同节点", "自动恢复节点顺序", "自动改用标量 AMG"],
        answer: 0,
        why: "该路径按连续三行提取局部块。必须先恢复节点主序或选择适合当前排列的预条件器。",
      },
    },
    {
      id: "d10",
      title: "块 PCG 与能量秩判定",
      question: "一起求解多个右端，何时能比逐列迭代少走几步？",
      intuition:
        "多个载荷能同时揭示不同的传播方向。如果它们几乎成比例，直接求解块步长系统又可能奇异。因此既要共享空间，又要可靠判断独立方向。",
      math: String.raw`P^\mathsf T A P=I,\qquad X_+=X+P(P^\mathsf T R),\qquad R_+=R-AP(P^\mathsf T R)`,
      derive: [
        "block_pcg 先按每列最大分量归一化，零列有已知零解。计算能量 Gram 矩阵后再按能量对角缩放，避免简单地把弱载荷判为冗余。",
        String.raw`对缩放后的对称 Gram 矩阵做特征分解，保留大于最大特征值 $10^{-12}$ 倍的方向，构造能量正交的 $P$。`,
        String.raw`用矩形系数 $P^\mathsf T R$ 同时更新所有列，下一候选方向取 $Z-P((AP)^\mathsf T Z)$。已暂时达标列不再贡献搜索方向。`,
        "在主机上恢复每列物理尺度，单列检查两类原方程残差。记录 steps、restarts 和最差一列，不能只比较整个块的 Frobenius 范数。",
      ],
      example:
        "test_block_pcg 用四阶三对角链，主对角 2，副对角 −1。两端单位载荷同时求解，两步收敛。只求第一端，两步尚未收敛。第一列解是 (4,3,2,1)/5，第二列为反序，逐行代入即可核实。",
      limit:
        "若各载荷几乎共线，有效秩下降，块算法可能只增加计算量。截断候选方向时仍须保留所有原始右端的验收。",
      cost: "宽度 w 的主要成本是 O(nnz(A)w+nw²+w³)。GPU 只把小型能量 Gram 矩阵移回 CPU 判秩，宽块的归约和正交化开销不可忽略。",
      sources: ["nhp/fem/block.py", "nhp/fem/pcg.py"],
      refs: ["docs/fem.md", "docs/block_warm_start.md"],
      casePath: "research/sparse_solvers/load_reuse.py",
      test: "tests/test_block_pcg.py",
      quiz: {
        q: "输入含 b、2b 和一列很小的独立载荷。应删去什么？",
        options: ["幅值最小的载荷", "仅冗余的搜索方向", "第二个物理解"],
        answer: 1,
        why: "弱独立载荷也需要独立验收。相关搜索方向可以压缩，原始解列仍须全部返回。",
      },
    },
    {
      id: "d11",
      title: "载荷历史拟合与整块回退",
      question: "提供一个已经解对的初值列，为什么反而可能拖慢其他列？",
      intuition:
        "一列初值很准时，它几乎不再提供新的搜索方向。块 PCG 的收益部分来自各列互助，提前锁定一列可能削弱剩余的搜索空间。",
      math: String.raw`C=\arg\min_Y\|\widehat F Y-\widehat B\|_F,\quad X_{\rm pred}=X_F D_F^{-1} C D_B`,
      derive: [
        String.raw`历史载荷和解记为 $F,X_F$，新载荷为 $B$。丢开历史零载荷，各列最大绝对值组成对角尺度 $D_F,D_B$，令 $\widehat F=F D_F^{-1}$，同理缩放新载荷。`,
        "用 numpy.linalg.lstsq 求拟合系数，再对历史解施加完全相同的线性组合并还原单位。新零载荷列直接置零。",
        "reuse=(F,X_F) 的策略先用当前矩阵验证每列真实残差和缩放残差。全部通过时返回零步。只要一列未过，就让全部载荷使用完整的冷启动预算。",
        "对比 x0 参数。它把已有位移作为实际初猜迭代，终止分母仍来自原载荷。一次调用不能同时给 x0 和 reuse。",
      ],
      example:
        "test_block_reuse 的 120 阶固定端链保留第一列载荷，只在第二列倒数第二行新增 0.02。65 步预算下，直接给旧解 x0 未达标，冷启动通过，reuse 预测失败后回到与冷启动相同的轨迹。另试 2 倍旧载荷，预期可直接复用。",
      limit:
        "旧解的坐标、单位与行顺序必须一致。矩阵改变或两大响应相减时，预测误差可能被放大。拟合残差本身不能作物理验收。",
      cost: "历史宽度 k 远小于 n 时，拟合约需 O(nk²+nkw)，另有一次全块回代。应报告含失败预测在内的总成本。",
      sources: ["nhp/fem/block.py"],
      refs: ["docs/load_reuse.md", "docs/block_warm_start.md"],
      casePath: "research/sparse_solvers/load_reuse.py",
      test: "tests/test_block_reuse.py",
      quiz: {
        q: "两列预测中第一列通过、第二列未过，reuse 会怎样做？",
        options: ["保留第一列并锁定", "把误差平均后接受", "整块回到冷启动"],
        answer: 2,
        why: "整块回退保留可用的联合方向数以及原 maxiter 预算。",
      },
    },
    {
      id: "d12",
      title: "图分层与无矩阵 Schur 补",
      question: "能否把一根长悬臂梁切成若干段，只在切面上做全局迭代？",
      intuition:
        "给定界面位移，各段内部可分别恢复平衡。相邻段反馈到切面的力必须与外力协调，这个残余平衡方程就是 Schur 补系统。",
      math: String.raw`S=A_{\Gamma\Gamma}-\sum_i B_i^\mathsf T A_{ii}^{-1} B_i,\quad b_S=b_\Gamma-\sum_i B_i^\mathsf T A_{ii}^{-1} b_i`,
      derive: [
        "layer_partition 在无权无向连接图上取距离层，可从最远点重新分层。整层切开使相邻节点不会跨过分隔层。界面标签为 −1，节点标签要展开到所有位移分量。",
        String.raw`定义 $B_i=A_{i\Gamma}$，由内部平衡得 $x_i=A_{ii}^{-1}(b_i-B_i x_\Gamma)$。代回界面方程，得到上式。`,
        "SchurPCG 把 S 包装为 LinearOperator。一次乘法只需界面主块作用和局部回代，预条件可用主块对角、主块分解或叠加平衡粗校正。",
        "缓存短界面的局部稠密修正，或用 with_cache 按预期操作次数和块宽校准。求得界面解后仍要恢复所有内部坐标，并核对完整方程的逐列双残差。",
      ],
      example:
        "三阶链的主对角为 2、副对角为 −1，中央为界面，标签 [0,−1,1]。中央施加单位力，两侧各贡献 1/2 的刚度修正，故 S=1，得到位移 (1/2,1,1/2)。在 H8 悬臂梁例上改变分区数并对照直接解。",
      limit:
        "不同内部子域之间不得有直接耦合。图分层可能产生很宽的切面，局部主元为正也不足以证明整个系统正定。",
      cost: "若第 i 个子域涉及 t_i 个界面坐标，缓存其局部修正需 8t_i² 字节。cache_bytes 不含局部因子、粗空间和临时工作区。",
      sources: ["nhp/fem/schur.py", "nhp/fem/_symmetry.py"],
      refs: ["docs/fem.md"],
      casePath: "research/sparse_solvers/schur.py",
      test: "tests/test_schur.py",
      quiz: {
        q: "即使缓存了全部局部修正块，为什么仍保留内部因子？",
        options: ["还要凝聚新载荷和恢复内部位移", "只为记录内存", "消除零位移边界条件"],
        answer: 0,
        why: "缓存只替代界面算子的一部分。新外载和最终内部场仍需局部回代。",
      },
    },
    {
      id: "d13",
      title: "三维七点模板与正弦变换",
      question: "什么时候可以完全跳过三维稀疏矩阵的装配和分解？",
      intuition:
        "规则长方体配齐次 Dirichlet 边界时，每个方向都能用一维正弦模态描述。三维算子沿三轴相加，乘积基底上的每个系数只需做一次除法。",
      math: String.raw`\lambda_k^{(n)}=4\sin^2\frac{\pi k}{2(n+1)},\qquad \widehat x_{ijk}=\frac{\widehat b_{ijk}}{\lambda_i^{(n_x)}+\lambda_j^{(n_y)}+\lambda_k^{(n_z)}+s}`,
      derive: [
        String.raw`将 $\sin(\pi k j/(n+1))$ 代入一维模板 $2x_j-x_{j-1}-x_{j+1}$。两端为零，用和差公式可得上式的特征值。`,
        "box_solve 在三轴分别用正交 DST-I 变换。确认最小分母严格为正，分块构造分母并逐点相除。",
        "正交 DST-I 是自身的逆。CPU 使用 scipy.fft.dstn。GPU 将单轴线列奇延拓至 2(n+1)，用实 FFT 的虚部和归一化系数实现，再逐轴变换。",
        "独立检验时对解的边缘补零，按相邻差分算物理模板。比较恢复载荷与输入，避免用同一变换作为唯一参照。",
      ],
      example:
        "仅有一个内部节点时，每轴特征值都是 2。若 s=1、载荷为 14，位移为 2。将形状换成 test_separable 的 (4,3,7)，保留非整立方体以检查三轴长度是否用对。",
      limit:
        "要求单位步长、常系数和零边界的指定七点模板。任意曲面实体、材料分区或不同边界条件会破坏这组特征向量。",
      cost: "N 个内部点所需工作约 O(N log N)，主要存储为 O(N)。GPU 实现逐轴分批奇延拓，避免一次生成完整三维扩展域。",
      sources: ["nhp/fem/separable.py"],
      refs: ["research/sparse_solvers/README.md"],
      casePath: "research/sparse_solvers/run.py",
      test: "tests/test_separable.py",
      quiz: {
        q: "将边界改成绝热，原 DST-I 基底还有什么问题？",
        options: ["不能用实数", "无法表示所需的零导数边界本征条件", "所有特征值都变成负数"],
        answer: 1,
        why: "正弦基在端点为零。绝热边界通常需要按离散位置选择相应的余弦基底。",
      },
    },
    {
      id: "d14",
      title: "等截面分层与余弦解耦",
      question: "截面本身是非规则网格，只沿轴向重复，怎样利用这一维结构？",
      intuition:
        "把绝热端之间的层序列看作自由端弹簧链。沿层方向分解成余弦模态后，每个模态只剩一份不同对角修正的截面问题。",
      math: String.raw`(A+\lambda_j D)\widehat x_j=\widehat b_j,\quad \lambda_j=4\sin^2\frac{j\pi}{2L},\qquad j=0,\ldots,L-1`,
      derive: [
        String.raw`以 $A$ 表示单层 SPD 约束，$D$ 为非负对角耦合。内部层与前后相连，首尾只连一层。链算子的特征向量为 $\cos[\pi j(\ell+1/2)/L]$。`,
        "solve_layers 在第 0 轴执行正交 DCT-II。镜像完全对称的源只激发偶阶，完全反对称的源只激发奇阶。混合正负载荷的常量分量从原始数值精细求和。",
        "默认 SuperLU 逐模态分解，也可选 PARDISO 或 cuDSS 复用符号分析。均匀载荷只解一层，零耦合时可对独立层分块回代。",
        "逆变换恢复每层，再检查边界行和逐层热平衡。把耦合项求和应相消，这提供了额外的整体守恒检验。",
      ],
      example:
        "两层、每层一个未知量，A=2、D=3。恒定源 (1,1) 的解是 (1/2,1/2)，反对称源 (1,−1) 只激发 λ₁=2，解为 (1/8,−1/8)。将两解相加，核对源 (2,0)。",
      limit:
        "截面和层间耦合必须沿轴向不变。接近反对称的载荷仍可能含微弱净源，常量模式很软时任何人为截断都可能产生大偏差。",
      cost: "L 层、截面 n 个未知量，变换约 O(nL log L)，另计被激发模式的截面分解和回代。GPU 选项只迁移稀疏分解与求解。",
      sources: ["nhp/fem/layers.py"],
      refs: ["docs/reuse_and_checks.md", "research/sparse_solvers/README.md"],
      casePath: "research/sparse_solvers/layered.py",
      test: "tests/test_layers.py",
      quiz: {
        q: "层间耦合很强时，哪一类激励仍完全不受 D 影响？",
        options: ["任意奇阶模态", "仅第一层非零", "所有层载荷相同"],
        answer: 2,
        why: "常量模式下相邻层位移差为零，对应 λ₀=0。",
      },
    },
    {
      id: "d15",
      title: "相消、补偿更新与 CSR 回代",
      question: "两个很大的内力互相抵消，怎样知道微小的外力是否真的平衡？",
      intuition:
        "把每个乘积先舍入，最后得到的小差值可能已丢掉关键信息。需要把乘积低位和载荷一起求和，同时分清装配、迭代更新和验收各自引入的误差。",
      math: String.raw`a_{ij}x_j=p_{ij}+\ell_{ij},\quad r_i=\operatorname{fsum}\!\left(b_i,\{-p_{ij},-\ell_{ij}\}_j\right)`,
      derive: [
        "先对存储的 CSR 做普通回代。_checked_residual 依据行宽、幅值和缩放估计误差可能影响的范围，只对可能改变验收结论的列调用补偿路径。",
        "accurate_residual 在正常指数范围内用浮点拆分求乘积高低部。按完整行分批，以 math.fsum 累加乘积和载荷，避免先把整行内力舍入再做减法。",
        String.raw`当位移更新也很小时，compensated_add 用 TwoSum 保留 $x_{\rm hi}$ 和 $x_{\rm lo}$。把 low 参数一起传入回代，分别计算两部分的稀疏作用。`,
        "对复杂移频系统，先按实部和虚部分解原始算子作用。可先做共同二进制网格上的分段求和筛选，结论不清时退回完整求和。小规模用 Fraction 的有理数结果交叉验证。",
      ],
      example:
        "test_residual 取 k=2⁴⁰，矩阵主对角为 1+k，副对角为 −k。令 b=(1,1)，x 两分量为 1+2⁻²⁰。弹簧差为零，真实残差应逐行为 −2⁻²⁰。直接形成两个量级约 2⁴⁰ 的乘积再相减，可能把该缺陷舍成零。",
      limit:
        "只能复核浮点输入所定义的方程。若组装时 1+k 就已舍入成 k，后续精细求和无法找回原来的单位支承。",
      cost: "补偿回代仍按非零项线性增长，但每项有多次乘加和精细求和。分批限制临时数组，超宽单行会单独成批。",
      sources: ["nhp/fem/residual.py"],
      refs: ["docs/compensated_csr.md", "docs/csr_batches.md"],
      casePath: "research/sparse_solvers/compensated.py",
      test: "tests/test_residual.py",
      quiz: {
        q: "高低两部分求和后再乘 A，主要风险是什么？",
        options: ["求和先舍去了小位移", "改变了矩阵的稀疏图", "自动产生复数"],
        answer: 0,
        why: "若低部小于局部舍入间隔，先相加会使它消失，后续乘刚度时无法再贡献反力。",
      },
    },
    {
      id: "d16",
      title: "同位静柔度的变分界",
      question: "不用精确位移，怎样给一组同位载荷的柔度建立可验证的上下界？",
      intuition:
        "在任意近似位移上，驻值形式会消掉一阶误差。剩余误差是残差通过真实柔度所作的功，因正定性而非负。",
      math: String.raw`F^\mathsf T A^{-1}F=F^\mathsf T X+X^\mathsf T R+R^\mathsf T A^{-1}R,\qquad R=F-AX`,
      derive: [
        String.raw`展开 $(F-AX)^\mathsf T A^{-1}(F-AX)$，利用 $A=A^\mathsf T\succ0$ 整理出上式。前两项就是 stationary。`,
        String.raw`在试探方向 $Z$ 上解出校正 $Y=Z(Z^\mathsf T A Z)^{-1}Z^\mathsf T R$，令 $S=R-AY$。在该分解中，增益为 $Y^\mathsf T R+S^\mathsf T Y$，剩余项变成 $S^\mathsf T A^{-1}S$。`,
        String.raw`若有独立保证的 $0<\alpha\le\lambda_{\min}(A)$，余项在半正定序下不超过 $S^\mathsf T S/\alpha$。没有该信息时 compliance_bounds 只给下界。`,
        "将探针换成互相正交的两个方向，比较 gain 和上下界宽度。用小规模直接解计算柔度，检查矩阵差的最小特征值。",
      ],
      example:
        "手算 A=diag(2,4)、F=(2,4)、X=(1,0)，真实柔度为 6，驻值为 2。取 α=2 得上界 10。给第二个坐标方向作探针，Y=(0,1)，增益 4，余项清零，上下界均为 6。",
      limit:
        "界对所有载荷线性组合的二次型成立，不能按元素给非对角项排序。特征值下界由调用者负责，浮点实现也不提供严格区间算术保证。",
      cost: "对 p 个右端和 r 个探针，需要若干次稀疏块乘、O(nr²) 的 Gram 计算和 O(r³) 的小型谱分解。无需构造全局柔度矩阵。",
      sources: ["nhp/fem/compliance.py", "nhp/fem/block.py", "nhp/fem/residual.py"],
      refs: ["docs/fem.md"],
      casePath: "research/sparse_solvers/compliance.py",
      test: "tests/test_compliance.py",
      quiz: {
        q: "一个探针方向的 gain 为零，说明什么？",
        options: ["所有方向都已精确", "该方向未检测到可补偿误差", "柔度矩阵的每项都有上界"],
        answer: 1,
        why: "探针可能与残差正交，尤其容易漏掉局部软模态。另选探针或给出可信的谱下界才能加强判断。",
      },
    },
    {
      id: "d17",
      title: "固定界面 Craig–Bampton 降阶",
      question: "怎样在削减内部自由度的同时，保留可直接施加非线性力的接触坐标？",
      intuition:
        "把实体响应拆成两部分。一部分跟随界面作准静态变形，另一部分描述界面锁定时内部仍可发生的振动。保留的界面坐标直接具有位移单位。",
      math: String.raw`\begin{bmatrix}u_b\\u_i\end{bmatrix}=\begin{bmatrix}I&0\\\Psi&\Phi\end{bmatrix}\begin{bmatrix}q_b\\\eta\end{bmatrix},\qquad K_{ii}\Psi=-K_{ib},\quad K_{ii}\Phi=M_{ii}\Phi\Lambda`,
      derive: [
        "按调用者给出的边界编号分块。每次给一个边界坐标单位位移，令内部无外力，联立求出所有静态约束模态。",
        String.raw`固定边界，用 scipy.sparse.linalg.eigsh 在零移位下求低阶广义特征对，复用 $K_{ii}$ 的因子作为 OPinv。质量归一后应有 $\Phi^\mathsf T M_{ii}\Phi=I$。`,
        "检查被截断的下一个特征值。若它与最后保留值的相对间隙不超过 10⁻⁸，craig_bampton 拒绝切分该模态簇，应调整保留数。",
        "按物理行序恢复 V，检查边界行、静力方程和模态方程。用 fe.project(V) 得到降阶算子，随后在目标频带比较测点和接触反力。",
      ],
      example:
        "test_fem_reduction 采用 7 个自由度、边界顺序 [5,1] 和 2 个内部模态。输出基为 7×4，取第 5、1 行应依次得到 (1,0,0,0)、(0,1,0,0)。把返回的 Hz 乘 2π 再平方，与稠密广义特征值对照。",
      limit:
        "内部质量和刚度应为实对称正定。固定界面频率不等于整个机构的共振峰。端口过多时，即使只保留很少的内部模态，基底仍可能很大。",
      cost: "一次稀疏分解用于边界块和 ARPACK 向量回代。n 行、p 个边界与 m 个内部模态的基占 8n(p+m) 字节。选 cuDSS 时 ARPACK 仍在 CPU 上运行。",
      sources: ["nhp/fem/reduction.py", "nhp/fem/matrices.py"],
      refs: ["docs/fem.md"],
      casePath: "research/cuda_fem/reduction_benchmark.py",
      test: "tests/test_fem_reduction.py",
      quiz: {
        q: "保留两个物理接触坐标，给第一坐标单位位移且 η=0，内部响应是什么？",
        options: ["第一列 Φ", "全零", "第一列 Ψ"],
        answer: 2,
        why: "Ψ 映射界面位移到静力平衡的内部位移，Φ 的每一列在界面上都是零。",
      },
    },
    {
      id: "d18",
      title: "惯性矩展开与动态约束修正",
      question: "已有静态约束模态，为什么还需要为界面运动增加惯性方向？",
      intuition:
        "界面以有限频率运动时，内部质量会产生额外反力。把动态约束对角频率平方展开，可以用已有分解补充最先缺失的响应方向。",
      math: String.raw`(K_{ii}-sM_{ii})\Psi(s)=-K_{ib}+sM_{ib},\quad K_{ii}R_1=M_{ib}+M_{ii}\Psi(0),\quad s=\omega^2`,
      derive: [
        String.raw`令 $\Psi(s)=\Psi(0)+sR_1+s^2R_2+\cdots$，比较各阶系数，得到 $K_{ii}R_{j+1}=M_{ii}R_j$。`,
        "enrich=True 默认取一阶。指定更大的 correction_order 时，代码每次只对上一轮新增的独立方向应用质量矩阵和刚度回代，复用同一因子。",
        "按列幅值缩放并在质量内积下投影掉已有模态。依据小型 Gram 矩阵特征值判秩。高阶路径再投影、归一，遇到秩饱和提前退出。",
        "同时比较 correction_columns、质量正交误差和目标频点全场缺陷。检验新增方向是否影响目标量，不能仅凭增阶获益。",
      ],
      example:
        "手算单个内部坐标，Kii=4、Kib=−2、Mii=1、Mib=0。静态列为 1/2，一阶系数 1/8，二阶 1/32。在 s=1 处，截断依次给出 0.5、0.625、0.65625，精确值为 2/3。这个标量展开用于理解递推，正式算法会剔除线性相关方向。",
      limit:
        "这是零频附近的展开。靠近未保留的内部共振时，增加矩阶的效果可能很差。基上限 max_basis_bytes 仅控制保守估计的输出基大小。",
      cost: "阶数 q 的额外列数至多为 q 乘界面宽度，并受剩余内部维数限制。每阶增加一组回代和与已有基底的投影。",
      sources: ["nhp/fem/reduction.py", "nhp/fem/residual.py"],
      refs: ["docs/fem.md"],
      casePath: "research/cuda_fem/correction_order.py",
      test: "tests/test_correction_order.py",
      quiz: {
        q: "请求三阶修正却只增加一组列，哪一种解释合理？",
        options: ["后续方向已在现有子空间内", "每阶必须重做刚度分解", "界面恒等块被删除"],
        answer: 0,
        why: "每一阶按质量内积判秩。没有新独立方向时继续回代不会扩展空间。",
      },
    },
    {
      id: "d19",
      title: "端口柔度与弹簧低秩更新",
      question: "两点位移在双精度里看起来相同，弹簧内力为什么仍可能很大？",
      intuition:
        "罚刚度与相对位移分别趋向无穷和零，其乘积可以保持有限。直接把弹簧力作为小系统未知量，能把这项平衡留在可解析的尺度上。",
      math: String.raw`U=A^{-1}V,\quad y=A^{-1}b,\quad (V^\mathsf T U+\operatorname{diag}(1/k))f=V^\mathsf T y,\quad x=y-Uf`,
      derive: [
        String.raw`一般复端口行 $B$ 对应 $G=BZ^{-1}B^{\mathsf H}$。port_receptance 分块求解 $Z X=B^{\mathsf H}$ 并立刻左乘 B，不假定算子互易。`,
        String.raw`对实 SPD 静力问题改用方向列 $V$。从 $Ax+Vf=b$ 得 $x=y-Uf$，再将 $V^\mathsf T x=\operatorname{diag}(1/k)f$ 代入求正刚度对应的力。`,
        "PortUpdate 的对角平衡按各端口自身柔度缩放。零刚度端口直接给零力，避免除以零。sweep 可将不变的基准载荷只求解一次。",
        "用附加反力未知量的鞍点系统作独立参照，分别比较位移、反力和外力平衡。比较很硬的两点连接时要记录由位移差反算的误差。",
      ],
      example:
        "test_port_update 用 A=diag(2,3)、V=(1,−1)、b=(1,0)。基准端口柔度为 1/2+1/3，故刚度趋于无穷时，反力为 0.5/(5/6)=0.6，两点位移同为 0.2。测试将刚度取至 10²⁰⁰，检验上述极限。",
      limit:
        "方向列和基准算子要固定。线性相关的端口遇到过大的刚度可能使单根弹簧的力不可辨识，程序会拒绝病态的小系统。",
      cost: "p 个端口需主要存储 O(np+p²)，每组刚度做 O(p³) 的小型谱检查与求解。只求复柔度时可用 block 限制全场列数。",
      sources: ["nhp/fem/ports.py"],
      refs: ["docs/fem.md", "docs/mixed_reaction.md"],
      casePath: "research/sparse_solvers/verification.py",
      test: "tests/test_port_update.py",
      quiz: {
        q: "刚性连接极限下，反力用什么核实更可靠？",
        options: ["将两位移相减再乘极大刚度", "检查 Ax+Vf=b 及独立增广方程", "把反力直接设为零"],
        answer: 1,
        why: "位移相减可能丢光有效数字。独立力变量和增广方程能直接检查力的传递。",
      },
    },
    {
      id: "d20",
      title: "安装预载、互补与活动集导数",
      question: "两个接触片都有初始过盈，装配后为什么可能只有一片承压？",
      intuition:
        "一处压力会改变整个结构的位移，邻近片可能随之张开。各片的活动状态要通过弹性耦合共同决定。",
      math: String.raw`N=k[\delta-GN]_+,\quad A=G+\operatorname{diag}(1/k),\qquad 0\le N\perp AN-\delta\ge0`,
      derive: [
        String.raw`把 $k$ 理解为已乘面积的逐片刚度，$\delta$ 为自由过盈。若 $G$ 对称半正定、各刚度正，则二次函数 $\tfrac12 N^\mathsf T A N-\delta^\mathsf T N$ 在非负正交锥上有唯一极小值。`,
        "normal_contact 对 A 进行对角缩放和 Cholesky 分解，用 scipy.optimize.nnls 确定承压片，再在承压子矩阵上重新求解。闭合处用 N/k 计算压缩量。",
        String.raw`固定活动集 $C$ 时，$dN_C=A_{CC}^{-1}d\delta_C$，开口片载荷导数为零。step_limit 根据正压力与间隙各自的变化率，给出正反方向最近的切换距离。`,
        "pullback 还要计入开口片的间隙对承压片的耦合。做中央差分时将正反扰动限制在同一活动集内，另用跨越切换的扰动观察导数失效。",
      ],
      example:
        "test_shroud_installation 取柔度对角 1、交叉项 0.5，刚度 (2,3)，过盈 (3,0.8)。第一片承压得 N₁=3/1.5=2，第二片的自由过盈被卸去 1，最终留隙 0.2。第一片对自身过盈的载荷导数是 2/3。",
      limit:
        "只处理无摩擦静态法向安装。开闭切换处通常没有唯一双侧导数。高度相关的硬接触还会使逐片载荷对舍入敏感。",
      cost: "p 个接触片需要 O(p²) 的柔度存储，谱检查和稠密分解约 O(p³)。NNLS 成本取决于活动集更替次数。",
      sources: ["nhp/fem/preload.py"],
      refs: ["docs/shroud_installation.md", "docs/fit_sensitivity.md"],
      casePath: "papers/2003_friction_interface/installation.py",
      test: "tests/test_shroud_installation.py",
      quiz: {
        q: "只增加第二片过盈，其他量不变，何时首次接触？",
        options: ["增加 0.8", "增加 1", "增加 0.2"],
        answer: 2,
        why: "第二片未承压之前第一片压力固定。过盈达到 1 时恰好闭合，此刻需区分两侧导数。",
      },
    },
    {
      id: "d21",
      title: "移频 Arnoldi 与单锚点扫频",
      question: "一套稀疏因子能否服务很多不同的复频移？",
      intuition:
        "若频率只通过单一标量改变矩阵，先选一个锚点把共用部分变成单位算子。各频点便可共享同一个 Arnoldi 空间，只改变小型最小二乘问题。",
      math: String.raw`P=(K-\sigma_0 M)^{-1},\qquad (K-\sigma M)P=I-(\sigma-\sigma_0)MP`,
      derive: [
        String.raw`以固定载荷 $b/\|b\|$ 起步，对 $MP$ 做 Arnoldi，保留 $U_j=PV_j$。每次新向量作两遍正交化，得到 $MPV_j=V_{j+1}\bar H_j$。`,
        String.raw`在小系统中最小化 $\left\|\|b\|e_1-[\bar I-(\sigma-\sigma_0)\bar H_j]y\right\|_2$，然后以 $x=U_j y$ 恢复场。`,
        "ShiftedKrylov.solve_many 按组恢复多频点。可选 enrich 用块内后续扩充的空间重新拟合早期列，若全场验证失败，允许退回先前的前缀。",
        "用原始 K、M 各自乘位移来验收，近共振和相消敏感处再作补偿复核。基底耗尽后的投影修正只接受严格改善，仍未通过时需换锚点或逐频直接解。",
      ],
      example:
        "test_shifted 的一维系统 K=4、M=1、b=1、σ=4−2⁻⁴⁰，精确位移为 2⁴⁰。尽管子空间只需一维，两项作用都约为 2⁴²，验收时仍须关注相消。将 σ 换成 4，原方程在该载荷下无有限解。",
      limit:
        "适用固定单一载荷方向和固定矩阵对。一般含独立黏性项 iωC 的问题不能直接化成这个移频族。实基允许复目标，但锚点、算子、载荷及锚点求解都须为实。",
      cost: "j 维双精度复基 V 与 U 约需 16n(2j+1) 字节。实基减半。每扩一列做一次锚点回代、一次 M 作用以及 O(nj) 的正交化。",
      sources: ["nhp/fem/shifted.py", "nhp/fem/residual.py"],
      refs: ["docs/reuse_and_checks.md", "docs/compensated_csr.md"],
      casePath: "research/sparse_solvers/reuse_benchmark.py",
      test: "tests/test_shifted.py",
      quiz: {
        q: "右预条件 Arnoldi 迭代的算子是什么？",
        options: ["MP", "PM", "M 的逆"],
        answer: 0,
        why: "把 P 置于原矩阵的右侧后，移频部分为 MP，物理解用 PV 的列重建。",
      },
    },
    {
      id: "d22",
      title: "快照插值与弱激励共振",
      question: "扫频曲线上平衡残差很小，为什么叶尖幅值仍可能漏掉整座共振峰？",
      intuition:
        "残差衡量还差多少力才能平衡。把这股力变成位移还要经过动态柔度，接近极点时，一个很小的误差也可能主导特定测点。",
      math: String.raw`c(s)=\arg\min_c\|f-(AX-sMX)c\|_2,\qquad x(s)\approx Xc(s)`,
      derive: [
        "以若干实际求得的位移组成快照矩阵 X。每次 SnapshotSpace.append 都传入同一列的 Ax 与 Mx。即使锚点被求解器标为收敛，也应保留实际矩阵作用。",
        String.raw`对 $[f,AX,MX]$ 作增量 QR，列向量进行两遍正交化。统一按二进制幂缩放，使移频相减发生在相容的尺度上。`,
        "fit 对每个目标移频解压缩最小二乘。把丢弃的 QR 方向按系数幅值加回残差估计。若加投影权重，返回的残差估计仍按原范数计算。",
        "用超差位置选择新快照。同时对照目标输出修正量和独立全场平衡，检验新增锚点能否捕捉弱激励引起的局部峰。",
      ],
      example:
        "test_snapshots 中弱模态的力为 10⁻⁷，动刚度为 1+0.01i−ω²。在 ω=1 处幅值应为 10⁻⁵。粗插值的全局相对残差低于 6×10⁻⁷，测点幅值却不到真值的 2%。加入 tip_atol 后，相同测试要求幅值绝对误差不超过 10⁻¹⁰。",
      limit:
        "算子对和外载须固定。QR 截断余量不包含所有原始矩阵作用的舍入误差，也无法约束没有采样到的频段。",
      cost: "p 个快照最多生成 1+2p 个 QR 方向。新增一个快照约需 O(np) 的正交化，每个移频再解小型最小二乘，原场重建另计。",
      sources: ["nhp/fem/snapshots.py"],
      refs: ["docs/snapshots.md"],
      casePath: "research/mistuning/adaptive_sweep.py",
      test: "tests/test_snapshots.py",
      quiz: {
        q: "测点恰好对弱激励模态敏感，应加哪项判据？",
        options: ["只看总载荷大小", "只看快照数", "检查测点修正量和邻近直接解"],
        answer: 2,
        why: "全局力残差不含目标测点在共振附近的放大系数。",
      },
    },
    {
      id: "d23",
      title: "逐谐波柔度与非线性端口平衡",
      question: "如何让大规模线性实体只在少数接触端口上参加非线性迭代？",
      intuition:
        "每个频率下先把实体看成一个从力到位移的线性映射。非线性只在端口改变力，其产生的所有谐波经过各自的线性映射，再共同满足接触定律。",
      math: String.raw`Z_h=K-(h\omega)^2M+i h\omega C,\qquad d_h+V^\mathsf T Z_h^{-1} V F_h(d)=V^\mathsf T Z_h^{-1} L b_h`,
      derive: [
        String.raw`对 $h=0,\ldots,H$，ContactHarmonics 用稀疏 LU 解 $W_h=Z_h^{-1}[V,L]$，按精确的 $h\omega$ 缓存响应列。实信号的复系数采用余弦系数减 i 倍正弦系数。`,
        "在端口上用 solve_receptance 校正全部谐波。seed_order 选择初值阶数。支持的接触模型上，krylov_order 控制 Newton–GMRES 的预条件阶数。",
        String.raw`恢复 $x_h=W_h[-F_h;b_h]$，再从 $V^\mathsf T x$ 独立投影接触力。默认用它检验保留谐波的全场力平衡。强罚刚度时，独立端口模式还需检查位移差与端口方程。`,
        "分别读取 residual、field_residual、mismatch 和可用的 reaction_gap。沿折返弧已有根时，recover 会直接复核，避免一次固定频率校正误入邻支。",
      ],
      example:
        "test_contact_harmonics 将问题从 H3 扩到 H19，在第 16 次谐波引入额外激励。用同一 H19 稠密解对照 krylov_order=0 与 3。测试要求全场残差小于 10⁻⁸，并检查缓存命中后无新分解。若真把求解截到 H3，该激励根本不会进入方程。",
      limit:
        "各谐波动刚度须可逆。使用 port_atol 时，独立端口解达标仍可能伴随超限的 field_residual。跨谐波收敛、相位网格和解支归属需另查。",
      cost: "n 个方程、p 个端口、m 个激励方向时，单个频率的复响应列需 16n(p+m) 字节。cache_bytes 只统计这些列，不含临时 LU、原矩阵和输出场。",
      sources: ["nhp/fem/contact_harmonics.py", "nhp/fem/residual.py"],
      refs: ["docs/fem.md", "docs/contact_krylov.md"],
      casePath: "research/sparse_solvers/contact_harmonics.py",
      test: "tests/test_contact_harmonics.py",
      quiz: {
        q: "H19 配合 krylov_order=3 时，哪项只保留低阶信息？",
        options: ["第 16 次外力", "低阶 LU 预条件器", "目标全场残差"],
        answer: 1,
        why: "预条件只影响线性迭代的效率，目标状态、外力和验收仍有 H19 的全部分量。",
      },
    },
    {
      id: "d24",
      title: "互易柔度的方向低秩校正",
      question: "只精确求过少数载荷方向，怎样更新整个端口矩阵并保持互易性？",
      intuition:
        "把一次全阶求解看作对柔度矩阵作用的观测。校正既要通过已有观测，又要保持结构的互易关系，单纯替换几列往往会破坏另一侧对应的行。",
      math: String.raw`Y=G_*U-GU,\qquad \Delta=YU^{\mathsf H}+(YU^{\mathsf H})^\mathsf T-\overline U(U^\mathsf T Y)U^{\mathsf H}`,
      derive: [
        String.raw`directional_receptance 先按各列最大绝对值分别缩放非零载荷，再做 SVD。以 $U^\mathsf H U=I$ 的独立列表示需要复核的子空间。`,
        String.raw`action(U) 给出真实端口响应 $G_*U$。对于实方向映射和复对称动刚度，互易条件是 $G_*^\mathsf T=G_*$，因而 $U^\mathsf T Y$ 对称。`,
        String.raw`将上式右乘 $U$，第二项与第三项相消，故 $\Delta U=Y$。同时 $\Delta^\mathsf T=\Delta$，其列空间包含于 $[Y,\overline U]$ 所张成的空间。`,
        "在折点问题里，除当前载荷外还要检查切向扰动产生的方向。比较只校正当前状态和加入切向方向后，平衡残差与切线预测误差如何变化。",
      ],
      example:
        "test_shroud_port_folds 在 8 维端口上传入 x、10⁻¹⁸y、2x 和零列。去除量纲差后仍有两条独立方向，只需两列真实响应。校正秩至多为 4，校正矩阵在 x 与 y 上的作用都应与真实矩阵一致。",
      limit:
        "实端口配复对称算子才有这里的转置互易。陀螺耦合等非互易问题需另行建模。未观测方向上的响应仍是近似值。",
      cost: "p 个端口、r 个独立方向需 r 个真实右端，显式构造更新约 O(p²r)。若 r 接近 p，就要重新比较全端口分块回代的代价。",
      sources: ["nhp/fem/directional.py"],
      refs: ["docs/shroud_port_folds.md"],
      casePath: "papers/2018_instability_boundary/port_folds.py",
      test: "tests/test_shroud_port_folds.py",
      quiz: {
        q: "G 等于自己的共轭转置，但不等于普通转置，能直接使用此更新吗？",
        options: ["不能，所需的是转置对称", "能，二者在复数下等价", "只要载荷够小就能"],
        answer: 0,
        why: "公式的抵消依赖 UᵀY 为对称矩阵，共轭对称无法替代这个条件。",
      },
    },
    {
      id: "d25",
      title: "扇区迹、虚功与循环对称",
      question: "一个扇区如何表达整盘的行波，同时让切面正确传递力？",
      intuition:
        "扇区边界上的位移既要旋转坐标轴，又要乘相邻行波的相位。位移映射确定后，力的回传由虚功唯一决定。",
      math: String.raw`T(\phi)=T_0+e^{-i\phi}T_1,\quad A(\phi)=A_0+e^{-i\phi}A_1+e^{i\phi}A_1^{\mathsf H},\quad \phi=2\pi m/N`,
      derive: [
        "match 把低侧节点旋转后用 scipy.spatial.cKDTree 查高侧最近邻。检查距离和一一对应，trace 要求固定节点成对约束，活动切面对不得重复。",
        String.raw`对 Hermitian 扇区算子展开 $T^\mathsf H A T$。blocks 返回同扇区项 $A_0$ 和前向项 $A_1=T_0^\mathsf H A T_1$。ring 装配全环，cyclic 直接求某个空间阶次。`,
        String.raw`jump 将 $u_{\rm high}-e^{-i\phi}Ru_{\rm low}$ 投影到接触局部方向，记为 $Bu$。检验 $(Bu)^\mathsf H f=u^\mathsf H B^\mathsf H f$。`,
        "取同一行波矢量，在全环稀疏矩阵上直接作用，对照扇区结果乘各扇区相位。几何匹配、相位正负与功共轭三个检查应独立进行。",
      ],
      example:
        "18 叶整盘演示取节径 2，相邻扇区相位因子为 exp(−i·40°)，跨 18 个扇区正好回到起点。research/cuda_fem/run.py 用 140 Hz 的无接头线性端口响应与整盘降阶解比较，随后才加入合成的邻接摩擦。",
      limit:
        "此模块只处理每节点三个平移量。材料、边界或接头失谐会耦合不同的空间阶次。人工邻接弹簧不代表真实叶冠参数。",
      cost: "每个节径只需在单扇区坐标上求解。若需要全部空间阶次，可逐阶求解或按阶并行，但须保留复数场和一致的相位约定。",
      sources: ["nhp/fem/cyclic.py"],
      refs: ["docs/rotor_fem.md", "docs/disk_contact.md"],
      casePath: "research/cuda_fem/run.py",
      test: "tests/test_fem_cyclic.py",
      quiz: {
        q: "复相位下端口位移映射为 B，端口力回传应该用哪个算子？",
        options: ["B 本身", "B 的共轭转置", "B 的逐项绝对值"],
        answer: 1,
        why: "复虚功使用带共轭的内积，故对偶映射为 Bᴴ。",
      },
    },
    {
      id: "d26",
      title: "失谐行波耦合与峰值灵敏度",
      question: "一片叶片的刚度变化，怎样改变其他叶片的响应峰？",
      intuition:
        "局部材料变化在空间频谱中往往同时含有很多阶次。它能把原本只由某个发动机阶次激发的能量转移到其他行波，改变最大响应的位置和幅值。",
      math: String.raw`\Delta K_{mn}=\frac{\operatorname{FFT}(\delta)_{(n-m)\bmod N}}{N}\,\Psi_m^{\mathsf H}K_b\Psi_n,\qquad \frac{df_*}{d\delta_j}=-\frac{g_{\delta_j}}{g_f}`,
      derive: [
        "WaveBasis.project 在质量归一的物理扇区振型上投影可变部分刚度。system 用刚度偏差的离散 Fourier 系数耦合波对，外载进入 eo 对叶片数取模的行波。",
        String.raw`令 $D=(1+i\eta)K+A$，求 $(D-(2\pi f)^2I)x=b$。无反馈时用 Hermitian 特征分解。有常量非正规反馈时投影要用 $V^{-1}b$，特征向量条件数超过 $10^6$ 时 sweep 转直接法。`,
        String.raw`对单个叶片 $y=cx$，取 $g=\operatorname{Re}(\overline y y_f)$。用同一 LU 解 $x_f$，其右端是 $8\pi^2 f x$。blade_peak 在正负斜率之间用 Brent 法求 $g=0$ 并检查负曲率。`,
        "对峰值条件作隐式微分，得到频率导数。幅值导数在驻点处只需固定频率偏导。扰动单片刚度后须重新定位同一局部峰，再以中央差分核对。",
      ],
      example:
        "test_wave_mistuning 中孤立模态初始峰频 1 Hz，相对刚度增加 0.21 后得到 √1.21=1.1 Hz，频率导数为 1/2.2 Hz，每单位相对刚度计。再对照五扇区整环直接组装的解，验证负发动机阶次的相位。",
      limit:
        "假设基底、结构损耗和反馈固定。局部峰的导数不会自动处理主导叶片切换、平顶或多峰交叉。材料变化若改变静平衡，应另行复算。",
      cost: "降阶维数 r 的稠密谱分解约 O(r³)，可复用极点做多频点求和。峰值求导在一个频点上共享 LU，分别回代各片刚度方向。",
      sources: ["nhp/fem/mistuning.py"],
      refs: ["docs/blade_mistuning.md", "docs/rotor_peak.md", "docs/rotor_material.md"],
      casePath: "research/mistuning/peak_gradient.py",
      test: "tests/test_wave_mistuning.py",
      quiz: {
        q: "所有叶片同时改变相同的相对刚度，理想循环模型中新增哪些耦合？",
        options: ["所有波对等强耦合", "只有正负一阶之间", "只有同阶块变化"],
        answer: 2,
        why: "常量序列的 FFT 只有零阶项，空间阶差非零时耦合系数为零。",
      },
    },
    {
      id: "d27",
      title: "窄频带动态凝聚与余项",
      question: "怎样用一次消去块分解，近似整条频带里远离共振的坐标？",
      intuition:
        "在频带内可能共振的坐标保持显式求解。其余坐标对频率的变化较平缓，可在平方角频率中心展开，使每个频点只需求解小得多的系统。",
      math: String.raw`s=(2\pi f)^2=c+rt,\quad H=D_{hh}-cI,\quad HX_0=[b_h,-D_{h\ell}],\qquad HX_j=rX_{j-1}`,
      derive: [
        String.raw`把 $(D-sI)x=b$ 的坐标分成保留组和消去组。用平方角频率两端定义中心 $c$ 与半径 $r$，设 $w=[1;x_\ell]$。`,
        String.raw`以 $x_h\approx\sum_{j=0}^p t^j X_jw$ 代入消去组方程，比较各阶即得递推。CondensedBand 对 $H$ 只做一次 LU。`,
        String.raw`将多项式代回保留组并同时预投影观测量。逐频解低维系统，在精确算术下，遗留的高块缺陷范数为 $r|t|^{p+1}\|X_pw\|$。`,
        "用 recover=True 恢复完整坐标，在原始矩阵上另算平衡。若边缘无法达标，缩窄频带、升阶或把危险模态移入保留组。",
      ],
      example:
        "手算解耦的高块 Dhh=10、c=2、r=1、右端 1。在 t=1 频带端点，零阶近似为 1/8，一阶为 9/64，精确值为 1/7。一阶高块残差为 1/64。TD-45 排列筛选使用 503.76 至 553.76 Hz，可按同样方法核对两端。",
      limit:
        "要求质量已归一化，D、载荷与测点固定。遗漏带内共振时展开可能发散。高块余项为零也无法排除保留组的频率舍入误差。",
      cost: "消去组维度 h、保留维度 m 时，构建主要为 O(h³+(p+1)h²(m+1))，随后每频点的稠密求解约 O(m³)，多项式求值和测点投影另计。",
      sources: ["nhp/fem/band.py"],
      refs: ["docs/blade_mistuning.md", "docs/rotor_batch.md"],
      casePath: "research/mistuning/arrangement.py",
      test: "tests/test_condensed_band.py",
      quiz: {
        q: "频带中心应对哪一个量取上下界平均？",
        options: ["平方角频率", "振幅", "以 Hz 计的频率"],
        answer: 0,
        why: "单位质量的动刚度随平方角频率作线性移位，矩展开围绕这个变量进行。",
      },
    },
    {
      id: "d28",
      title: "批量凝聚、混合精度与峰值筛选",
      question: "一批失谐排列在同一网格上扫频，怎样避免选错控制叶片？",
      intuition:
        "离网格点最近的峰天然占优势。把候选峰的局部形状也纳入比较，就能区分采样位置的偏差与真实幅值差。大批量计算还须把低精度求逆带来的缺陷单独计入。",
      math: String.raw`X\gets X+\widetilde H^{-1}(B-HX),\qquad P(t)=\sum_{k=0}^4 c_k t^k,\quad t\gets t-\frac{P'(t)}{P''(t)}`,
      derive: [
        "batch_band 将保留坐标排在前面，以样本、频点为批量维。输入 D 所在设备决定 NumPy 或 CuPy 路径。载荷、测点和频率网格在所有样本间共享。",
        "mixed=True 仅对小型消去块以 complex64 求逆，转回 complex128 后对各矩方程作一次缺陷修正。合计低块缺陷、矩方程误差与尾项。recover=True 另将重建场回代原系统。",
        "grid_peaks 对均匀网格上的非负幅值操作。选取足够接近通道最高值的内峰，用中心及左右各两点拟合归一化幅值平方。通过严格凹性检查后做四次 Newton 更新。",
        "只接受落在相邻步长内、斜率足够小且提高峰值的候选。按通道与原最大样本比较。再将排名靠前的布局交给更密网格和直接求解核实。",
      ],
      example:
        "test_batch_band 设 t=f−10，两片叶片的幅值平方为 12−t² 与 12.01−(t−0.21)²。步长 0.5 时第一片的样本峰更大。五点拟合后第二片在 10.21 Hz 的峰值平方为 12.01，超过第一片的 12。这里是可解析的插值测试。",
      limit:
        "插值没有求解新频点的原方程。网格之间完全漏采的尖峰无法由五点拟合恢复。病态消去块可能使混合精度失败，需转双精度或调整保留组。",
      cost: "样本数与频点数共同扩大批量小系统存储。批量并行可分摊内核启动，必须在相同频带、容差和回代范围下比较含传输的总时间。",
      sources: ["nhp/fem/batch_band.py", "nhp/fem/band.py"],
      refs: ["docs/rotor_batch.md", "docs/rotor_peak.md"],
      casePath: "research/mistuning/layout_batch.py",
      test: "tests/test_batch_band.py",
      quiz: {
        q: "一个内峰比另一个内峰的网格幅值低，为什么仍考虑拟合它？",
        options: ["低峰总是更稳定", "真实峰可能偏离网格且高于当前样本最大值", "拟合必然降低幅值"],
        answer: 1,
        why: "离散最大值同时受峰高、峰宽和网格相位影响。竞争峰要分别精化，再回到原方程复算。",
      },
    },
  ],
);
