window.COURSE.push(
  ...[
    {
      id: "e01",
      title: "独立算例与多层并行",
      question: "有八个可用核心时，是让八个算例同时跑，还是给一次线性求解开八个线程？",
      intuition:
        "先画依赖关系。不同算例通常可以独立执行。单条延拓曲线的下一步却需要上一步的切线与支路。若在外层开多个进程，内层 BLAS 又各开一批线程，等待和争用可能抵消并行收益。",
      math: "T_{\\mathrm{batch}}\\ge\\max\\!\\left(\\max_i t_i,\\frac{\\sum_i t_i}{J}\\right),\\qquad N_{\\rm workers}\\approx Jp",
      derive: [
        "假设每个任务耗时 $t_i$ 固定、彼此独立，调度器有 $J$ 个槽位。批次无法短于最长任务，也无法短于总工作量除以槽位数。每个任务若同时启用 $p$ 个数值线程，预算要按 $Jp$ 估计。",
        "nhp.tools.Benchmark 用 ThreadPoolExecutor 组织独立算例对。每个工作线程按顺序为 ad、analytic 启动隔离子进程。避免共享模型可变状态，也让两种实现有自己的输出目录。",
        "在启动子进程前，把 OMP_NUM_THREADS、MKL_NUM_THREADS、OPENBLAS_NUM_THREADS 都设为 1。它们约束不同线程运行库，实际并行度仍需核实。用全新输出目录分别比较 jobs 为 1、2、4 的批次总墙时。",
      ],
      example:
        "运行 python -m nhp.tools.Benchmark --demo 10 13 --jobs 2。两套后端共四次工作进程调用，最多同时运行两套算例。假设两对合计各需 30 s 和 10 s，理想批次下界为 30 s，相对串行 40 s 最多约 1.33 倍。这是调度算例，未测硬件速度。",
      limit:
        "已有 summary.json 会被复用，重复使用相同目录容易把读缓存误当重算。单工况 IO、内存、温度和共享 GPU 均会改变任务时间。对延拓点直接分片还可能改变所跟踪的分支。",
      cost: "每个子进程独立加载解释器、模型和运行库。峰值内存约随并发数增长。用单次延迟和每小时完成的有效工况数分别评价内外层并行。",
      sources: ["nhp/tools/Benchmark.py", "nhp/tools/notebooks.py", "nhp/timing.py"],
      refs: ["docs/examples.md", "docs/contact_wide.md"],
      casePath: "nhp/tools/Benchmark.py",
      test: "tests/test_timing.py",
      quiz: {
        q: "一个任务对内部按顺序执行两个后端，同时开 3 个任务对，每个后端各用 4 个计算线程，粗略预算是多少？",
        options: ["24 个同时工作的数值线程", "12 个同时工作的数值线程", "3 个同时工作的数值线程"],
        answer: 1,
        why: "同一任务对的两个后端没有重叠执行，估算为 $3\\times4$，另计调度与运行库常驻线程。",
      },
    },
    {
      id: "e02",
      title: "PyTorch 多线程稀疏乘法",
      question: "为什么把稀疏矩阵交给更多 CPU 线程，PCG 不一定等比例加速？",
      intuition:
        "每个非零元只产生一次乘加，却要读取数值、列号和对应向量分量。矩阵行可以并行，下一步的步长还必须等所有行的内积归约完成。",
      math: "q=Ap,\\qquad \\alpha=\\frac{r^\\mathsf T D^{-1}r}{p^\\mathsf Tq},\\qquad x\\gets x+\\alpha p,\\quad r\\gets r-\\alpha q",
      derive: [
        "research/sparse_solvers/threaded.py 在上下文内调用 torch.set_num_threads，保存并最终恢复原线程数。将 SciPy 的 CSR 行指针、列号和数值经 torch.from_numpy 交给 torch.sparse_csr_tensor，启用 check_invariants。",
        "使用正对角的倒数作 Jacobi 预条件器。用 torch.mv(matrix,p,out=q) 与向量原位更新复用三个工作向量。每次点积、范数及曲率检查都是同步依赖。",
        "回到稀疏求解对照程序，选 Torch-J-8 与 CPU-J。必须固定载荷、初值和步数预算，独立重算 $b-Ax$。用同一组问题再改变线程数，观察是否达到内存带宽上限。源码链接里的 nhp/fem/pcg.py 是独立实现，提供真残差检查，可用作对照。",
      ],
      example:
        "线程回归取 $A=\\operatorname{diag}(10^{-6},1,10^6)$，$b=(1,2,3)$。Jacobi 恰好消去全部尺度差，首步得 $(10^6,2,3\\times10^{-6})$。换成带非零副对角的矩阵，就不能根据这个例子预期一步收敛。",
      limit:
        "正对角不足以保证正定。对 $A=\\begin{bmatrix}1&2\\\\2&1\\end{bmatrix}$ 与 $b=(1,-1)$，初始曲率为 −2，程序报错。该线程设置影响整个进程，作用域内每次只运行一个求解，避免其他 Torch 任务同时修改配置。",
      cost: "若数值是 float64、列号 int32，逐非零元至少要读 12 字节矩阵数据，只产生约 2 次浮点运算。忽略行指针、向量取数并假设矩阵从内存读一次，算术强度的理想估计约 0.167 FLOP/字节。",
      sources: ["nhp/fem/pcg.py"],
      refs: ["docs/fem.md", "research/sparse_solvers/README.md"],
      casePath: "research/sparse_solvers/run.py",
      test: "tests/test_threaded_pcg.py",
      quiz: {
        q: "PCG 到达步数上限并返回向量，能直接判定收敛吗？",
        options: ["可以，只要没有出现异常", "可以，只要对角元全正", "要重算原系统残差并与目标比较"],
        answer: 2,
        why: "threaded 基线到预算也返回近似值。递推残差与真残差、能量误差及目标量的差异要单列检查。",
      },
    },
    {
      id: "e03",
      title: "向量化反传与分块雅可比",
      question: "对数百个力谱输出求导，一次放入所有单位向量会遇到什么瓶颈？",
      intuition:
        "反向自动微分直接计算的是输出加权和的梯度。对一组权向量成批反传，能摊薄 Python 调用开销，但中间的频域变换也会随批量扩张。",
      math: "F:\\mathbb R^n\\to\\mathbb R^m,\\qquad \\nabla_x(e_i^\\mathsf T F)=J^\\mathsf T e_i,\\quad L=\\left\\lceil m/b\\right\\rceil",
      derive: [
        "先用局部 DOF 筛掉和力元无关的坐标，得到实际需要反传的输出数 $m$。AutoAFT._differentiate_columns 按每组至多 $b=16$ 个输出构造单位阵，最后一组按余数缩小。",
        "调用 torch.autograd.grad，令 is_grads_batched=True，使每一行单位权同时启动一次向量雅可比积。保留计算图以便处理后续组，create_graph=True 允许继续求二阶方向变化。",
        "各组结果重排为输入轴在前、输出轴在后，再由调用者按约定装配。用随机方向验证 $w^\\mathsf T(Jv)=(J^\\mathsf T w)^\\mathsf Tv$，并把 $Jv$ 与力的中心差分作独立核对。",
      ],
      example:
        "在基础算例的导数对照中，假设一支局部投影有两个活动通道，$H=8$，每阶含余弦、正弦两个槽位。$m=2\\times9\\times2=36$，权阵批宽依次为 16、16、4。检查直流正弦占位的输出与梯度都为零。",
      limit:
        "分组不会修复非光滑切换处的不唯一导数。若只为 Krylov 方法求一次 $Jv$，显式构造所有 $m$ 行可能浪费大量工作。确认接口返回的是 $J$ 还是其转置。",
      cost: "每组的单位种子矩阵只占 $O(b^2)$，反传中间量另计。若最终仍保存整个雅可比，输出存储还有 $O(mn)$，并未因分组而消失。",
      sources: ["nhp/forces/auto/projection.py", "nhp/forces/projection.py"],
      refs: ["docs/derivatives.md", "docs/examples.md"],
      casePath: "demo/compare_derivatives.py",
      test: "tests/test_analytic_derivatives.py",
      quiz: {
        q: "只需要一个标量目标对大量输入的梯度，哪种方式最直接？",
        options: ["以目标权向量做一次反传", "分别扰动每个输入再排序", "显式构造整个 Hessian"],
        answer: 0,
        why: "标量目标的一阶导数可由链式法则写成一次 $J^\\mathsf Tw$，无需构造其余输出行。",
      },
    },
    {
      id: "e04",
      title: "从弱式到 Warp 有限元装配",
      question: '调用 backend="warp" 后，哪些工作留在设备上，哪些结果会回到 SciPy？',
      intuition:
        "装配负责将每个单元上的局部积分累加到全局矩阵。NHP 允许替换这一步，并让后续求解器继续接收原有的稀疏矩阵类型。",
      math: "K_{ij}=\\int_\\Omega\\!\\left[\\lambda\\,\\nabla\\!\\cdot N_i\\,\\nabla\\!\\cdot N_j+2\\mu\\,\\varepsilon(N_i):\\varepsilon(N_j)\\right]dV",
      derive: [
        "这里 $N_i$ 是向量形函数，$\\varepsilon(u)=(\\nabla u+\\nabla u^\\mathsf T)/2$。一致质量采用 $\\int\\rho N_i\\cdot N_j\\,dV$。输入网格先检查几何、节点顺序和积分点 Jacobian。",
        '在仓库根目录安装 python -m pip install ".[warp,fem]"。通过 assemble_t4 或 assemble_h8 指定 backend="warp" 和 device="cpu"。可用 CUDA 时只改变 device 复测。默认主机对照为 scikit-fem。',
        "_blocks 在 wp.ScopedDevice 内建立 Tetmesh 或 Hexmesh、一阶向量空间及试验函数。fem.integrate 对 T4 取二阶积分规则，H8 在参考立方体每方向取两点。",
        "设备按节点对保存 $3\\times3$ 块。_csr 读取末行指针限定的有效块，转成 SciPy BSR 再转 CSR 并消除显式零项。后续求解是否加速取决于调用者选用的求解接口。",
      ],
      example:
        "单个单位四面体体积为 $1/6$，密度取 6，总质量为 1。令所有节点沿 x 方向作单位平移 $t$，应有 $t^\\mathsf T M t=1$、$Kt\\approx0$。再用装配基准对比两后端的矩阵、模态残差和复频响。",
      limit:
        "检查一个 H8 中心点的行列式不能排除局部翻转。矩阵一致也只检验同一网格离散。频响接近共振时，微小矩阵扰动可能放大成显著的响应差异。",
      cost: "每个有效节点块要保存 9 个双精度数。若主机需要 CSR，结果传回、块格式转换以及零项清理都计入装配边界。首轮还可能包括 JIT 编译。",
      sources: ["nhp/fem/assembly.py", "nhp/fem/warp.py"],
      refs: ["docs/fem.md", "docs/warp_static.md"],
      casePath: "research/cuda_fem/benchmark.py",
      test: "tests/test_fem_backends.py",
      quiz: {
        q: "使用 assemble_t4 的 Warp 后端，返回的 FEMatrices 包含什么？",
        options: ["自动完成模态求解后的频率", "主机上的稀疏质量与刚度矩阵", "只有设备上的位移"],
        answer: 1,
        why: "该装配入口把有效块转换为 SciPy CSR。需要让矩阵常驻设备做静力时，可另外构造 WarpStatic。",
      },
    },
    {
      id: "e05",
      title: "驻留块稀疏矩阵的静力求解",
      question: "同一结构承受多组载荷，为什么可以只装配一次，又怎样保留共轭梯度所需的对称性？",
      intuition:
        "把三维节点的三个分量放在同一个块中。固支只改变某些分量的可动性，无需重排所有节点。对行和列同时施加约束，就能继续使用相同的块结构。",
      math: "P=\\operatorname{diag}(1_{\\rm free}),\\qquad A=PKP+I-P,\\qquad Au=Pf",
      derive: [
        "对每个连通实体，_supports 提取受限坐标上的三平移、三转动刚体基，检查秩为 6。单纯数出六个约束仍可能留下刚体转动。",
        "WarpStatic 调用 _blocks 只装配刚度。_constrain 每个线程处理一个节点块行，约束分量对应的行列同时清零并将该对角置为 1，得到对称矩阵 $A$。",
        '构造一次 preconditioner(k,"diag")。每次 solve 输入全长节点序载荷，清零受限分量，按载荷范数归一化后从零解起步。恢复尺度后用 bsr_mv 重算真残差，超过容差抛出异常。',
      ],
      example:
        "单元顶点为原点和三个单位轴点，固定前三节点，$E=10$、$\\nu=0.25$。Lamé 常数均为 4，体积为 $1/6$，顶点 z 向刚度为 2。加 1 的载荷得位移 0.5。测试再给固定点加 $10^8$，自由位移应保持不变。",
      limit:
        "仅支持齐次位移约束与约束后正定的系统。共点连接形成的内部机构可能通过整体刚体秩检查。载荷作用在支座上的分量被投影消去，求支反力还需原始系统。",
      cost: "记装配与预处理时间为 $T_a$，一次求解为 $T_s$，同一系统下 $m$ 组载荷的平均代价为 $T_s+T_a/m$。材料、边界或几何改变后需重建。",
      sources: ["nhp/fem/warp_static.py", "nhp/fem/warp.py", "nhp/fem/pcg.py"],
      refs: ["docs/warp_static.md"],
      casePath: "research/cuda_fem/warp_static.py",
      test: "tests/test_warp_static.py",
      quiz: {
        q: "为什么不能简单把固定坐标的行改成单位行，保留原来的列？",
        options: ["这样会增加非零元总数", "求解器会自动修复所有列", "可能破坏矩阵对称性，PCG 前提失效"],
        answer: 2,
        why: "固定行置零后，自由行中的对称对应项还在。左右同时乘投影矩阵能保留对称结构。",
      },
    },
    {
      id: "e06",
      title: "无矩阵 T4 与原子累加",
      question: "如果最终只需要 $Ku$，为什么还要先在全局存储每个单元的刚度项？",
      intuition:
        "四面体的一阶形函数梯度在单元内恒定。给定四个节点的位移，可以直接从应变与应力算出单元内力。多个单元共享节点，最后一步必须避免并发写入丢项。",
      math: "L=\\sum_{i=0}^3u_i g_i^\\mathsf T,\\qquad \\sigma=\\lambda\\operatorname{tr}(L)I+\\mu(L+L^\\mathsf T),\\qquad f_i=V\\sigma g_i",
      derive: [
        "用三个边向量作行构造 $J$，体积为 $\\det J/6$。$g_1,g_2,g_3$ 取 $J^{-1}$ 的列，$g_0$ 是其和的负值。主机预先保存梯度、体积和自由坐标映射。",
        "WarpT4._apply 先处理 $z=\\beta y$ 的部分，注意输出可能与 $y$ 共用内存。_elastic 中一个 wp.tid() 对应一个单元，受限分量读取零，其余按紧凑索引读取。",
        "每个线程根据上式得到四个三分量内力。用 wp.atomic_add 累加到共享自由坐标，完成 $z\\gets z+\\alpha Ku$。若直接赋值，后写入的线程会覆盖其他单元贡献。",
      ],
      example:
        "仍用单位四面体，只释放 x 轴顶点的三个坐标。$E=10,\\nu=0.25$ 时，op.free 为 [3,4,5]。对 [1,1,1] 调 op.matvec，得到 $[2,2/3,2/3]$。在两单元共享面例中再用独立装配切出相同自由坐标对照。",
      limit:
        "原子加保证更新不会被覆盖，但加法顺序可能改变末位。核验应比较物理残差与位移相对差。无矩阵路径仍需网格、梯度、体积和工作向量，且这里仅支持 T4。",
      cost: "缓存每个单元的 12 个梯度分量和体积需 104 字节双精度数据，另计索引。若逐单元存一个完整 $12\\times12$ 块，数值本身需 1152 字节。真实全局 CSR 会合并共享项，不能将两数之比当作内存实测值。",
      sources: ["nhp/fem/warp_t4.py", "nhp/fem/assembly.py"],
      refs: ["docs/warp_t4.md"],
      casePath: "research/cuda_fem/warp_t4.py",
      test: "tests/test_warp_t4.py",
      quiz: {
        q: "将共享节点写入改成普通赋值，会首先破坏什么？",
        options: ["不同单元内力的装配求和", "单元形函数的梯度公式", "节点编号的整数精度"],
        answer: 0,
        why: "同一节点属于多单元时，所有贡献都要进入相同的自由坐标，覆盖写入会直接改变算子。",
      },
    },
    {
      id: "e07",
      title: "Jacobi 缩放与双残差验收",
      question: "大载荷方向已经平衡，为什么弱方向仍可能存在明显误差？",
      intuition:
        "一个刚度极大的自由度往往贡献很大的欧氏力范数，容易掩盖柔软方向的失衡。检查原量纲力残差的同时，用对角尺度再看一次，能发现另一类问题。",
      math: "D=\\operatorname{diag}K,\\quad S=D^{-1/2},\\quad \\rho=\\frac{\\|r\\|}{\\|b\\|},\\quad \\rho_S=\\frac{\\|Sr\\|}{\\|Sb\\|},\\quad r=b-Ku",
      derive: [
        "从单元内力公式取对角，节点 $i$ 的分量 $a$ 贡献为 $V[\\mu\\|g_i\\|^2+(\\lambda+\\mu)g_{ia}^2]$。用 numpy.add.at 在主机累加，再把对角逆传给设备。",
        "Warp 的内层 cg 使用未缩放残差。根据 $\\|Sr\\|\\le\\max_i S_{ii}\\|r\\|$，把请求的相对容差乘以 $\\min(1,\\|Sb\\|/(\\max_i S_{ii}\\|b\\|))$ 给出保守目标。",
        "求解后再做一次完整的无矩阵作用，把 $Ku$ 和位移带回主机重算两种比值。只有 max(raw,scaled) 达标才令 PCGResult.converged 为真。与另一个装配器的交叉核验在研究脚本中完成。",
      ],
      example:
        "先做两方向构造，$D=\\operatorname{diag}(10^{12},1)$、$b=(10^6,1)$、$r=(0,10^{-3})$。普通相对残差约 $10^{-9}$，缩放后约 $7.07\\times10^{-4}$。再执行 python -m research.cuda_fem.warp_t4 --device cpu --size 10 --repeat 3，检查位移和 $b^\\mathsf T u$。",
      limit:
        "这两个指标都无法直接约束每个测点的相对位移误差。迭代预算耗尽仍可能返回近似向量。也不要将线性静力柔度 $b^\\mathsf Tu$ 与逐渐加载的储能 $b^\\mathsf Tu/2$ 混用。",
      cost: "额外一次刚度作用及主机回传换取独立于递推量的残差。缩放差别很大时保守内阈值可能导致更多迭代，需记录步数和双指标。",
      sources: ["nhp/fem/warp_t4.py", "nhp/fem/pcg.py"],
      refs: ["docs/warp_t4.md", "docs/reuse_and_checks.md"],
      casePath: "research/cuda_fem/warp_t4.py",
      test: "tests/test_warp_t4.py",
      quiz: {
        q: "为什么先收紧内层相对阈值，最后还要重算残差？",
        options: ["矩阵必须重装配两次", "浮点递推残差可能偏离真实的 $b-Ku$", "为了改变原方程右端"],
        answer: 1,
        why: "保守阈值来自范数不等式，它不能消除递推误差，也不能保证预算充足。",
      },
    },
    {
      id: "e08",
      title: "FP64 乘积余项与补偿求和",
      question: "两项大力几乎抵消时，再用双精度算一次矩阵乘法就足够吗？",
      intuition:
        "精度可能在两个不同位置丢失。一是乘积先舍入，二是状态更新时把微量位移合并到大背景。前者需要恢复乘积尾数，后者需要把状态分成高低两部分保存。",
      math: "p=\\operatorname{fl}(ax),\\qquad e_p=\\operatorname{fma}(a,x,-p),\\qquad s=\\operatorname{fl}(h+p),\\quad e_s=(h+p)-s",
      derive: [
        "将每个状态写成 $x+x_{\\rm lo}$。先算高位乘积 $p$，再用融合乘加只舍入一次，恢复乘积与 $p$ 的差。另加 $a x_{\\rm lo}$ 补入状态修正。",
        "用 TwoSum 恢复加法误差。令 $z=s-h$，则程序求 $(h-(s-z))+(p-z)$。在正常范围、逐步正确舍入的前提下，该式可取回加法尾数。不要直接以同样精度重复 $h+p-s$。",
        "Warp 的 _apply 逐行逐列累计头部与尾部，最后再分出结果高低位。模块关闭 fast_math 和隐式乘加融合，仅显式的乘积余项调用 fma。保持两份输出继续后续运算。",
      ],
      example:
        "热环文档先给出极小反例。令 $s=2^{-27}$，精确的 $(1+s)(1-s)-1=-2^{-54}$。普通双精度先把乘积舍到 1，差变成零。另一例先存 $1+2^{-56}$ 也会舍成 1，乘积补偿对已丢掉的状态无能为力。",
      limit:
        "单个低位累加器仍有舍入误差，极端下溢、溢出或高度重叠的状态分量需单独处理。用有理数小例和主机残差独立复核，不能把补偿当作精确算术。",
      cost: "每个非零元多出若干加减、显式 FMA 和低位读取。$p$ 列实输入的工作量仍为 $O(p\\,\\mathrm{nnz})$。是否值得取决于验收是否受相消控制。",
      sources: ["nhp/fem/warp_compensated.py", "nhp/fem/residual.py", "nhp/_roundoff.py"],
      refs: ["docs/compensated_csr.md"],
      casePath: "research/sparse_solvers/compensated.py",
      test: "tests/test_warp_compensated.py",
      quiz: {
        q: "状态更新时已经把 $1+2^{-56}$ 舍入为 1，应怎样保住微小增量？",
        options: [
          "只改用更快的稀疏乘法",
          "在已舍入的 1 上重复乘法补偿",
          "从更新开始把修正保存在独立低位",
        ],
        answer: 2,
        why: "输入值若已完全相同，后续算子无法判别哪些坐标原先含修正量。高低位需要贯穿整个更新过程。",
      },
    },
    {
      id: "e09",
      title: "设备缓冲区与内存重叠",
      question: "同一个补偿算子重复作用一千次，怎样避免每一轮都分配并搬运四个数组？",
      intuition:
        "区分固定矩阵、会改变的状态和可复用的输出缓冲区。只要数据仍留在设备上，下一个核就能接着处理。调用方同时接手了缓冲区生命周期和读写顺序的责任。",
      math: "A\\in\\mathbb R^{m\\times n},\\quad X,X_{\\rm lo}\\in\\mathbb R^{n\\times p},\\quad Y,Y_{\\rm lo}\\in\\mathbb R^{m\\times p},\\quad B=16p(n+m)",
      derive: [
        "用实 float64 的 SciPy CSR 构造 CompensatedCSR。它持有独立矩阵快照。主机入口 apply 接受向量或列块，自动将复数实部、虚部拆成相邻实列，返回高低位两组 NumPy 数组。",
        "设备入口 apply_device(x,low,out,tail) 需要同设备、连续、二维的 wp.float64 缓冲区。单列仍保留第二维。每个线程负责一个输出行与一列，行内顺序累加。",
        "检查内存地址区间。两个只读输入可以共享，输出不能与其他输出、任一输入或矩阵重叠。CUDA 上本次提交使用当前流，下游同流消费，或先显式同步再由其他流或主机读取。",
      ],
      example:
        "在补偿 CSR 测试中，$8\\times13$ 矩阵乘 6 列实向量，四组数组合计 $16\\times6\\times21=2016$ 字节。换成热环的 $2^{20}$ 行方阵和两列实数，四组数组约 64 MiB，另计矩阵与运行库。",
      limit:
        "设备入口省去主机双向复制与有限值扫描。复用缓冲区前需保证上次计算已完成，并在最终验收前检查两部分有限性。修改原 SciPy 矩阵不会自动改写设备快照。",
      cost: "若普通接口每次都传两份输入和两份输出，仅这些缓冲区的往返字节量便等于上式的 $B$。设备接口节省传输的同时保留常驻空间。短行多、长行少的矩阵还可能有线程负载不均。",
      sources: ["nhp/fem/warp_compensated.py"],
      refs: ["docs/compensated_csr.md"],
      casePath: "research/sparse_solvers/compensated.py",
      test: "tests/test_warp_csr_buffers.py",
      quiz: {
        q: "两个不同的数组对象能否保证可安全地分别用作输入和输出？",
        options: ["不能，切片可能共享部分地址", "能，名称不同就足够", "能，只要形状相同"],
        answer: 0,
        why: "二维缓冲区可能只是同一底层分配的不同视图，需要检查完整字节区间。",
      },
    },
    {
      id: "e10",
      title: "用 CuPy 筛查近共振残差",
      question: "扫频的每一列都要调用昂贵的高精度主机求和吗？",
      intuition:
        "接近共振时，刚度项和惯性项可能抵消。若设备上的误差余量足够小，可以对目标残差作出决定。最靠近验收线、最难判断的列仍交给主机复算。",
      math: "r=b-Kx+\\sigma Mx,\\quad q=\\|\\widehat r\\|_2,\\quad t=\\mathrm{rtol}\\,\\|b\\|_2,\\quad E<\\min(|q-t|,10^{-3}q)",
      derive: [
        "ShiftedKrylov 开启 cuda_replay=True 后，在存在相消风险且需要判定阈值时进入 _replay。首次将固定实数 CSR 矩阵 $K,M$ 和复载荷 $b$ 放在当前设备。每列只更新复位移与移位。",
        "_CudaReplay 用 cupy.RawKernel 编译 CUDA 核，每块 128 个线程，每线程一行。分开累计实部与虚部。三因子 $m_{ij}\\sigma x_j$ 要先分解移位与状态的乘积，再把两部分各乘质量项，保留乘积和加法余项。",
        "设 $N=1+2d_K+8d_M$，其中 $d$ 为最大行宽。用展开项绝对值之和 $S$、行数 $n$ 和 $\\epsilon=2^{-52}$ 构造 $E=8\\epsilon^2(N+1)^2\\|S\\|_2+16(n+1)\\epsilon\\max(q,t)$。满足上式才采用筛查结果，采用的结果也可能明确指示不合格。",
      ],
      example:
        "测试取 $K$ 的对角元 $2^{40}+1$、非对角元 $-2^{40}$，两维 $b$ 全为 1、$x$ 全为 $1+2^{-20}$，移位取 0。逐项舍入可能给零残差，真实每行是 $-2^{-20}$。把目标恰好设为真实残差范数，应发生主机回退。",
      limit:
        "部署需 CuPy、可用 CUDA 设备与运行时编译器。异常尺度、过宽行、恰好为零和近阈值结果会触发数值回退。基构造、正交化和最终范数仍在主机。检查 cuda_checks 和 cuda_fallbacks，避免误报设备工作量。",
      cost: "设备缓存只对固定的矩阵与载荷有效。每列仍要传入一列复数、传回残差和绝对值和。若大多列都要回退，额外搬运和筛查可能使总时间变长。",
      sources: ["nhp/fem/_cuda_replay.py", "nhp/fem/shifted.py", "nhp/fem/residual.py"],
      refs: ["docs/reuse_and_checks.md"],
      casePath: "research/sparse_solvers/gyro.py",
      test: "tests/test_cuda_replay.py",
      quiz: {
        q: "当设备返回的残差范数恰等于目标时，怎样处理？",
        options: ["直接通过", "交给主机完整求和", "将相对容差放宽十倍"],
        answer: 1,
        why: "这时判定余量 $|q-t|$ 为 0，设备筛查无法保证舍入误差不改变结论。",
      },
    },
    {
      id: "e11",
      title: "CUDA Graph 重放一次 PCG",
      question: "为什么把一轮迭代录成图，还有必要每一步和主机通信？",
      intuition:
        "图能减少重复提交核函数的开销，但 PCG 的步长、方向和停机时刻仍依赖当前数据。该实验只固定一步内的操作顺序，保留逐步收敛检查。",
      math: "q_k=Ap_k,\\quad \\alpha_k=\\rho_k/(p_k^\\mathsf Tq_k),\\quad r_{k+1}=r_k-\\alpha_k q_k,\\quad \\rho_k=r_k^\\mathsf TD^{-1}r_k",
      derive: [
        "research/sparse_solvers/graph.py 的 graph_solver 要求规范的 float64 CSR 和 int32 行列索引。新建独立流及私有显存池，准备 $x,r,p,q,z$ 工作向量和设备上的点积标量。对照阅读 nhp/fem/pcg.py 中独立求解器的残差复核机制。",
        "用 CuPy ElementwiseKernel 每线程计算一行稀疏乘法，ReductionKernel 计算双精度内积。先执行一步完成核加载，等待流完成，再在 begin_capture 与 end_capture 之间录入同样一步。",
        "新载荷进入前重置 $x=0,r=b,p=D^{-1}r$ 和 $\\rho$。循环调用 graph.launch(stream)，以 err.item() 读取 $\\|r\\|^2$ 和平方目标比较。退出作用域前同步并释放图，防止指针失效。",
      ],
      example:
        "在稀疏 solver 对照中比较 GPU-J 与 GPU-Graph。先用 $A=\\operatorname{diag}(2,4)$ 和 $b=(2,8)$ 验证首步给 $(1,2)$。复用图改成 $-b$，结果应反号，若保留上轮的 $p$ 或 $\\rho$ 就会失败。",
      limit:
        "图回放不会验证正定性，正对角和规范存储只检查输入的一部分。最后要独立复算真实残差。对照同时改变了稀疏乘法与归约核，耗时之差不能全归因于图捕获。",
      cost: "捕获成本需要由后续多步或多载荷摊销。每步一次图提交仍包含多个设备运算和一次主机标量读取。长行可能拖慢一行一线程的稀疏乘法。",
      sources: ["nhp/fem/pcg.py", "nhp/fem/residual.py"],
      refs: ["research/sparse_solvers/README.md", "docs/fem.md"],
      casePath: "research/sparse_solvers/run.py",
      test: "tests/test_sparse_solvers.py",
      quiz: {
        q: "更换右端后，重放同一张图之前必须做什么？",
        options: ["重新编号所有未知量", "将矩阵全部转为稠密格式", "重置依赖右端的工作向量和标量"],
        answer: 2,
        why: "图记录操作及其依赖的地址。更新工作区的内容才能让相同计算图解一个新的方程。",
      },
    },
    {
      id: "e12",
      title: "Warp 的单切向接触与方向乘积",
      question: "为什么只给位移一个小扰动，法向运动也会改变未来多个相位的切力？",
      intuition:
        "滑块最后一次触及摩擦边界的相位决定了此后粘着段的偏置。设备核先找出这些历史索引，然后用它们重建切力和扰动，避免在每次方向作用时重算粘滑历史。",
      math: "\\delta T_i=k_x(\\delta x_i-\\delta x_r)+s_r\\mu k_y\\,1_{n_0+k_yy_r>0}\\,\\delta y_r",
      derive: [
        '用 cfg = HBConfig(3,97,"analytic") 和 law = Friction((0,1),2,4,0.15,0.3) 构造单对样本模型。WarpContact 只接受连续编号、互不重叠的耦合切向和法向对，a0 为 None，integration 为 "aft"。',
        "_synthesis 以相位和通道为二维线程索引重构时程。_bounds 并行算出每个接头的偏置上下界与法向斜率。_period 在每个接头先推进偏置区间的两个端点，再以末端区间的中点重放，逐样本记录活动索引。",
        "_shear 按相位与接头取对应历史样本 $r$，上下界方向 $s_r=\\pm1$。若全粘偏置有两个参考端点，平均两端的贡献。方向模式只读取基态索引，最后 _analysis 计算力谱和方向力谱。",
      ],
      example:
        '安装 warp-lang 后，可先在 CPU 上构造 op = WarpContact([law], cfg, device="cpu")。调用 op.evaluate(d,v) 返回力和固定分支上的导数作用。令 $k_x=2,k_y=4,\\mu=0.3$，参考样本正压且 $s_r=1$。只在该样本增加 0.01 的法向微扰，保留此端点的粘着段切力一阶变化为 0.012。用研究脚本的稠密解析块检查 Jv。',
      limit:
        "上面的单样本扰动用于解释局部偏导，实际接口传入的是谐波方向。恰在限位或开离切换上，中心差分可能换支。模型参数在构造时复制，改动原 Friction 对象后要重建 WarpContact。",
      cost: "对 $p$ 对接头、$M$ 个样点，顺序历史阶段只有 $p$ 条独立时间链。前后的基矩阵重构和投影约为 $O(pMH)$，这里直接用实基矩阵，不采用 FFT。",
      sources: [
        "nhp/harmonic/warp_contact.py",
        "nhp/forces/friction.py",
        "nhp/forces/analytic/sampled_friction.py",
      ],
      refs: ["docs/warp_contact.md"],
      casePath: "research/cuda_fem/warp_contact.py",
      test: "tests/test_warp_contact.py",
      quiz: {
        q: "GMRES 中给定一个方向 $v$，应从哪条历史取活动端点？",
        options: ["当前线性化基态的历史", "把 $v$ 当完整位移重新找历史", "上一个频率点的历史"],
        answer: 0,
        why: "$F'(d)v$ 以 $d$ 为固定基态，方向本身不定义这次求导的活动分支。",
      },
    },
    {
      id: "e13",
      title: "端口 Newton 与设备 GMRES",
      question: "内层线性求解已经收敛，为什么还要对完整非线性残差做回溯？",
      intuition:
        "GMRES 只解当前粘滑分支上的线性模型。完整 Newton 步可能导致开离和重接，原切线失效。把迭代向量留在设备上能减少搬运，外层仍须拿新状态重建历史。",
      math: "R(d)=d+GF(d)-g,\\qquad Jv=v+GF'(d)v,\\qquad J\\Delta=R,\\quad d^+=d-\\alpha\\Delta",
      derive: [
        "线性结构提供每阶柔度 $G_h$ 和自由响应 $g_h$。采用 $a-ib$ 相量时，WarpContact.solve 把每个块转成实表示 $\\begin{bmatrix}\\Re G&\\Im G\\\\-\\Im G&\\Re G\\end{bmatrix}$。直流正弦槽始终清零。",
        "以 warp.optim.linear.LinearOperator 包装 _action 与 _product。一次 GMRES 循环都使用相同的历史索引，方向力谱和 Krylov 向量留在设备。重启长度为维数与 16 的较小者，内层预算为该长度的六倍。",
        "主机取得候选修正，再测试 $\\alpha=1,1/2,\\ldots,1/256$。每个试点重新投影。残差二范数需降到 $(1-10^{-4}\\alpha)\\|R\\|_2$ 以下或相等。外层按无穷范数判断最终端口平衡。",
      ],
      example:
        "先用常斜率标量代替接触，$F=2d$、$G=0.05$、$g=1$，从 $d=1$ 得 $\\Delta=1/11$，一步到 $10/11$。再在同一接触基准中比较 WarpContact.solve 与 CPU 求解，把端口解回代到全场验证力平衡。",
      limit:
        "单切向 WarpContact.solve 内部不提供稠密回退。固定采样链和新的试点必须分开，不能在一次矩阵向量乘法中覆盖当前历史。它也不同于双切向类中沿用 Anderson 的 solve 方法。",
      cost: "每阶有 $n$ 个端口时，实块展开约占 $4(H+1)n^2$ 个双精度数。没有建立跨阶整体雅可比，但端口数很大时逐阶块仍可能成为显存瓶颈。",
      sources: [
        "nhp/harmonic/warp_contact.py",
        "nhp/harmonic/receptance.py",
        "nhp/fem/contact_harmonics.py",
      ],
      refs: ["docs/warp_contact.md", "docs/contact_krylov.md"],
      casePath: "research/cuda_fem/warp_contact.py",
      test: "tests/test_warp_contact_bench.py",
      quiz: {
        q: "完整 Newton 步改变了开离集合，试点残差应怎样计算？",
        options: ["直接沿用旧的离散历史", "在试点重新构造整周历史并投影", "令新开离点暂时保持原切力"],
        answer: 1,
        why: "切线只描述基态附近一条活动分支的局部变化。判断回溯步能否接受，需要完整的非线性算子。",
      },
    },
    {
      id: "e14",
      title: "双切向锁相与转置求解",
      question: "把设备算子中的每个小矩阵分别转置，就得到全局伴随了吗？",
      intuition:
        "先后顺序很重要。正向先求局部接触响应，再乘结构柔度。反向必须先作用柔度的转置。若相位网格跟着状态旋转，还要把这条标量依赖的影响传回来。",
      math: "Jv=v+G(Dv+c\\,\\ell^\\mathsf Tv),\\qquad J^\\mathsf Ty=y+D^\\mathsf TG^\\mathsf Ty+\\ell(c^\\mathsf TG^\\mathsf Ty)",
      derive: [
        "$D$ 包含局部切线、刚度、面积和坐标旋转。锁相角对状态的梯度为 $\\ell$，旋转对输出的修正向量为 $c$。固定相位时这一秩一项消失。",
        "_Products 正向先用 array_inner 求 $\\ell^\\mathsf Tv$，再由 _blocks 应用各点独立块并加上校正，最后按阶乘 $G$。转置先求 $G^\\mathsf Ty$，再交换点积向量与校正向量，按转置索引读局部块。",
        "使用 WarpJenkinsBalance.newton(with_tangent=True) 取得收敛轨道和 lin。lin.solve(rhs, transpose=True) 解伴随系统。Warp 线性求解默认重启不超过 16 步、预算不超过 12 轮，主机用独立算子复核原尺度残差。",
      ],
      example:
        "先以 $G=I,D=0,c=(2,0)^\\mathsf T,\\ell=(0,1)^\\mathsf T$ 检验。对 $v=(0,1)$ 得 $Jv=(2,1)$，对 $y=(1,0)$ 得 $J^\\mathsf Ty=(1,2)$，两侧对偶积同为 2。再在混合粘滑算例上用非互易复柔度检查点积。",
      limit:
        "点积恒等式只能证明两个实现互为转置。若两者都遗漏锁相修正，检验仍可通过。另用对状态扰动后重新锁相的差分检查 $Jv$。",
      cost: "有 $p$ 个点、$w=2H+1$ 时，局部块作用为 $O(pw^2)$，秩一项只多一次 $O(pw)$ 归约和更新。伴随适合少数标量目标对许多参数的梯度。",
      sources: [
        "nhp/harmonic/warp_distributed.py",
        "nhp/harmonic/distributed.py",
        "nhp/harmonic/jenkins_policy.py",
      ],
      refs: ["docs/warp_distributed.md", "docs/distributed_balance.md"],
      casePath: "research/cuda_fem/warp_distributed.py",
      test: "tests/test_warp_distributed.py",
      quiz: {
        q: "若 $J=I+GD$，转置作用应按什么次序执行？",
        options: [
          "先 $D^\\mathsf T$ 再 $G^\\mathsf T$，然后加原向量",
          "直接用 $J$，因为刚度对称",
          "先 $G^\\mathsf T$ 再 $D^\\mathsf T$，然后加原向量",
        ],
        answer: 2,
        why: "$(GD)^\\mathsf T=D^\\mathsf TG^\\mathsf T$，最右侧的算子先作用。接触和复动柔度也不保证互易。",
      },
    },
    {
      id: "e15",
      title: "成对归约与共轭转置访存",
      question: "设备上有没有必要额外保存一整套转置复柔度矩阵？",
      intuition:
        "复数乘法的两个实分量共享同一组矩阵元素。正向读一行容易连续访存。伴随要沿列读，若让相邻线程同时负责相邻几列，就能直接在原数组上完成转置作用。",
      math: "(r+is)(a-ib)=(ra+sb)-i(rb-sa),\\qquad G^{\\mathsf H}=\\overline{G}^{\\mathsf T}",
      derive: [
        "launch_transfer 接收分开的实部和虚部，形状为 $(H+1,n,n)$。每个输入坐标的实系数按直流、各阶余弦与正弦连续排列。直流没有正弦伙伴。",
        "wp.launch_tiled 使用 32 个线程的块。正向每块处理一行，线程分担列方向的和，用 wp.tile_sum 归约。伴随反转虚部符号并交换行列下标。",
        "CUDA 伴随模式让每块处理四个相邻输出列，每列由八个线程归约。最后不满四列时，其余线程提供零且仍参与块操作，避免同一块中的线程在集合运算前提前退出。每个输出分量只有一个写者。",
      ],
      example:
        "先取 $G=2+3i$、$x=4-5i$，正向乘积为 $23+2i$，实系数对为 $(23,-2)$。伴随乘积为 $-7-22i$，实系数对为 $(-7,22)$。测试另取 129 点共 387 个标量坐标，末组仅三列有效，核对与 NumPy 共轭转置的结果。",
      limit:
        "输入和输出必须连续且地址不重叠。归约顺序变化可能导致浮点末位不同，用相对与绝对误差并行验证。小矩阵上不应先验认定 tiled=True 更快。",
      cost: "不复制转置可少存约 $16(H+1)n^2$ 字节。若 $H=3,n=1536$，单套实部与虚部已占 144 MiB。每次作用的算术复杂度仍是 $O(Hn^2)$。",
      sources: ["nhp/harmonic/warp_transfer.py", "nhp/harmonic/warp_distributed.py"],
      refs: ["docs/warp_distributed.md"],
      casePath: "research/cuda_fem/warp_distributed_scale.py",
      test: "tests/test_warp_transfer.py",
      quiz: {
        q: "给定 NHP 相量约定，为什么 $23+2i$ 的正弦系数是 −2？",
        options: ["相量采用 $a-ib$", "正弦方向与矩阵行数有关", "直流分量要除以二"],
        answer: 0,
        why: "把相量乘 $e^{ih\\theta}$ 后取实部，虚部恰给正弦项的负值。",
      },
    },
    {
      id: "e16",
      title: "墙钟、同步和统计口径",
      question: "把 perf_counter 放在 GPU 调用前后，为什么有时只测到了提交任务的时间？",
      intuition:
        "CPU 提交核函数后可能立即继续执行。墙钟若停在设备完成之前，得到的只是部分工作。反过来，不清理前一轮队列又会把它的等待算进下一轮。",
      math: "T_{\\rm wall}=t_{\\rm after\\ sync}-t_{\\rm before\\ launch},\\qquad S=\\frac{\\operatorname{median}T_{\\rm ref}}{\\operatorname{median}T_{\\rm trial}}",
      derive: [
        "先明确要计端口求解、已驻留算子作用，还是包括数据准备的整个进程。固定输入、初值、容差、设备、线程数和精度。标记构造、JIT 和预热成本，首次延迟另外报告。",
        "warp_distributed_scale 在设备路径每次计时前后调用 wp.synchronize_device(device)。测量主机墙时，包含被测调用内部的同步和传输。第一轮作为预热，以后交替运行次序并记录每次样本。",
        "计时外用 CPU 重放接触力和端口平衡。该合成例要求位移相对差至多 $10^{-8}$、端口无穷残差至多 $2\\times10^{-10}$ µm，并逐点检查开离、滑移和历史闭合。",
      ],
      example:
        "用 python -m research.cuda_fem.warp_distributed_scale --device cpu --repeat 3 先核对流程。再看 Timings 的模拟时钟测试，外层耗时 6 s，内含 2 s 的子阶段。另一次失败调用该子阶段耗时 1 s。子阶段总计 3 s，与父阶段直接相加会把 2 s 重复计算。",
      limit:
        "nhp.timing 的 measure 使用墙钟且包括嵌套调用，本身不会自动同步 GPU。若某些候选结果未通过检查，需报告失败条件，不能只挑最快的成功轮。",
      cost: "设备同步会破坏部分流水重叠，适合测孤立调用的端到端延迟。测吞吐率时可先排空设备，再批量提交并在批末同步，需明确批量大小和整个批次的验收标准。",
      sources: ["nhp/timing.py", "nhp/harmonic/warp_distributed.py"],
      refs: ["docs/warp_distributed.md", "docs/examples.md"],
      casePath: "research/cuda_fem/warp_distributed_scale.py",
      test: "tests/test_timing.py",
      quiz: {
        q: "父阶段 8 ms，包含一个 5 ms 的子阶段，没有其他统计项，父阶段总墙时应记录多少？",
        options: ["13 ms", "8 ms", "3 ms"],
        answer: 1,
        why: "5 ms 已包含在 8 ms 中。3 ms 仅是去掉该子阶段后剩余的时间。",
      },
    },
    {
      id: "e17",
      title: "CSR 分批与隐式类型转换",
      question: "一个查找批次终点的二分搜索，为什么能耗掉大型算例数分钟？",
      intuition:
        "二分搜索只比较少数索引，但若为了与标量匹配而反复把整条行指针提升为宽整数，准备搜索的代价就超过搜索本身。大型稀疏问题中，处理元数据也是数值程序的一部分。",
      math: "t=\\mathrm{int}(p_i)+L,\\quad j=\\max\\!\\left(i+1,\\operatorname{searchsorted}(p,t,\\mathrm{right})-1\\right)",
      derive: [
        "CSR 的 $p_i$ 表示第 $i$ 行之前的非零项数。取一批的目标非零元数 $L=65536$。先把起点转换成 Python 整数再相加，防止在窄整数中溢出。",
        "若目标超过或达到指针末值，直接取最终行。其余时候先转为 ptr.dtype.type(target)，再用 searchsorted 的 right 规则，把恰好落在边界的完整行包括进来。",
        "若一行自身超过预算，仍至少推进一整行。相邻行指针相等表示空行。把这些边界例与普通行合并测试，保证没有漏行、重复行或死循环。",
      ],
      example:
        "手算 $p=[0,2,2,11,12]$，每批以 4 个非零元为目标，依次取前两行、第三行、第四行。再看 Utemp20m 文档的严格求解，六次都在 507 步通过。准备时间中位数从 232.864 s 减至 7.138 s，进程时间由 715.656 s 减至 549.657 s。",
      limit:
        "这些是固定主机、已有 CSR 缓存和特定 NumPy 版本下的历史记录。求解调用本身没有显示一致加速。16 步对照虽能比较等工作量，却没有通过 $10^{-8}$ 残差验收。",
      cost: "$n$ 行、$B$ 批时，若每批都触发全指针数组转换，最坏可多出 $O(Bn)$ 的搬运。避免这次转换后，查边界约为 $O(B\\log n)$，仍需逐非零元处理。",
      sources: ["nhp/fem/residual.py"],
      refs: ["docs/csr_batches.md"],
      casePath: "research/sparse_solvers/m3e.py",
      test: "tests/test_residual_batches.py",
      quiz: {
        q: "某一行有 100000 个非零元，超过默认批量预算，该算法如何处理？",
        options: ["截断后半行", "忽略该行", "整行纳入，至少推进一行"],
        answer: 2,
        why: "批量预算是暂存工作量的目标。保留行内完整求和并保证索引前进更重要。",
      },
    },
    {
      id: "e18",
      title: "端到端速度与性能分界",
      question: "为何 4096 个节点的设备核更快，应用从主机调用却更慢？",
      intuition:
        "算得快只改变总时间的一部分。传输、检查、建模、内存分配和无法并行的外层控制仍要支付。速度优势出现的规模取决于数据从哪里开始、最终又在哪里使用。",
      math: "S_{\\rm total}=\\frac{1}{(1-f)+f/s+\\delta},\\qquad N_{\\rm break}=\\frac{C_G-C_C}{t_C-t_G}",
      derive: [
        "把原总时间归一化。可加速部分占比 $f$，局部速度比为 $s$，新增成本占原总时间的比例为 $\\delta$。例如 $f=0.6,s=10,\\delta=0.05$，全程只有约 1.96 倍。",
        "若比较多次固定形状调用，写 CPU 与 GPU 总时间为 $C_C+Nt_C$ 和 $C_G+Nt_G$。在设备准备更贵、单次却更快的条件下，调用数须超过分界值才净获益。$t_C\\le t_G$ 时不能按此推断摊销后一定获益。",
        "双切向叶盘用 --compare 依次比较 warp、resident、events 和 adaptive。events 开启 fast_windows。合成规模算例在 events 与 adaptive 间另加 tiled。将 cpu_fast 单独与 cpu 比较。记录初次校准、设备闭合回退、切线选路及正式轮次，检查输出相同后再解释差值。",
      ],
      example:
        "补偿 CSR 文档的 4096 节点热环，普通主机接口 CPU 与 CUDA 的中位数为 0.244 和 0.524 ms。数据已在各自设备上时，两者为 0.139 和 0.065 ms。另看 16 点 H3、256 相位的叶冠例，A40 主机单线程与原 Warp 的暖态端口 Newton 中位数约为 997 和 349 ms，RTX 3090 对应约 657 和 273 ms。",
      limit:
        "热环使用的 RTX 5090 Laptop 与叶冠的两组硬件、问题和统计口径不同。普通主机接口还做有限值扫描，不能把全部差额归为传输。叶冠数据未计生成柔度及全阶独立复核，不能据此排名三机整库性能。",
      cost: "报告同时列首次成本、稳态中位数、样本数、波动范围、显存与工作量。若新的设备路径改变迭代数、事件集合或误差，需要先区分算法变化和同算法的硬件收益。",
      sources: [
        "nhp/fem/warp_compensated.py",
        "nhp/harmonic/warp_distributed.py",
        "nhp/harmonic/jenkins_policy.py",
      ],
      refs: ["docs/compensated_csr.md", "docs/warp_distributed.md"],
      casePath: "research/cuda_fem/warp_distributed.py",
      test: "tests/test_warp_distributed_scale.py",
      quiz: {
        q: "假设 GPU 多用 30 ms 准备，每次比 CPU 少用 2 ms，第几次累计调用开始严格更快？",
        options: ["第 16 次", "第 15 次", "第 2 次"],
        answer: 0,
        why: "第 15 次正好抵消准备差额。第 16 次起节省的累计时间才严格大于 30 ms。",
      },
    },
  ],
);
