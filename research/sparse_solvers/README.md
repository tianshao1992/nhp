# 大型稀疏求解器怎样选？

同模式实正定矩阵用 [sequence_benchmark](sequence_benchmark.py) 比较重复分析与一次分析。运行 `python -m research.sparse_solvers.sequence_benchmark --case tridiagonal --backend cudss --repeat 4` 可以直接从合成问题开始。换用 `pardiso` 比较单线程 CPU。派生钢轨可用 `--threads 1 --methods DCT-cuDSS` 将 PARDISO 与 cuDSS 两条分层路径放在同一轮，热平衡误差按载荷绝对值之和归一化。见[八层算例及逐列核对](../../docs/reuse_and_checks.md)。

用 `python -m research.sparse_solvers.reuse_benchmark --repeat 4` 交替比较无耦合、等载、一般分层系统和复移位扫频。仅使用合成矩阵。每组都回到原方程逐层或逐移位验算。见[适用条件、内存和误差](../../docs/reuse_and_checks.md)。

[RTX 3090 与 A40 分阶段验证](../benchmarks/gpu_validation/README.md)包含 [H8 弹性多重网格](elasticity.py)、[界面 Schur 迭代](schur.py)和[摩擦接触谐波复用](contact_harmonics.py)的公式、验收方法与资源边界。运行 `python -m research.sparse_solvers.campaign` 可预览命令。

目标是为有限元降阶和谐波平衡建立可复核的线性求解基准。比较一次建模成本、批量回代、迭代次数以及解的物理准确性。这里只向 CG 和 PCG 提供实对称正定矩阵。穿越固有频率后的不定系统和有阻尼的复数系统另见[动刚度分类](../../docs/rotor_fem.md)。

[公开工业模型](#公开工业模型)提供带载荷的结构、传热和复频响算例。可先从 NASA 小矩阵开始，再比较大型稀疏分解和多右端回代。

## 固定版本之后的三组补测

上面的双机基线继续使用交接的提交号。在另一份干净检出中固定同一个新提交，沿用单卡授权、相同依赖和单线程设置。每台机器指定独立的空结果目录 `NHP_RUN_PARENT`，记录提交号、设备、依赖、温度和可用内存。以下补测都使用合成数据。逐组执行，先核对 CPU，再运行 CUDA 两条命令。若显存、热状态或预约不允许，记录跳过原因。不要把跨版本、跨机器的计时混在一起计算加速比。

~~~bash
python -m unittest tests.test_campaign tests.test_contact_branch tests.test_contact_shooting
python -m research.sparse_solvers.elasticity --device cpu --nx 16 --width 4 --block --foundation 1000 --rotate 45
python -m research.sparse_solvers.compliance --device cpu --spring 1e-12 --balance --rtol 1e-6
python -m research.sparse_solvers.schur --manufactured --loads 12 --idle 1 --layout first --cache-kib 0 512 --pilot --methods Schur --batch-size 1 4 12
python -m research.sparse_solvers.schur --manufactured --loads 12 --idle 1 --layout first --cache-kib 0 512 --pilot --methods Schur --batch-size 1 4 12 --pack
python -m research.sparse_solvers.contact_duration --target 562.6 --difference
python -m research.sparse_solvers.elasticity --device cuda --nx 16 --width 4 --block --foundation 1000 --rotate 45
python -m research.sparse_solvers.compliance --device cuda --spring 1e-12 --balance --rtol 1e-6
~~~

| 路线 | 同机对照 | 验收与解释 |
|---|---|---|
| 三维弹性与自柔度 | CPU 和 CUDA 采用同一载荷、坐标及候选空间 | 分开看原始及缩放残差、响应误差、迭代数、建层和整次耗时。另查弱支承下遗漏的柔度 |
| 局部直接分解与 Schur | 同一 CPU 比较按输入顺序分批和 `--pack` | 按原载荷顺序复核端点和全场。计入首批校准费用，逐列步数与整批作用次数分列 |
| 非线性接触 | CPU 端口延拓、多重射击及独立时间推进 | [回归测试](../../tests/test_contact_shooting.py)用 DOP853 重新检测事件，核对次序、相位和周期闭合。检查无效区间有无被拒绝、两侧乘子和差分能否相互印证 |

每行先查各自的收敛标志，进程正常结束仅代表试验跑完。高精度参照、有限采样和小模型的适用范围见下文。工业原矩阵和千万级任务继续按原验证计划单独核算内存。

## 力残差很小，端点位移还会有误差吗？

[伴随对照](adjoint.py)固定 H8 悬臂梁和末端三个测点 $C$。取随机制造解 $X_*$，从组装后的 $A$ 计算 $B=AX_*$。真值用 $CX_*$，避免拿同一个迭代器的严格解当作真值。下列命令不会下载数据。

~~~bash
python -m research.sparse_solvers.adjoint --nx 64 --width 10 --loads 3
python -m research.sparse_solvers.adjoint --nx 64 --width 10 --loads 12 --methods Elastic6
~~~

每组固定右端比较四种输出。`loose` 和 `strict` 直接求 $CX$，原方程双残差目标分别为 $10^{-8}$ 和 $10^{-12}$。另外求 $A^TZ\approx C^T$，每个测点一列，默认目标 $10^{-8}$。实对称正定刚度允许复用 PCG 层级，验收仍用原始 $A^T$ 重算两种伴随残差。若只关心测点，`dual` 直接计算 $Z^TB$。若已有近似全场 $X$，`corrected` 计算

$$
Y=CX+Z^T(B-AX),\qquad CX_*-Y=(C^T-A^TZ)^T(X_*-X).
$$

上式在精确算术下成立。修正后的测点误差由伴随缺陷和原场误差共同决定。它不会提高原位移场精度，两个残差达标也不能保证输出达标。只在 $A,C$ 固定时复用伴随列。改变载荷数会重新生成整批制造解，跨批次比较关注成本，精度比较在同一批内完成。

`adjoint.csv` 中 `solves_passed` 检查路线涉及的全部方程，`passed` 另要求跨载荷最坏端点相对误差不超过 $10^{-6}$。`max_abs` 报告最大分量绝对误差。`trial=0` 为预热。每种路线的 `total_ms` 由一次建层、所需的原方程或伴随求解与复核、输出计算分项相加。计时不含生成制造解、真值比较、写盘和释放。四条路线共用部分测量，不可将各行总时间相加。若已有 $Z$，复用时另看 `primal_ms` 与 `project_ms`。

## 局部凝聚能节省多少回代？

在相同的梁、分区、载荷和预条件下，对照[局部凝聚块缓存](../../docs/fem.md)。预算为 0 时逐次回代。较大的预算容许缓存更多局部块，也会增加建立时间。气藏试验须先准备下文的 M³E 输入。

~~~bash
python -m research.sparse_solvers.schur --nx 24 --width 4 --parts 4 --methods Schur Schur-Sparse --cache-kib 0 128 512 --probe
python -m research.sparse_solvers.reservoir_schur --seeds 0 --radius 8 --parts 2 --methods Nodal SuperLU-Symmetric Schur-Principal --loads 4 --cache-kib 0 1024 8192 --probe
~~~

`cache_kib` 为请求的 KiB，`cached_bytes` 为已选块的常驻字节数，`cached_domains` 为已选子域数。`trace_columns` 和 `cached_columns` 按子域分别累加，相邻子域共用的界面会重复计数。单次界面作用时间见 `action_us`。用 `total_ms` 或含图分区的 `cold_ms` 评估实际收益，并核对原方程残差及独立观测量。只比较算子时间会漏掉建立成本。全域对照方法不会随预算重复。

### 分批共享三角回代

同一个载荷矩阵上，`--batch-size` 改变每次一起推进的载荷列数，`--loads` 保持不变。每列仍有独立的 PCG 系数和步数预算。与跨右端混合搜索方向的块 PCG 区分开。梁的端点力最多三列，使用 `--manufactured` 可生成更多列。未重排时，`--pilot` 仅在宽度 1 运行首列校准。整块直接法始终一起回代所有列。各方法分别检查残差、测点和整次时间，`steps` 仍按列累计，不能当作多列矩阵乘法的调用次数。

~~~bash
python -m research.sparse_solvers.schur --nx 30 --width 5 --parts 5 --manufactured --loads 16 --batch-size 1 4 16 --methods Schur Schur-Sparse SuperLU-Symmetric --cache-kib 0 2048
python -m research.sparse_solvers.reservoir_schur --seeds 0 --radius 8 --parts 2 --loads 16 --batch-size 1 4 16 --methods Schur-Principal SuperLU-Symmetric --cache-kib 0 8192
~~~

### 按界面活跃列重排和校准

[梁试验](schur.py)支持 `--manufactured --idle k`，把前 $k$ 列制造位移的界面分量设为零，保留其内部位移，再用同一矩阵生成右端。`--layout first`、`last`、`spread` 只改变这批载荷的顺序。分区变化会改变制造解，应固定分区作配对。`--idle 0` 保留全部原始制造列。

~~~bash
python -m research.sparse_solvers.schur --manufactured --loads 12 --idle 1 --layout first --cache-kib 0 512 --pilot --methods Schur
python -m research.sparse_solvers.schur --manufactured --loads 12 --idle 1 --layout first --cache-kib 0 512 --pilot --methods Schur --pack --batch-size 1 4 12
python -m research.sparse_solvers.reservoir_schur --seeds 1908733 --radius 8 --parts 3 --loads 16 --methods Schur-Principal SuperLU-Symmetric --cache-kib 0 2048 --pack --pilot --batch-size 4
~~~

梁与气藏试验均可用 `--pack` 启用[活跃列分组](../../docs/fem.md)。同时指定 `--pilot` 时，按每种批宽在正预算下增加 `active` 策略。先求第一批真正需要界面迭代的载荷。只有首批整组通过原方程复核、没有缺陷重启且还有活跃列时才校准。首批解保留，不重复凝聚载荷或分解内点。将首批步数中位数记为 $s$，剩余活跃列数为 $m$，用下式估算等效批次数，按宽度 $q$ 测局部回代与稠密乘法。

$$
q=\min(m,\mathrm{batch\_size}),\qquad N=\lfloor s\,m/q\rfloor.
$$

`forecast_width` 和 `forecast_actions` 是 $q,N$。`iterating_columns` 为实际迭代过的列数。无重启时 `iteration_panels` 统计各批最大迭代步数之和，包含首批，排除粗空间初值的作用。有重启时留空。等效预测忽略了尾批的非线性耗时和各列中途退出，不能与实际调用数直接等同。首批仍可能不具代表性。`tune_ms` 包含校准与建缓存费用。比较 `verified_ms`，气藏含分区用 `cold_verified_ms`。保留零预算、不重排和固定预存的对照，特别关注只有一批和几乎没有界面工作时的额外开销。

### 用首列校准回代成本

仅加 `--pilot` 而未启用重排时，对每个正预算同时测试按短界面预存的 `shortest` 和[首列校准](../../docs/fem.md)的 `pilot`。给出 0 预算以保留逐次回代的 `none` 对照。直接法与节点块 Jacobi 各运行一次，不重复计为不同预算。

~~~bash
python -m research.sparse_solvers.schur --parts 4 --loads 3 --methods Schur Schur-Sparse --cache-kib 0 128 512 --pilot
python -m research.sparse_solvers.reservoir_schur --seeds 0 --radius 8 --parts 2 --methods Nodal SuperLU-Symmetric Schur-Principal --loads 16 --cache-kib 0 768 8192 --pilot
~~~

校准使用首列的实际结果，后续只算其余列。首列失败、没有迭代或没有剩余载荷时不校准。取 `forecast_actions` 为首列步数与剩余非零载荷数的乘积。用 `steps - pilot_steps` 事后检查预测偏差。首次载荷代表性不足会使预测失准。测试时应固定同一分区和载荷，对每个方法和预算分别比较，报告选择波动。可用一批分区和载荷列数检查算法，再用另一批检验。

- `calibration_ms` 为局部成本探测和选择耗时。`tune_ms` 还包括建立选中块等开销，已计入 `setup_ms`，不再加到总时间。直接预存的缓存构造计入原始建立时间。
- `verified_ms` 在 `total_ms` 基础上加独立误差复核 `verify_ms`。气藏的 `cold_verified_ms` 还包含图构造和分层。均不计载入、制造参考解、可选的 `--probe` 和写文件时间。PCG 或 Schur 的真实残差验收已包含在求解时间内。
- 排除预热轮，分别汇总整次时间、驻留字节、原方程两种最坏残差、前向误差和梁端点误差。失败记录单独列出。稠密块预算不覆盖局部因子与校准工作区。按当前机器探测出的选择不能外推到另一台机器。

## 大刚度时，位移很准为何内力还会错？

[弹簧链](spring_balance.py)有 129 个自由度、8 个内部子域和 7 个界面点。每个节点用单位弹簧接地，相邻节点用刚度 $k$ 相连。设 $(Dx)_i=x_{i+1}-x_i$，$A=I+kD^TD$。均匀力取 $q=0$，混合力取固定种子 42 的正态向量。用 $x_*=\mathbf1+q/k$ 和 $b=x_*+D^TDq$ 制造载荷，避免先从舍入后的位移重建伸长。

~~~bash
python -m research.sparse_solvers.spring_balance --maxiter 512
python -m research.sparse_solvers.spring_balance --powers 14 --maxiter 1500
~~~

对比对称模式 SuperLU、复用因子至多五次的补偿精化、Jacobi PCG、两种 Schur 和独立内力解。`balance.csv` 的 `csr`、`compensated`、`element` 分别用普通稀疏乘法、[补偿复核](../../docs/fem.md)和 $b-(x+D^T(kDx))$，各取原始与对角缩放两种相对残差的较大值。`passed` 要求后两项均达标。`displacement` 为相对参考位移差。保留所有未通过行，位移接近参考值时也要检查平衡。

另令 $y=kDx$，左乘 $D$ 得 $(DD^T+I/k)y=Db$。开链的 $D$ 行满秩，可以累加 $y$ 得到零均值的 $z$，使 $Dz=y$。取 $x=\mathrm{mean}(b)\mathbf1+z/k$。单独存储 $y,z$ 后，`split_passed` 检验 $\|b-x-D^Ty\|/\|b\|$ 与 $\|Dz-y\|/\|y\|$，零内力时后者用绝对误差。这一判据只描述独立变量。把 $x$ 舍入后重新相减仍可能丢失内力。该对照依赖开链拓扑，含环、约束或非线性接触的结构需另建相容条件。

### 如何判断增加迭代步数还有没有用？

`residual_floor` 是本开链算例中，任意一组双精度绝对位移所能达到的**原方程相对残差下界**。下界超过容差时，增加迭代次数或更换预条件器也不能使这种输出表示达标。下界低于容差时仍须求解验证。假设 $n\ge2$、$b\ne0$ 且刚度项精确装配，以下范数取二范数。

取实际存储的 $b,q$，令 $L=D^TD$、$t=b-\mathbf1-q/k$、$\eta=t-Lq$ 和 $r=b-Ax$，则 $x-\mathbf1-q/k=A^{-1}(\eta-r)$。若某个 $x_i$ 落在 $[1/2,2)$ 外，由 $\|A^{-1}\|=1$ 得 $\|r\|\ge 1/2-\|q\|/k-\|\eta\|$。

否则每个 $x_i$ 都是 $2^{-53}$ 的整数倍，故 $kLx$ 各分量是 $h=k2^{-53}$ 的整数倍。设 $P$ 减去向量均值。开链的第一个非零特征值为 $4\sin^2(\pi/(2n))\ge4/n^2$，因此 $\|PA^{-1}\|\le\alpha=n^2/(n^2+4k)$。由 $t-kLx=r+x-\mathbf1-q/k$ 得

$$
d=\min_{j\in\mathbb Z^n}\|P(t-hj)\|
\le(1+\alpha)\|r\|+\alpha\|\eta\|.
$$

固定任意公共偏移时，最近代表都在同一个长度为 $h$ 的区间中。将 $t_i$ 对 $h$ 的余数排序，依次将前缀整体加 $h$，取去均值后的最小范数即可求 $d$。把两种情形的下界取小，截到非负后除以 $\|b\|$。实现使用有理数、整数开方及向外舍入，计入载荷制造时的舍入误差。该诊断仅用于小链，不能直接移用到一般有限元矩阵。

## 分区越来越多，界面粗空间要存多大？

[H8 分区对照](schur.py)在每个截面取六个独立刚体方向，固定分区与三列端点力后，比较同一个子空间的两种表示。`Schur-RBM` 用稠密正交化基，`Schur-Sparse` 向 `SchurPCG` 传入稀疏矩阵。需显式选择后者，默认基准沿用原来的方法列表。

~~~bash
python -m research.sparse_solvers.schur --nx 96 --width 6 --parts 4 8 16 24 48 --loads 3 --methods Schur-RBM Schur-Sparse --probe
~~~

设 $S$ 是消去子域内部后的界面算子，$Z$ 是局部支撑的基。只对各子域相邻截面的活跃列做局部回代，每批至多 24 列，累加所有子域得到 $W=SZ$。对 $H=Z^TW$ 按能量缩放后复用一次稀疏分解。粗修正 $Q=ZH^{-1}Z^T$ 与两侧投影 $Q+(I-QS)M^{-1}(I-SQ)$ 都只需基、算子作用后的基和粗方程回代。选择稀疏存储无需显式构造 $S$ 或正交化后的全局基。若模式是全局支撑，$W$ 和粗分解均可能变稠密。近秩亏的筛查依赖缩放后主元，不能证明条件数良好。

`trace_bytes` 统计两份常驻基数组的字节数，含 CSR 索引，不含初始输入、临时工作区和分解。`factor_nnz` 和 `coarse_factor_nnz` 分别为 SuperLU 报告的局部与粗分解存储计数，不能换算成整个进程的峰值。`--probe` 额外用固定向量预热并分别执行八次算子和预条件器，报告平均 `action_us` 与 `precondition_us`。算子包括本地回代与耦合乘法。探针耗时不计入 `total_ms`。先复核原方程双残差、输出差和总步数，再比较相同分区的建层、求解与存储。扩大规模且不做全局参考解时，增加 `--manufactured` 并明确排除 `SuperLU`。

## 高罚刚度下，端口位移能从全场准确恢复吗？

[端口精度实验](contact_precision.py)在相同的线性响应列上，分别用独立的相对位移 $d$ 和恢复后相减的 $V^T x$ 计算接触反力。[求解与验收公式](../../docs/fem.md)给出 `port_atol`、短接触窗积分和可选的小步校正。先测有精确解的离散方程，再做外力不随刚度改变的扫参。

~~~bash
python -m research.sparse_solvers.contact_precision --common 0 1.5 --stiffness 10 1e8 1e12 1e16
python -m research.sparse_solvers.contact_precision --common 0 1.5 --stiffness 10 1e8 1e12 1e16 --backend ad
python -m research.sparse_solvers.contact_precision --frequencies 0.7 1.4 2.1 --preloads 0 0.15 0.5 5 --compare-starts
python -m research.sparse_solvers.contact_precision --nodes 5000 --harmonics 3 --frequencies 1.4
~~~

**制造解**。`--common` 指定两点法向共同运动的基频幅值。该模式固定四自由度、$M=I,K=2I,C=0,\omega=1,H=1$。取相对运动 $d_t=\cos\theta,\ d_n=\cos\theta/k_n$，$k_t=3,\mu=1,P=0$。法向力为 $\max(\cos\theta,0)$。切向力在 $[-\pi/2,0]$、$[0,\pi/3]$、$[\pi/3,\pi/2]$ 依次为 $\cos\theta,3\cos\theta-2,-\cos\theta$，开离时为零。按 $a-ib$ 记系数

$$
F_0=(\sqrt3/\pi-1/3,\ 1/\pi)^T,\qquad
F_1=(2/3-\sqrt3/(2\pi)+i/(2\pi),\ 1/2)^T .
$$

令 $V=\begin{bmatrix}I\\-I\end{bmatrix}$ 为相对运动方向矩阵，反对称载荷为 $V F_0$ 和 $V(F_1+d_1/2)$，再叠加法向同向载荷。以自由线性响应起步。核对相对运动、反力、开离占比 $1/2$、滑移占比 $1/3$ 和切向功 $1/2$。`exact_error` 取最大绝对差，法向位移差先乘 $k_n$。仅制造了 H1 投影的解，不代表连续系统没有高次振动。

**固定外力的二维链**。省略 `--common` 时，沿指定刚度顺序比较 `lm` 和 `polish`。两者使用上一个通过验收的 `polish` 位移作同一初值，`seed_k` 记录来源。`--compare-starts` 在已有初值时另从自由线性响应校正，`start_difference` 是两个合格解间的最大绝对位移系数差。缓存只重用相同 $h\omega$ 的线性响应。`factorizations` 计新增分解，`ms` 包括本次求解与复核，不含周期量后处理。各路径共享缓存，首条计时含建库费用，不能直接用来比较算法速度。

`passed` 要求混合方程通过，整周期及逐阶功缺陷不超过 $10^{-8}$，制造解还要求 `exact_error` 不超过 $10^{-8}$。`field_passed` 仅看全场重投影的相对残差，未求出混合解时留空。另查 `reaction_gap`、`field_loss` 和 `field_open`。大共同载荷会使相对总残差偏小。再次提高阶次、改变起步点并检查分支，才能判断窄脉冲峰值和滑移功是否可靠。

### 目标刚度之间增加过渡点

~~~bash
python -m research.sparse_solvers.contact_precision --harmonics 7 --frequencies 1.4 --preloads 0.15 --substeps 8
~~~

单独使用 `--substeps N` 时，只跑带小步校正的 `ramp` 路径。若目标刚度 $k_b$ 失败，先尝试从上次合格刚度 $k_a$ 走到 $\sqrt{k_a k_b}$，成功后再试原目标。每个目标至多增加 $N$ 次求解，保留全部失败记录。只有同一工况下 `passed=True` 且 `k=target` 才计为到达该目标。中间点只能用来更新初值。此过程固定频率、按参数推进，遇到折返或分支跳跃仍需另作弧长延拓和分支辨认。

## 同一刚度有两个解，怎样核对稳定性？

[端口折返](contact_branch.py)选四节点、八自由度的二维链。固定 $\omega=1.4$，首节点受 $(\cos\theta,\sin\theta)$ 激励，末端与首端之间有一个分离摩擦元件，$k_t=2,\ \mu=0.3$。两组试验的 $(H,P,k_n)$ 分别为 $(7,0,1315)$ 和 $(31,0.15,570)$。这些是独立的小模型诊断，不计入固定版本的双机基准。

~~~bash
python -m research.sparse_solvers.contact_branch --case 7 --orders 8 15 31
python -m research.sparse_solvers.contact_branch --case 31 --orders 32 47 63 --step 6.25e-6
python -m research.sparse_solvers.contact_shooting --case 31 --stiffness 560 570 --difference
~~~

**先保留折返次序。** 取 $y=(d,\alpha\log k_n)$，$\alpha=0.005$。按实 Fourier 坐标复用线性响应列、解析事件导数和原有的伪弧长校正器。方程与最后一列切线为

$
R=d+GF(d,k_n)-g,\qquad R_{y_{\mathrm{last}}}=(k_n/\alpha)\,G F_{k_n}.
$

[弧长校正](../../nhp/continuation/arclength.py)同时约束平衡与预测截面。每步在同一刚度重新求解，复核全场残差、逐阶和整周期功。沿弧长两次跨过目标刚度时分别插值，再做定刚度校正。`branch.csv` 中 `norm` 是增广方程的缩放残差，`section` 为截面误差。最大采样刚度只定位折返附近。`roots.csv` 逐阶列出两侧独立补零校正结果，`separation` 只在两次都通过时给出系数最大绝对差。两次合并、失败或保持分离都不能保证所有解已经找齐。

**再重做一个周期。** [多重射击](contact_shooting.py)把两个 HB 解的位移、速度和事件时刻作为初猜。`--stiffness` 指定重新求解的实际刚度，`seed_k` 保留起点刚度。每项均从相同两份初猜独立校正。改变刚度后需单独解释，不能据此宣称已经追踪到相连的物理分支。当前仅处理每次开离之后先粘着、再单向滑移、随后分离的事件序列。

令 $d=V^T x$，试算法向力 $N=P+k_n d_n$。在最长开离段内固定起始相位。各段用矩阵指数推进 $(x,\dot x,\cos\theta,\sin\theta,1,T)$。开离时 $T=0$，粘着时从零累计 $\dot T=k_t\dot d_t$，滑移时直接使用 $T=\sigma\mu N$。重接和分离要求 $N=0$，入滑移要求 $\sigma T-\mu N=0$。校正内点连续性、事件和周期闭合后，再从初值独立跑满一周，复核未缩放力残差、事件次序、横截条件和每段内部的不等式。开离段还用斜率变号查找可能漏掉的再接触。有限采样无法排除全部退化事件。

**只给通过的轨道判稳。** 固定激励相位，记初始机械状态为 $s$，事件相位与段间状态合写为 $v$。末态为 $E(s,v)$，除周期闭合外的方程为 $G(s,v)=0$。消元给出

$
\Phi=E_s-E_v G_v^{-1}G_s,\qquad
\lambda_{\max}=\frac{\omega}{2\pi}\log\rho(\Phi).
$

`shooting.csv` 中 `closure` 为机械状态闭合误差，`guard` 为事件力误差，`gap_peak` 为检查到的开离段试算法向力局部极大值，`gap_phase` 用弧度。`--difference` 再用两个步长扰动全部 16 个初始分量，只重求 $G=0$，核对返回映射矩阵和谱半径。仅在 `passed=True` 时解读 `radius` 和 `growth`。谱半径小于 1 表示线性渐近稳定，大于 1 表示不稳定，接近 1 应复核精度。多重射击失败或事件序列失效不能推出周期解不存在。

### 掠碰和刚度折返是同一件事吗？

[接触时长延拓](contact_duration.py)在上述 H31 初猜附近，分别检验两种机制。

~~~bash
python -m research.sparse_solvers.contact_duration --target 562.6 --samples 512 --difference
~~~

1. 对四次接触的周期解，开离段内部若有 $N'=0$ 的极大值，就用该处试算法向力过零定位掠碰。`grazing.csv` 保留前后两侧和临界点。临界附近不判稳。
2. 对五次接触的周期解，把最后一次接触的相位长度 $\ell$ 作为局部坐标，释放 $k_n$，增加 $\theta_{\mathrm{exit}}-\theta_{\mathrm{entry}}=\ell$。在这个坐标下刚度允许折返。刚度列以中心差分近似，状态和事件列仍按矩阵指数解析求导。粘着时长被校正成负值时保留该失败记录，删除对应的中间状态和事件，改试从重接起直接滑移，重新验算摩擦方向和所有区间条件。
3. `duration.csv` 中 `stick` 只描述第五次接触。只在通过的行中寻找刚度转向并对照 `plus_one_distance`，它是最近的 Floquet 乘子到 $+1$ 的距离。`crossings.csv` 在同一事件序列区间内插值后固定刚度重解。跨事件序列的区间应先细分。若没有跨越目标的区间，程序报告零次穿越。

这个局部坐标要求选定的接触时长在待研究区间内能区分相邻解。给定网格上的最高刚度不能代替精确折点。有限阶 HB 的两根、掠碰和时域周期解的折返必须分别检验。

### 不给时域初值，怎样找回折返两侧的根？

[双支搜索](contact_discovery.py)从 H31 刚度加载路径出发，给低阶解补零，在 H95 追踪第一处刚度折返。用同一组谐波阶次对各个截面的去程和回程交点分别升阶。传入 `--audit` 才会在保存频域决策后调用多重射击。见[公式和采用前后的逐项对照](../../docs/contact_discovery.md)与[教学实验 09](../../docs/methods/09_contact_discovery.ipynb)。

[实验 10–12](../../docs/contact_survey.md)给出公式、同工况对照、试探成本和完整复算命令。
[实验 13](../../docs/methods/13_contact_krylov.ipynb)演示如何否决漏掉重接的低阶结果。[升阶与核验](../../docs/contact_krylov.md)给出同初值、同精度的计时对照和命令。

折返值的参数导数和两周期响应见[实验 14–15](../../docs/contact_family.md)。`contact_survey --gradient` 从简单双侧折返计算三个对数导数。`contact_family` 对更长的弧段核验任意个交点，`--interval 44 46 --index 2` 定位第三支的稳定性变化。指定 `--double 48 47 46.5 46` 后用时间扰动构造第一个两周期种子，随后在激励频率的一半上重新求解。仅适用于此四节点链且开离截面有效的局部轨道。

[高阶折返与奇次幅值延拓](../../docs/contact_limits.md)延续同一工况。`contact_limits --order 383` 从两支分别追到局部极大值，再核对各刚度的交点。`contact_amplitude --orders 479 543 607 735 863` 在相同阶次下比较固定刚度与奇次幅值预测。[实验 16](../../docs/methods/16_contact_amplitude.ipynb)给出从标量例子到接触链的过程。

[跳阶、两周期停阶与矩阵自由校正](../../docs/contact_adaptive.md)配套[实验 17](../../docs/methods/17_contact_adaptive.ipynb)。`contact_validation --max-skips` 允许在校正失败后重新累计确认。`contact_adaptive` 先写频域决定，再从单周期解独立得到两段时域参照。`--section-krylov-order 15` 只替换幅值截面线性求解，`--retry-seed` 可重建首阶初值。`contact_amplitude --repeats 3` 比较两种线性校正，须排除预热并先检查精度。

- [遗漏共振](contact_resonance.py)用独立的分段仿射解检查是否过早停阶。
- [刚度窗口](contact_survey.py)按弧长追踪第一条连通支。`--transfer` 允许跨阶传递峰点与切线，失败后尝试从较低刚度重新出发并保留原因。
- [三阶峰位比较](contact_window.py)逐阶判断固定目标在局部最大值的哪一侧。未决、位于峰顶上方、求根失败需分开记录。
- [成对验证](contact_validation.py)先写频域历史和拒绝理由，再用[自由事件复核](contact_replay.py)核对两条轨道。`--difference` 再核对返回矩阵。两条轨道的参照不完整时不计作配对成功。
- 用 `--targets` 固定原刚度，`--restart-order 223 --retry-until 255` 对缺失的根对再试一阶。超出窗口、零交点、校正失败分别记录。重搜只改变初值来源，保持原目标。
- `--krylov-order 0` 使用无预条件的 Newton–GMRES，正数指定低阶 LU，省略时使用稠密 LM。研究脚本的两条路径分别采用 5e-14 和 1e-10 的端口容差。做计时对照请直接调用 `ContactHarmonics.solve` 指定相同的 `max_err`。

~~~bash
python -m research.sparse_solvers.contact_discovery --audit
python -m research.sparse_solvers.contact_discovery --targets 562.67 --orders 95 127 159 191 223
~~~

- `arc.csv` 记录用于定位的每个弧点和截面误差。只研究指定链上一个局部折返，目标区间必须能在去程和回程分别取到交点。折返定位或目标根校正失败会报错。
- `paths.csv` 每条路径一行。检查 `accepted`、末次成功校正的阶次 `order`、失败阶次 `failed_order`、全场残差和功。若单阶校正失败，已完成的阶次仍保存在 `orders.csv`，继续尝试其余路径。第二条命令是这种情况的反例。
- `audit.csv` 仅在事后核验时生成。参照 A、B 按时长延拓的两次穿越编号为 0、1。若 `match=unique`，`reference` 为唯一匹配的编号，`ref_radius` 为该时域解的谱半径。只统计同一刚度下 `accepted=True` 且唯一匹配的不同编号。区分 `ambiguous` 与 `neither`，不按路径名称推断稳定性。

### 滑移很短时选到哪一阶？

[逐段核验](contact_refinement.py)把频域升阶与时域多重射击对照。示例专用于上述八自由度链，两个法向刚度都需能从延拓路径中校正出两条合格的射击解。

~~~bash
python -m unittest tests.test_event_brackets tests.test_adaptive_contact tests.test_contact_shooting
python -m research.sparse_solvers.contact_refinement --targets 562.645 562.6
python -m research.sparse_solvers.contact_refinement --targets 562.645 562.6 --orders 95 127 159 191 223 255 287 319 351 383 415 447 479 511
~~~

1. 沿第五次接触时长跟踪，固定刚度后对两次穿越分别校正。按每个时域事件区间做 Gauss 积分，获得首阶端口位移初值。后续阶次只用上阶的平衡解补零。射击轨道提供预期的模式顺序，切换时刻仅在求解结束后参与核验。这里检验已知分支的逼近精度，未测试无初值的搜根能力。
2. [AdaptiveContact 的停止规则](../../docs/harmonic.md)默认要求连续两次通过。`orders.csv` 的 `coefficients` 与 `dynamic` 分别记录完整系数及分方向去直流系数的相对变化。`phase` 为最大相位差，`duration` 为各段时长的最大相对变化。`reason` 列出未达标项。不同序列没有可比的相位或时长，差值记为无穷。`accepted` 只表示本次升阶满足停止规则。
3. `ref_phase`、`ref_duration` 将当前 HB 解与预期的射击轨道逐段比较，`other_phase`、`other_duration` 使用另一条射击轨道。两项均满足相同阈值才算匹配。`branch_match` 取 `expected`、`alternate`、`ambiguous`、`neither`，分别表示只匹配目标、只匹配另一支、两者都匹配、都不匹配。只有第一种标为 `verified`。应同时核对 `accepted` 和 `verified`。`slip_error` 为整周期滑移占比相对目标的有符号误差。
4. `modes` 和 `starts` 记录逐段模式及其起始相位。`ref_modes` 和 `ref_starts` 对应射击轨道，零相位所在区间的编号可能不同。`ref_radius` 是时域返回映射的谱半径。`solve_seconds` 是整条升阶路径的时间，仅记在末行，包含共用响应缓存的影响，不含射击、首阶投影和事后分支比较。

### 高阶时如何避免每次求全部复根？

对于双精度且 $H\ge64$ 的实 Fourier 级数 $g$，[事件定位](../../nhp/forces/events.py)先用逆 FFT 计算试探网格端点。取 $M=\sum_{h=1}^H h^2\sqrt{a_h^2+b_h^2}$，有 $|g''|\le M$。设相邻相位距离为 $d$，两端连线为 $L$，则

$
|g-L|\le Md^2/8,\qquad |g'-L'|\le Md/2 .
$

第一式来自线性插值余项，第二式来自把割线斜率写成区间上导数的均值。若两端同号且到零的距离均大于第一个界，该段无根。若割线斜率绝对值大于第二个界，该段单调，异号才有根。代码还留出浮点舍入余量。任何区间未能判断就加密，最多试七层。出现接近零的网格值或仍不确定时，整次定位回退到原先的驻点法。两条路径都用原始 Fourier 级数和 Brent 法精化异号根。FFT 网格仅用于划分区间，最终力仍按连续事件积分投影。

[回归试验](../../tests/test_event_brackets.py)包括初始采样全在开离区的窄脉冲、跨零相位、擦边回退及随机谱与驻点法的对照。浮点余量是数值保护，无法对机器分辨率以下的重根给出严格保证。

## 方程已经平衡，峰力和耗散也收敛了吗？

[接触阶次对照](contact_order.py)在同一个两端接触的二维链上逐阶重解。保持频率、预压和力律固定，每次用上次通过验收的端口位移补零作为初值。`--compare-starts` 再从无接触线性响应单独校正，`start_difference` 比较两条解的相对均方根差。不同初值收敛到同一解不能证明唯一性。

~~~bash
python -m research.sparse_solvers.contact_order --orders 1 3 5 9 15 23 31 --compare-starts
python -m research.sparse_solvers.contact_order --frequencies 1.4 --preloads 0.15 --orders 1 3 5 --backend ad --compare-starts
python -m research.sparse_solvers.contact_order --frequencies 2.1 --preloads 0.34 0.35 0.36 --orders 17 19 21 23 25 31 --seed-order 3 --compare-starts
~~~

**只想求一个较高阶的解时**，可选 `solver.solve(omega, b, law, config, seed_order=3)`。`ContactHarmonics.solve` 和 `solve_receptance` 从已计算的端口柔度取前 $s+1$ 个块，先解 $d_s+G_sF_s(d_s)=g_s$。用 $(d_s,0,\ldots,0)$ 初始化目标阶校正，恢复全部激励并重新计算接触事件。低阶求解只增加端口计算，不增加全阶矩阵分解。要求 $1\leq s<H$，与 `initial` 互斥，默认不启用。低阶方程本身若失败会显式报错。

上面第三行将每个目标阶都从同一个低阶问题起步，便于区分初值和阶次的影响。若激励仅存在于高于 $s$ 的阶次，低阶轨道可能没有预测价值。多解区应结合延拓与独立初值判断分支。

从 `ContactHarmonics.solve` 返回的端口位移，可直接取得周期量。输入为形状 $(H+1,2)$ 的局部复系数 $a_h-i b_h$，依次为切向和法向，直流行取实数。仅支持耦合的二维事件摩擦力律。求解可用自动微分或解析微分，后处理统一按解析事件分段计算。

~~~python
from nhp.analysis import contact_cycle

cycle = contact_cycle(law, result.displacement)
print(cycle.normal_peak, cycle.shear_peak, cycle.loss, cycle.shear_tail_rms)
~~~

法向峰值包含预压，平衡方程中的法向力已扣除正预压。切向取绝对峰。峰值候选包括各段端点、粘着时切向位移的驻点和滑移时法向位移的驻点。耗散是每周期的切向恢复力功

$$
W_t=\oint T\,dx=\pi\sum_{h=1}^H h\,\mathrm{Im}(\overline{x_h}T_h).
$$

由于速度只有保留阶次，高阶接触力对这条给定位移的功积分为零。增加 $H$ 后位移本身可以变化，仍需重新求解。`normal_work` 检查单值弹性法向力的周期功是否接近零。

力谱截断量以力为单位。对物理力 $F$ 及其前 $H$ 阶投影 $F_H$，在每个开离、粘着、滑移区间计算

$$
\eta_H^2=\frac{1}{2\pi}\int_0^{2\pi}(F-F_H)^2\,d\theta .
$$

直接用分段 Fourier 区间矩积分差值平方。极窄擦碰区间里，若二次型有明显消去风险，改用同一事件区间内的 Gauss–Legendre 求积。`normal_tail_rms` 和 `shear_tail_rms` 衡量给定轨道下遗漏的力谱，不是位移误差上界。

`orders.csv` 按工况保存。`equations_ok` 要求重算的保留阶力残差、端口失配和周期能量平衡误差均不超过 $10^{-8}$。`cold_ok` 只检查独立初值的力残差和端口失配。`port_difference` 和各 `_delta` 字段分别给出相对最高阶的端口相对均方根差及物理量绝对差。最高阶仅作有限阶参照，若未通过则留空。应按所需峰值、耗散和接触时长精度分别判断。

## 遗漏的反力会改变哪些谐波？

[端口加阶预测](contact_prediction.py)用同一条已验收的低阶解，独立检查多个较高的目标阶。低阶设为 $H$，目标阶为 $K$。先给位移补零，按 $K$ 阶重新积分反力，再用[冻结反力和一次耦合 Newton 步](../../docs/fem.md)预测端口位移。对每条试探轨道重新计算摩擦事件、耗散和法向峰值。正式校正都从补零的原解出发。额外指定 `--compare-starts`，再从 Newton 预报独立求一次相同目标阶。

~~~bash
python -m research.sparse_solvers.contact_prediction --orders 3 4 5 7 11 23 --compare-starts
python -m research.sparse_solvers.contact_prediction --orders 3 4 7 --frequencies 0.7 --preloads 0.5 --backend ad
python -m research.sparse_solvers.contact_prediction --orders 3 7 23 --frequencies 0.65 0.8 --preloads -0.35 --refine --compare-starts
~~~

`--refine` 对第一次 Newton 步的剩余失配做一次[同切线校正](../../docs/fem.md)，另存 `refined` 前缀的全部试探量。`--compare-starts` 同时启用时，仅在新残差严格较小时采用这一步作为另一初值，具体来源写在 `warm_start`。即使两次试探都不及直接补零，也会完成独立对照，保留失败或不同根。

首阶为低阶，末阶为有限参照。中间各阶互不传递初值。只改变频率、预载、阶次或微分方式，力律与上述链相同。低阶失败时保留错误并跳过该工况，预报失败时仍校正补零轨道。最高阶的补零初值失败时，参照留空，即使另一初值成功也不替换。观察 `predictions.csv` 时请按工况计数，低阶和参照信息在各目标行重复。

| 字段 | 含义 |
|---|---|
| `low`、`solved`、`warm` 前缀 | 低阶、补零后校正、从预报校正。三者均检查完整保留阶平衡、端口失配和周期功，阈值 $10^{-8}$ |
| `frozen`、`newton` 前缀 | 冻结反力、一次切线步。只有端口预报，不能据此宣称全场达标 |
| `force_rms`、`frozen_rms`、`newton_rms`、`solved_rms` | 在 $H+1$ 至 $K$ 取 $\sqrt{\sum_h\|z_h\|_2^2/2}$。第一项用补零轨道的反力，后三项用相应位移 |
| `_first`、`_second`、`_dominant` | 新增的前两个谐波幅值和最大幅值所在阶。全零或接近舍入误差时忽略主阶 |
| `_distance` | 相对同一目标阶补零校正解的端口均方根差，含直流。用 `start_distance` 排查不同起点是否落到不同解 |
| `retained_error`、`initial_error`、`frozen_error`、`newton_error` | 原阶次、全部目标阶及两种试探后的绝对端口残差 |
| `probe_ms`、`predict_ms`、`_interface_ms` | 预报总耗时含缺失响应列，纯端口预报，正式端口校正。都不含另算的峰值与周期功，首两项有包含关系 |

无新增外载时，冻结预报的新增位移为 $-G_h F_h$。力谱大并不保证位移大，接触切线反馈还会改变原有阶次。单看能量残差无法判断截断误差。对开离和全粘要用耗散绝对差，避免除以近零值。若想用预报作初值，应把一次预报的代价也计入，并用 `start_distance` 核对分支。

### 耗散变化来自哪一阶？

用 `nhp.analysis.harmonic_work(out.displacement, out.reaction)` 分解一周期的有符号功，两个输入都采用 $a-ib$ 约定，形状为 $(H+1,p)$ 或单个方向的 $(H+1,)$。每个方向 $j$、每阶 $h$ 的功为 $\pi h\,\mathrm{Im}(\overline{d_{hj}}F_{hj})$。这里用平衡方程左侧的恢复力，除以周期才是平均功率。单阶贡献可以为负。

若刚度与质量为实对称矩阵，本算例只有基频外载，逐阶验算

$$
W_{t,h}+W_{n,h}+\pi h^2\omega\,\mathrm{Re}(x_h^* C x_h)
=\delta_{h1}W_\mathrm{in}.
$$

两种阶次实验都检查 `harmonic_defect`，即各阶功失配绝对值的最大值除以基频输入功绝对值，输入功为零时只看绝对值。它与全周期的 `work_defect` 同时要求不超过 $10^{-8}$。逐阶验收可发现不同频率的误差相互抵消，仍须检查力平衡。

在 `predictions.csv` 中，`solved_retained_work - low_loss` 是加阶后原有各阶的切向功变化，`solved_added_work` 是新增各阶的切向功。两项相加等于总耗散变化。用 `solved_first_work` 单独查看基频。新增频带没有外力，切向功、`solved_added_normal` 和 `solved_added_damping` 之和应接近零。非线性接触可以在谐波之间传递能量，不能把每项的绝对值当成耗散相加。

## 接触扫频时，哪些结果可以复用？

[接触基准](contact_harmonics.py)独立控制两种复用。第一种针对固定的线性结构和端口方向，跨工况保留同一数值频率 $\nu=h\omega$ 的响应列。第二种仅在一次端口 Levenberg–Marquardt 校正内生效。残差与切线连续请求完全相同的谐波系数时，`reuse_state=True` 允许复用最近一次力投影和微分图。它要求力律在该次求解中确定且参数固定，默认关闭。系数变化、下一次求解或全阶验收都要重新计算。复用不会将相近频率或接触状态合并。

~~~bash
python -m research.sparse_solvers.contact_harmonics --compare-states --repeat 4
python -m research.sparse_solvers.contact_harmonics --compare-states --repeat 4 --backend ad --frequencies 1.4 --amplitudes 1
python -m research.sparse_solvers.contact_harmonics --compare-states --repeat 4 --nodes 5000 --skip-full --amplitudes 1 --profile
~~~

`--compare-states` 将 `reuse` 与 `reuse_state` 交叉成四组，轮换运行顺序。`trial=0` 只预热。每轮同一频率、幅值和预压下，以第一组的接触位移和反力检查其余三组。小模型还对照全阶 Newton 解。`--skip-full` 只省去该参照，仍会根据重构的全场重新投影接触力并检查平衡。应同时查看周期内的开离与滑移占比。四种配置都不会跨不同的非线性求解复用微分图。

| `--profile` 输出 | 计时含义 |
|---|---|
| `responses_ms`、`project_ms` | 从缓存或动力刚度求响应列，再投影到端口 |
| `interface_ms` | 端口 LM 校正与返回反力，含力投影、切线和迭代器本身 |
| `recover_ms`、`recheck_ms`、`balance_ms` | 恢复全场、重新求接触力和检查完整谐波方程 |
| `factor_ms` | 响应列中的 CSC 转换、稀疏分解和回代，已计入 `responses_ms` |
| `force_ms`、`hit_ms`、`tangent_ms` | 端口校正内的重新处理、同点复用和切线计算，均已计入 `interface_ms` |
| `project_force_calls`、`reuse_force_calls` | 力投影后端自身的计数。手推事件摩擦在基准路径中已有局部状态复用 |

嵌套子项不能与上层相加。性能对比请关闭 `--profile`，按配置先对每轮所有工况的 `total_ms` 求和，再比较正式轮中位数。单次求解时间不含参照求解、配对复核、接触时长统计和文件写入。

## 先跑 CPU

在仓库根目录安装 `python -m pip install -e .`。以下命令只需要 NHP 的基本依赖。`results` 为本地输出目录。

~~~bash
python -m research.sparse_solvers.run spectrum --methods CPU-CG CPU-J Torch-J-8 SuperLU
python -m research.sparse_solvers.run accuracy --methods CPU-J SuperLU
python -m research.sparse_solvers.penalty
~~~

| 入口 | 计算 | 需要检查的判断 |
|---|---|---|
| `spectrum` | 两点谱、平移、量纲、单点对罚弹簧、Poisson、临近第一极点 | 两点谱即使条件数大也可能只需两步。对角缩放能否消除病态取决于成因 |
| `scale` | 1 万至 100 万未知量的五点、七点模板 | 对照相近维数下的二维和三维稀疏分解 |
| `large` | 215³ 个未知量的三维七点模板加单位阵 | 检查传输和带宽，建议先只跑迭代法 |
| `volume` / `refined` | 三维 68³、二维 1000² 的无平移 Poisson | 固定稀疏模式时，去掉单位阵会改变迭代代价 |
| `fem` | 八叶叶冠扇区、18 叶实整盘的 $K_{ii}$ | 右端为 $-K_{ib}$ 首列，参照为独立 SuperLU 解 |
| `many` | Poisson 和叶冠，1 列及 8 列 | 直接法一次分解后批量回代，PCG 复用预条件器后逐列从零开始 |
| `device` | 增大步数预算，比较主机和设备上的相同问题 | 软件调用成本、GPU 自定义核及线程数都会改变时间 |
| `accuracy` | 极弱激励下的临近共振响应 | 比较 $10^{-8},10^{-10},10^{-12}$ 三种相对残差目标和位移误差 |

[系统构造](systems.py)使用解析特征值和正交离散正弦变换解规则网格。罚刚度以秩一更新单独核对。`fem`、`many`、`device` 需另取得[叶盘](../../docs/rotor_fem.md)与[叶冠](../sector_mesh/README.md)网格。

## 新求解器怎样验证

[公式和调用示例](../../docs/fem.md)涵盖稀疏迭代、分解复用和弹簧扫描。下面的轻量实验不下载网格或工业数据。

~~~bash
python -m pip install -e ".[fem,amg]"
python -m research.sparse_solvers.verification
~~~

| 输出表 | 对照 | 复核重点 |
|---|---|---|
| `pcg.csv` 的 `weak` 和 `weak+mode` | 极弱激励下加入解析第一振型 | 同时看两种残差和相对位移误差。迭代步数不包含粗空间准备 |
| 同表的 `H8`、`H8+V`、`H8+V+rigid` | 24 × 4 × 4 个单位立方体，根部固支，自由角点加载 | 同一刚度和载荷，依次用 Jacobi、单候选 AMG、六个刚体候选 AMG，与稀疏直接解比较 |
| `ports.csv` | 两根相同悬臂梁自由端的两个弹簧，两个载荷列 | 用独立增广方程核对力和位移。比较直接求出的弹簧力和位移差乘刚度的误差，检查整体平衡 |

工业算例在[下载与测试方案](../benchmarks/industrial/README.md)中单独列出。`CPU-Checked` 和 `GPU-Checked` 为 Jacobi-PCG，`CPU-V` 和 `GPU-V` 使用同一平滑聚合、对称 V 循环和双残差验收。`CPU-AMG` 保留 PyAMG 原基线。大网格先跑单载荷再增加列数，分开记录 CPU 建层、传输和设备迭代的影响。`GPU-V` 的 `setup_ms` 包括建层、拷贝和同步。

~~~bash
# 先取所需模型。GPU-V 需要 CuPy，PARDISO 需另设 MKL_RT。
python -m research.sparse_solvers.industrial rail-79841 rail-317377 rail-1265537 gyro --download
python -m research.sparse_solvers.industrial rail-79841 rail-317377 rail-1265537 --reference PARDISO-8 --methods CPU-V GPU-V --maxiter 200 --repeat 3
python -m research.sparse_solvers.gyro --methods Fresh-8 Reuse-8 Shifted-8 --maxiter 16 --repeat 3
python -m research.sparse_solvers.gyro --methods Static-SuperLU Static-PARDISO-1 Static-PARDISO-8 Static-cuDSS --maxiter 32 --rtol 3e-9 --response-rtol 1e-7 --repeat 1
python -m research.sparse_solvers.gyro --methods Static-SuperLU Static-cuDSS Batch-SuperLU Batch-cuDSS --maxiter 32 --rtol 1e-8 --response-rtol 1e-7 --repeat 1 --block 5 --cuda-replay
~~~

频响对照的 `Fresh-8` 逐频完整分析和分解，`Reuse-8` 只复用符号分析。`Shifted-8` 在首频点分解一次复矩阵。`Static-*` 分解一次实静刚度 K，每次只需一列实右端，允许实基恢复复响应。cuDSS 在 GPU 上分解和回代，基、正交化、测点与外部动刚度残差核验在主机上。没有前缀的 SuperLU、PARDISO-1、PARDISO-8 和 cuDSS 使用双列实回代做 GMRES 预条件。

`Batch-*` 同样使用静刚度逆，按 `--block` 指定的频率数分块，默认 8。用块内扩充的基重新投影较早频点，仍需逐点核验。选择实静刚度方法或 `Shifted-8` 时可加 `--cuda-replay`，仅将有相消风险的内部补偿复核交给 CUDA。即使锚点用 CPU 求解也会用到 CuPy。未通过安全余量的列由 CPU 完整求和，校正步骤始终在 CPU。每个频点记录是否启用、采纳次数 `cuda_checks` 与退回次数 `cuda_fallbacks`。去掉该选项即可对照主机复核。

分块时 `block_start` 标识组首，组内共同准备、扩基和重建时间记入组首。按同一次序的整段 `total_ms` 求和，每行不代表独立单频耗时。`field_dimension` 为当前位移实际采用的维数，可能比累计维数小。五频升序、块宽 5 的本机验证中，逐点法的 1800 Hz 检测向量超差，分块法通过，SuperLU 与 cuDSS 均仍需十次回代。力残差通过不保证弱测点正确。

共用基的方法用 `--maxiter` 限制整段基维数。`steps` 为新增回代次数，`basis_size` 为累计维数，`basis_bytes` 只计两组大基数组的已分配容量。`shifted_residual` 对应归一化移位方程，`refinements` 为接受的投影修正次数。内部残差检查计入计时，外部统一复核另计。选择频点顺序会改变扩基时机。

从 `31ec0e2` 起，`gyro.csv` 的 `passed` 要求 `info == 0`、`balance_passed` 和 `response_passed` 同时成立。原复动刚度残差与 `--rtol` 比较，全场 `forward` 和检测向量 `output_error` 分别与 `--response-rtol` 比较，后者默认 1e-7。老表可按这三个条件重新判定。保留 `MISS`，单独复核弱通道及相位。见[弱信号反例与真实五频对照](../../docs/reuse_and_checks.md)。

短基回退时仍按整块实际新增的基列数计费。[回代计数反例](../../tests/test_gyro_response.py) 将第二次逆作用放大 1%，首点退回一维基。实际已做两次回代，旧的位移维数差只记录一次。三点的 `steps` 现为 2、0、0，`field_dimension` 为 1、2、2，测点超差仍保留。

## 千万自由度的对照

以下三组按**方程数**分档。下载、验收和容量检查按[工业测试方案](../benchmarks/industrial/README.md)执行。先在较小矩阵上验证 CPU、GPU 与 oneMKL 后端。`--cooldown` 是单次 GPU 测量结束后暂停的秒数，独立于 `total_ms`。长时间满载还需单独监测温度和可用容量。

~~~bash
python -m research.sparse_solvers.run ten --methods CPU-DST GPU-DST GPU-Checked CPU-Checked --maxiter 100 --repeat 3
python -m research.sparse_solvers.run ten-poisson --methods CPU-DST GPU-DST GPU-Checked --maxiter 60 --repeat 3 --cooldown 6
python -m research.sparse_solvers.layered --section 1265537 --layers 8 --threads 8 --methods GPU-V CPU-V --repeat 3
python -m research.sparse_solvers.industrial rail-79841 --width 7 --reference PARDISO-8 --methods CPU-Block CPU-V GPU-Block GPU-V --maxiter 130 --repeat 3
~~~

1. **规则网格**。$219^3$ 个内部未知量，零 Dirichlet 七点模板，比较 $A$ 与 $A+I$。相同随机参考解，分别由完整 CSR 构造右端。[DST-I](../../nhp/fem/separable.py)用三方向特征值之和直接求逆，GPU 以奇延拓的实 FFT 实现。它利用了已知网格结构，不读 CSR。移除单位阵会降低最小特征值。限步结果只说明给定预算下的误差。
2. **派生钢轨**。由 [FEniCS Rail](https://doi.org/10.5281/zenodo.5113560) 的 $K=S+M_\Gamma$、质量矩阵 $M$ 与 7 个原始输入构造 [8 层导热系统](layered.py)。$A=I\otimes K+L\otimes D$，$L$ 为两端绝热的路径图 Laplacian，$D=\gamma\,\mathrm{diag}(M\mathbf 1)$，$\gamma=s(\mathbf 1^TK\mathbf 1)/(\mathbf 1^TM\mathbf 1)$，无量纲参数 `--strength` 默认 $s=1$。各层循环取一列，合成一个右端。[分层直接法](../../nhp/fem/layers.py)沿层做 DCT-II，求 $K+4\sin^2(j\pi/(2m))D$，$j=0,\dots,m-1$。指定 `--threads` 后复用 PARDISO 符号分析，逐层重做数值分解。PCG 用完整耦合 CSR，预条件器在各层独立复用同一截面 V 循环。核对原方程、总热量平衡和全部测点矩阵的 Frobenius 相对差。耦合为人为构造，不能当作原作者发布的三维模型。
3. **原生工业矩阵**。参见 [M³E 入口](m3e.py)。分别检查制造解、内存上限、单载荷、重复载荷与误差随步数的变化。静力正定结果不能外推到不定的动刚度或非线性外迭代。

`CPU-Block`、`GPU-Block` 共用一个预条件器和块 Krylov 空间。与逐列求解对照时，应按同一批右端的总时间和最差列误差比较。块步数不能直接除以逐列累计步数得到加速比。

### 气藏弹性矩阵的首层存储与局部对照

先按[工业测试方案](../benchmarks/industrial/README.md)下载并校验 M³E 的 `guenda11m`。安装可选依赖 `pyamg` 后运行[节点邻域实验](reservoir.py)。两个入口均读取本机校验过的原始矩阵，输出到独立目录。

~~~bash
python -m research.sparse_solvers.reservoir --full-graph
python -m research.sparse_solvers.reservoir --seeds 0 1908733 3817465 --radius 8 12 --repeat 3
~~~

**全图只做符号计算**。按完整 xyz 节点分块读入 CSR，将各个非空 $3\times3$ 块压成一条布尔连接。使用与节点聚合相同的零强度阈值和标准聚合，得到布尔映射 $T$。对 $k=3,6$ 统计首层 $A,P,R,RA,(RA)P$ 的块结构，后两项来自布尔乘积 $T^T G$ 和 $(T^T G)T$，其中 $G$ 为节点连接矩阵。若块尺寸为 $r\times c$，共有 $m$ 个块行、$s$ 个非空块，则双精度、32 位索引的 BSR 字节数为

$$
S=(8rc+4)s+4(m+1).
$$

`symbolic.csv` 的 `subtotal_bytes` 只合计上述五个数组的结构预算。单份最细 CSR 和单份候选另列。数值消去、近对称矩阵的对称化、底层工作区、更粗层平滑、格式转换以及主机与设备副本都会影响实际峰值。不能据此直接批准全尺寸构层。

**局部只求固定外部位移的派生问题**。使用从零开始的节点号，按连接图距离逐圈扩张，保留整组三个分量。令 $I$ 为保留自由度，求 $A_{II}x_I=b_I$，外部位移取零。保留原对角，重新生成 $b_I=A_{II}x_I^*$，记录被截断的 $A_{I\bar I}$ 非零数 `cut_nnz`。半径按图距离计，与物理长度无关。超过 `--max-nodes` 会停止，不会截取半圈。固定边界可显著改变低频模态，局部迭代步数不能预测原方程的收敛。

`local.csv` 对照节点块 Jacobi、标量 V 循环、节点三列平移与六列归档候选。归档第一轴来自节点编号，六列仅作代数候选。排除预热轮，逐项核对原始子块的两种真实残差、前向误差和能量误差，保留未通过记录。全尺寸原方程另见 [M³E 入口](m3e.py)。

### 最细层加法能否节省总耗时？

对 H8 梁或相同外部约束的气藏邻域启用 `--additive`。保留四个原有方法，增加单点 Jacobi 对照 `Checked` 和[仅最细层加法校正](../../docs/fem.md)的 `Additive3`、`Additive6`。相同后缀的 `Elastic` 和 `Additive` 使用同一组候选与层级构造。两条命令均可将 `cpu` 改成 `cuda`，需本机支持 CuPy。全图符号计数不接受加法选项或 CUDA。

~~~bash
python -m research.sparse_solvers.elasticity --device cpu --nx 24 --width 4 --loads 3 --additive
python -m research.sparse_solvers.reservoir --device cpu --seeds 0 1908733 3817465 --radius 16 --additive --repeat 3
python -m research.sparse_solvers.reservoir --device cpu --seeds 3817465 --radius 16 --loads 4 --additive --repeat 3
~~~

气藏邻域可用 `--loads` 一次建立预条件器，逐列独立求解。第 $j$ 列按从零开始的编号取随机种子 $42+j$ 构造参考位移，增加列数时原有列保持不变。载荷、参考位移和返回解均按整批保留，列数应结合主机内存选择。记录中 `steps` 是累计步数，误差分别取最差列。改变列数时优先比较直接实测的整批耗时。

排除第 0 轮。先检查 `passed`、双残差、位移和能量误差，梁还应检查末端输出。对于通过的记录，`solve_ms / steps` 衡量每步平均求解开销，包含外层更新、真实残差检查和必要传输。另比较建立层级的时间与整次时间。若加法优于乘法，再与单点和节点块 Jacobi 比较，才能判断粗层校正本身是否值得。不要把限步失效的短耗时作为加速。

### 只旋转坐标轴会不会改变收敛？

`--block` 增加 [Damped3 和 Damped6](../../docs/fem.md)。它们在乘法 V 循环的最细层用三分量块平滑。用相同后缀的 Elastic 作对照，保持聚合、候选与粗层算法一致。另与没有粗层的 Nodal 比较。这里每个右端仍单独做 PCG，与同时推进多列的 `CPU-Block` 不同。

~~~bash
python -m research.sparse_solvers.elasticity --nx 16 --width 4 --block --foundation 1000
python -m research.sparse_solvers.elasticity --nx 16 --width 4 --block --foundation 1000 --rotate 45
python -m research.sparse_solvers.elasticity --nx 12 --width 3 --block --poisson 0.499 --maxiter 1000
python -m research.sparse_solvers.reservoir --seeds 1908733 --radius 16 --loads 3 --block
~~~

默认仍用 $\nu=0.3$ 的无附加支承 H8 悬臂梁。先在每个自由节点的原 $x$ 方向接入刚度 `--foundation` 的对地弹簧。随后按 `--rotate` 给定的角度绕 $(1,1,1)$ 统一旋转分量基。记 $T=I\otimes Q$，方程、载荷、参考解、近零空间列和观测矩阵依次变为 $TAT^T,TF,TX_*,TB,CT^T$。只改变角度时，物理问题不变。改变弹簧或泊松比时，问题本身已改变。接近不可压缩时位移型 H8 可能发生体积锁死，这里只验证离散方程。固定外边界的气藏子块只开放平滑器选项。

默认三列单位端点力与三行测点满足 $C=F^T$。此时 `corrected_output` 另报静柔度校正后的最差列相对误差。令 $X$ 为返回的三列位移，$E=X_*-X$，由实对称性得

$$
G=F^T A^{-1}F,\quad
\widehat G=F^T X+X^T(F-AX),\quad
G-\widehat G=E^T A E .
$$

该复核复用已算的残差和位移，不求额外伴随解。它在求解计时之外执行，使用普通双精度稀疏乘法，强相消时仍受舍入影响。测点与载荷不匹配时该列留空。校正不改变全场解、`output` 或 `passed`。任一列 PCG 复核拒绝时保留失败，普通重算与求解器的两种残差各取较大值。另行核对测点，不能用校正后的柔度替代位移验收。

### 需要位移场时，如何挑选载荷列再求解？

[同位端口试验](adjoint.py)用补偿残差 $R=F-AX$ 计算 $\eta_j=\|(X^TR)_{:j}\|_2/\|\widehat G_{:j}\|_2$。若所有列都达到双残差要求且估计有限，只对 $\eta_j$ 超过目标一半的列解 $A\Delta x_j=r_j$。增量相对容差为 $\min(0.01,0.1\,\mathrm{goal}/\eta_j)$。初值和校正共用一个预条件器及每列的总步数上限。默认最多校正两轮，每轮返回独立位移快照。适用于少数实静力端口。

~~~python
from nhp.fem import PCG
from research.sparse_solvers.adjoint import collocated
from research.sparse_solvers.elasticity import beam, rotate
from research.sparse_solvers.solvers import errors

case, B = rotate(*beam(16, 4, 3, False, foundation=1e5), 45)
solver = PCG(case.a, preconditioner="elastic-block", candidates=B)
for x, check in collocated(solver, case.b, goal=1e-6, maxiter=550):
    print(check["steps"], check["balanced"], check["estimate"], errors(case, x)["output"])
~~~

这里的 `balanced` 只说明原方程的两种残差和各次内层迭代均通过。$\eta_j$ 看不到二次项，可能漏掉弱模态。若只有一列载荷，Galerkin 正交性甚至可能令 $X^TR$ 为零。详见[两自由度反例](../../tests/test_adjoint.py)。校正次数和分流阈值只供试验，必须另查参考解、测点或独立伴随。

### 自柔度漏判与物理方向 / Independent compliance probes

[自柔度试验](compliance.py)在相同的 PCG 位移上比较[二次余项检测](../../docs/fem.md)。固定使用单位 H8 网格，刚度按 $(K+K^T)/2$ 对称化，参照解与所有复核共用同一矩阵。先取 $f_0=Kv/\|Kv\|_2$，$v$ 为固定种子 77 的标准正态向量。再叠加微小的 $a q/\|q\|_2$。下列命令不下载数据，需安装 `[fem,amg]` 可选依赖。

```bash
python -m research.sparse_solvers.compliance --spring 1e-12 --rtol 1e-4 1e-6 --repeat 3
python -m research.sparse_solvers.compliance --spring 1e-10 --amplitude 0
python -m research.sparse_solvers.compliance --spring 0 --nx 40 --amplitude 1e-5 --rtol 1e-3 1e-4 1e-6
```

- `--spring σ` 为正时每个自由度接地一个线性弹簧，$A=K+\sigma I$。分别对 $x$ 平移和绕 $z$ 转动叠加载荷。支承很软时，量级约为 $a^2/\sigma$ 的柔度增量可能很明显。浮点组装的 $K$ 不保证精确保留六个零模态，不把 $\sigma$ 当作已知谱下界。
- `--spring 0` 改为固定 $x=0$ 截面。令 $t=x/L$，$y$ 从中性面起算，$\phi(t)=t^2(3-t)/2$。面内载荷沿 $q=(-y\phi'(t)/L,\phi(t),0)$。面外对照只在末端面沿 $z$ 均布。试探空间保留面内形状，故意遗漏独立的面外弯曲。
- `--amplitude 0` 仅计算 $f_0$。`Jacobi`、`Elastic3`、`Elastic6`、`Block6` 分别用对角、三列平移、六列刚体和六列刚体配节点块平滑。`--device cuda` 只把 PCG 及相应预条件操作移到 GPU。

`compliance.csv` 每个求解对应多行。先用 `trial>0`、`balanced` 和 `ref_ok` 过滤，再统计 `error` 超过 `--goal` 时有多少次 `signal` 同样超过目标。统计求解次数时每个试次、方法、载荷和容差只计一次。

| 字段或方向 | 计算方式 |
|---|---|
| `reference`、`ref_ok` | SuperLU 解后补偿残差再校正两次。末次柔度相对变化须不超过目标的 1/100，最终相对残差须不超过 $10^{-9}$。只用于小模型数值对照，未提供严格误差界。 |
| `balanced`、`raw_error` | 求解器成功且独立复核两种残差达标。另报原始 $f^Tx$ 的相对误差。 |
| `linear`、`error` | $|x^Tr/H_0|$ 及 $H_0=f^Tx+x^Tr$ 的实际相对误差。前者是对一阶项的比较量。 |
| `Cycle`、`Rigid3`、`Rigid6`、`Bend` | 单次当前预条件器作用、三平移、六刚体或单个面内弯曲方向。悬臂的刚体列已切去固定截面。 |
| `Combined`、`Enriched` | 六刚体与可用的面内弯曲形状，加单次预条件方向或增量方程的有限步 PCG 方向。`--extra` 指定增量迭代上限，零则跳过后者。另报其步数和是否收敛，近似方向也可用于投影。 |
| `signal`、`corrected`、`passed` | $(L-H_0)/L$ 和 $L$ 的实际相对误差。$H_0$ 或 $L$ 非正时信号留空。通过要求参照、双残差和修正后自柔度均合格。小信号不能排除超限。 |
| `setup_ms`、`solve_ms`、`linear_ms`、`probe_ms` | 每个预条件器建一次，每列及每个容差解一次。线性指标和每种方向分别从位移独立复核，均含主机补偿残差，不能累加重复的建层与求解时间。 |

**事前校正与独立复核**　在同一命令上加 `--balance`，把六个刚体方向传给 `PCG(..., coarse=...)`，悬臂再加面内弯曲列。原有的 `candidates` 仍然只指导 AMG 插值。`Cycle` 始终单独测基础预条件器作用，`Enriched` 的有限步 PCG 跟随实际求解配置。前者能否识别已被相同插值漏掉的残差，需要另作对照。

```bash
python -m research.sparse_solvers.compliance --spring 1e-12 --floor 5e-13
python -m research.sparse_solvers.compliance --spring 1e-12 --floor 5e-13 --balance
```

`--floor α` 启用[小矩阵独立验算](enclosure.py)。它把已存储的二进制双精度系数按共同的二次幂放大成 Python 整数。先用浮点 Cholesky 为 $A-\alpha I$ 提议一个近似逆三角基 $T$。再用精确整数乘法验证 $T^T(A-\alpha I)T$ 的每行对角元严格大于其余元素绝对值之和。该对称矩阵正定，所以 $T$ 满秩且 $A\succ\alpha I$。任一步失败就拒绝该谱下界。未通过不能推出原矩阵不正定。

对每个参照位移 $u$ 用有理数计算 $r=f-Au$、$h_0=f^Tu+u^Tr$，将 $[h_0,h_0+r^Tr/\alpha]$ 两端转回双精度并各朝外再移一格，记录为 `ref_lower` 和 `ref_upper`。此时 `ref_ok` 还要求下端为正，参照值与两端的相对偏差均不超过目标的 1/100。`passed` 对修正值和区间两端用有理数核验相对误差目标，`corrected` 仍相对于数值参照。区间仅针对存储方程的自柔度，不包括装配、建模、离散化或浮点投影的误差。整数检查使用稠密三次复杂度计算，限制在 512 个自由度内，不进入大规模求解和计时。

### 同一气藏子块，界面越小越好吗？

[分层分区实验](reservoir_schur.py)在上述固定边界邻域上比较两种出发点。`seed` 直接从选定节点分层，`peripheral` 先找到一个最远节点，再从那里重新分层。两种方法都选择最靠近累计节点数分位点的完整层，并给相邻内部区域各留至少一层。无权图中一条边只可能连接同层或相邻层，因而不会跳过完整界面。层宽不均时，内部节点数不一定均衡。

~~~bash
python -m research.sparse_solvers.reservoir_schur --seeds 0 1908733 3817465 --radius 8 --parts 2 4 --repeat 3
python -m research.sparse_solvers.reservoir_schur --seeds 1908733 --radius 8 --parts 2 4 --loads 3 --repeat 3
~~~

`Nodal` 在全域做三分量块 Jacobi PCG。整块直接法有两种设置，`SuperLU` 使用 `MMD_AT_PLUS_A` 排序及默认主元策略，`SuperLU-Symmetric` 采用与局部子域相同的对称模式、零主元阈值和关闭平衡缩放的设置。后者仅用于已校验的实正定问题，用 $(A+A^T)/2$ 分解，最终仍用原始 $A$ 验收。三种全域对照每轮各执行一次。只与默认直接法相比，可能把分解选项带来的差异误归于分区。

另两种方法对每个分区分别测试，`Schur` 用 $\mathrm{diag}(A_{\Gamma\Gamma})$，`Schur-Principal` 额外分解 $A_{\Gamma\Gamma}$ 作为预条件器。两者默认通过局部回代应用 Schur 算子。仅比较子域数和界面大小会漏掉内部填充与每步回代成本。可用 `--methods Nodal Schur Schur-Principal` 跳过整块分解。扩大半径前需先核算容量。

本入口与 `reservoir` 共用制造解。第 $j$ 列从零计数，随机种子为 $42+j$。旧版 `reservoir_schur` 从一个生成器连续取数，只有第一列能直接和新版对齐。

`schur.csv` 的 `imbalance` 是最大内部节点数与平均值之比。`interior_nnz` 与 `largest_nnz` 是内部 SuperLU 存储计数之和及最大值，`factor_nnz` 还包含可选的界面主块分解。这些计数不等于进程峰值。`cold_ms` 包含从局部矩阵构图、分区与求解器整次计时，不含抽取、生成制造解和外部复核。每批共用一次分解，`steps` 累加各列步数，误差取最坏列。不同载荷数保留相同的第一列。

## 怎样读数

实对称正定系统 $Ax=b$ 使用正定的 $M$ 近似 $A$。PCG 对应的谱为 $S=M^{-1/2}AM^{-1/2}$。令 $\kappa=\lambda_{\max}(S)/\lambda_{\min}(S)$，有经典上界

$$
\frac{\|e_j\|_A}{\|e_0\|_A}\le 2\left(\frac{\sqrt\kappa-1}{\sqrt\kappa+1}\right)^j .
$$

上界没有利用特征值聚簇和载荷投影。`CPU-J` 采用 $M=\operatorname{diag}(A)$，可用 `CPU-CG` 检查预条件器的作用。`CPU-AMG` 使用 PyAMG 的平滑聚合与对称 V 循环，未为弹性配置刚体近零空间。[多线程基线](threaded.py)使用 PyTorch CSR。`GPU-J` 使用 CuPy CG。[GPU-Graph](graph.py)将一步 PCG 及自定义行核捕获为 CUDA Graph，仍每步读回残差标量。两个 GPU 版本的差值包括稀疏核和归约实现的影响。

[计时与误差](solvers.py)从主机 CSR 和主机载荷开始。`setup_ms` 包含预条件器或分解，`solve_ms` 包含求解和结果回传，`total_ms` 还覆盖上下文退出。库的内存池和 Python 对象可在计时外释放。网格、装配、参照解和验收不计入。每个算例先预热一轮，之后轮换顺序，取三轮整次耗时的中位数，不相加各阶段的中位数。

- 静态和机床测试的 `passed` 要求各列重算的 $\|b-Ax\|_2/\|b\|_2$ 均达标。新增的 `-V` 和 `-Checked` 方法还要求对角缩放后的相对残差达标。`steps` 在静态表中是各列迭代步数之和，`capped` 是触及步数上限的列数。失败记录保留。
- `forward` 和 `energy` 分别给出最差列的相对解误差与相对能量范数误差。`accuracy` 中令最小和最大特征值之比为 $10^{-9}$，两模态的载荷幅值之比为 $5\times10^{-9}$。只解最高模态就可能满足残差，却遗漏了位移幅值为它 5 倍的最低模态。双精度下极小特征值还会受到装配舍入影响。
- [罚刚度试验](penalty.py)对照 $A_0x+vf=b,\ f=kv^Tx$。柔度解为 $f=(v^TA_0^{-1}b)/(1/k+v^TA_0^{-1}v)$。检查由相对位移恢复的力与由基础结构平衡恢复的力。这里保持接触闭合，未模拟粘滑或分离。

## 可选后端

安装 `python -m pip install -e ".[fem,cuda]" pyamg`。PARDISO 需单独安装 oneMKL，按[接口说明](../../docs/fem.md)配置 `MKL_RT`。线程后缀为请求数。运行前设置 `OMP_NUM_THREADS`、`OPENBLAS_NUM_THREADS`、`MKL_NUM_THREADS` 为 1，逐组串行运行，不要让其他任务同时占用显卡。

~~~bash
python -m research.sparse_solvers.run fem --methods CPU-CG CPU-J Torch-J-8 GPU-J CPU-AMG PARDISO-8 cuDSS
python -m research.sparse_solvers.run many --methods Torch-J-8 GPU-J CPU-AMG PARDISO-8 cuDSS
python -m research.sparse_solvers.run device --maxiter 6000 --methods Torch-J-8 GPU-J GPU-Graph PARDISO-8 cuDSS
python -m research.sparse_solvers.run volume --maxiter 2500 --methods Torch-J-8 GPU-J GPU-Graph CPU-AMG PARDISO-8 PARDISO-16 cuDSS
python -m research.sparse_solvers.run refined --maxiter 5000 --methods Torch-J-8 GPU-J GPU-Graph CPU-AMG PARDISO-8 cuDSS
python -m research.sparse_solvers.run large --methods CPU-J Torch-J-8 GPU-J
python -m research.sparse_solvers.penalty CPU-CG CPU-J GPU-J PARDISO-8 cuDSS
~~~

千万级算例存储的是稀疏线性系统，未知量数不等于三维实体单元数。三维直接法的填充可能远大于原始 CSR，运行前应单独核对资源。以上 PCG 路径用于研究，未替代非线性求解器和模态迭代中的默认逆作用。

## 公开工业模型

[工业算例下载与测试方案](../benchmarks/industrial/README.md)包含缓存位置、下载命令、静态分组和频响、传热验收步骤。只在显式请求时下载。[矩阵清单](industrial_data.py)与[机床清单](max_stand.py)按 SHA-256 校验。每次运行写入 `results/runs/` 下的独立目录。工业模型包含简化几何和公开离散系统，未提供独立测量时，交叉核验限于给定方程的数值解。

| 输入名 | 来源与计算边界 | 右端或输出 |
|---|---|---|
| `nasa4704` | [NASA Langley 结构矩阵](https://sparse.tamu.edu/Nasa/nasa4704) | 随矩阵发布的右端，未指认部件 |
| `BenElechi1` | [Arcelor 提供的系统](https://sparse.tamu.edu/BenElechi) | 40,543 列原始稀疏载荷，按索引等距选列后才转稠密 |
| `gyro` | [Butterfly 陀螺](https://modelreduction.org/morwiki/Butterfly_Gyroscope)与[模型说明](https://sparse.tamu.edu/Oberwolfach) | 静力取输入通道 B，频响按每个电极 0.055 μN 激励，C 是 12 路位移输出 |
| `rail-79841`、`rail-317377`、`rail-1265537` | [FEniCS Rail](https://zenodo.org/records/5113560)，J. Saak 与 M. Behr，CC BY 4.0 | 取稳态 $(S+M_\Gamma)X=B$，7 个冷却通道，沿用 `getrail.m` 的 6 行输出系数 |
| `max` | [Model of a machine tool stand](https://doi.org/10.5281/zenodo.10039696)，CRC/TR 96，TU Dresden，v1.0，CC BY 4.0 | 四部件首步，另可联算停机首小时，输出 69 路端口温升 |
| `ct20stif`、`pwtk` | [缸体](https://sparse.tamu.edu/Boeing/ct20stif)、[加压风洞](https://sparse.tamu.edu/Boeing/pwtk) | 只有刚度，使用制造解 |
| `crankseg_1`、`bmw7st_1`、`audikw_1` | [PARASOL 的曲轴局部、车身、汽车曲轴](https://sparse.tamu.edu/GHS_psdef) | 只有刚度，使用制造解 |

[静态试验](industrial.py)为最后两行设 $x_* \sim \mathcal N(0,I)$，随机种子 42，令 $b=A x_*$。这可以识别低刚度方向的误差，不能预测实际载荷下的位移。含载荷的系统默认使用 SuperLU 对称排序、零主元阈值的独立参考，仅适用于这里核实的正定基准。大型系统建议显式用 `--reference PARDISO-8`，并用第二种后端交叉验证。被测方法与参考方法相同得到的解差不能作为独立证据。

除了原始相对残差，还记录 $D=\mathrm{diag}(A)$ 对应的 $\|D^{-1/2}r\|_2/\|D^{-1/2}b\|_2$ 和输出相对差 $\|C(x-x_*)\|_2/\|Cx_*\|_2$。多列分别取最差值，不能用残差达标替代输出验收。大曲轴原文件约 530 MB，直接分解前需单独检查内存。

[机床首小时](max_stand.py)按原始静止工况以 10 s 步进，各部件内部后向 Euler，部件间按上一步的温升差显式换热。每个部件独立保留一个分解或预条件器。`max_stand.csv` 的总耗时包括耦合反馈、载荷更新、求解、端口读出和真残差复核。`max_stand_reference.csv` 记录 SuperLU 的步末温升与该步施加的通量，首小时后的进给和摩擦热未建模。

[陀螺频响](gyro.py)采用 $e^{i\omega t}$，方程为 $[(1+i\omega\beta)K-\omega^2 M]x=BF$，$\beta=10^{-6}$ s。复动刚度逐频分解作为参照。GMRES 的基向量在 CPU，左预条件 $K^{-1}$ 用实部和虚部两列回代，同一扫频只分解一次 K。`gyro.csv` 中按方法与轮次求和 `total_ms`，首频含准备，末频含释放。比较 12 路复响应和同一主通道相位，通道顺序以 MAT 的 `cname` 为准。幅值按输入数值和模型坐标报告，公开数据没有独立标定长度单位。结构模型未包括科氏耦合。
