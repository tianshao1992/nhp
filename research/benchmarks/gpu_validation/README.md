# RTX 3090 与 A40 单卡复测

[稀疏求解器](../../sparse_solvers/README.md) · [工业输入与直接法预算](../industrial/README.md) · [执行入口](../../sparse_solvers/campaign.py) · [回归测试](../../../tests/test_campaign.py)

**要回答的问题**　引入节点平移和旋转能节省多少迭代，节省的时间能否覆盖建层和传输？局部分解后，界面问题值得再加一层粗空间吗？改变预压和激励时，哪些谐波可以复用稀疏分解的结果？

每台机器独立用一张卡。先复核数值，再比较同机 CPU 与 GPU，最后对照两台整机。两个 CPU 算法也在两机复核。所有结果留在获准的工作盘上。计划不需要个人账号、机器地址或私有模型。

## 1　固定提交，隔离环境

向下一个会话传递 **同一份完整的 40 位 Git SHA** 和本页。任何后续提交另开一轮。按现场授权核对机器、预约、实时负载、磁盘挂载与配额。下例在 Bash 中执行，`WORK` 为已存在的获准数据盘目录，`SHA` 由交接指定。保留调度器分配的单卡可见性，不改全局驱动、功耗或别人的任务。多卡可见时先明确获得分配的 GPU。

~~~bash
: "${WORK:?set approved work directory}" "${SHA:?set pinned commit}"
findmnt -T "$WORK"
df -h "$WORK"
grep -E 'MemAvailable|SwapFree' /proc/meminfo
cat /proc/self/cgroup
nvidia-smi
git clone --no-checkout https://github.com/tianshao1992/nhp.git "$WORK/nhp-$SHA"
cd "$WORK/nhp-$SHA"
git switch --detach "$SHA"
git rev-parse HEAD
git status --porcelain
~~~

已有该版本时可直接进入干净的检出目录。网络受限时用获准的源代码镜像或 Git bundle 保留历史和提交号。不要沿用指向旧源码或旧显卡的启动脚本。以下为独立 Python 3.11 环境示例。也可复用核对过版本的隔离环境，两端尽量匹配 NumPy、SciPy、PyAMG 和 CuPy。

~~~bash
python3.11 -m venv "$WORK/venv-$SHA"
source "$WORK/venv-$SHA/bin/activate"
unset PYTHONPATH NHP_RUN_PARENT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export NHP_INDUSTRIAL_DATA="$WORK/nhp-inputs"
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[demo,fem,amg,notebooks]' indexed_bzip2
~~~

按现场驱动与 CUDA 运行库选 **一套** CuPy。CuPy 计算与 CPU 版 PyTorch 可共存。以下命令二选一。`nvidia-smi` 的 CUDA 栏说明驱动支持的上限，实际加载的运行时由 `--probe` 核对。没有对应运行库时先准备与环境匹配的 CUDA 依赖。

| 环境 | PCG、AMG 和 DST | 可选的 `direct` 阶段 |
|---|---|---|
| CUDA 12 | `python -m pip install cupy-cuda12x==13.6.0` | `python -m pip install 'nvmath-python[cu12]==1.1.0' nvidia-cudss-cu12==1.0.0.35` |
| CUDA 13 | `python -m pip install 'cupy-cuda13x>=13'` | `python -m pip install -e '.[cuda]'`，确认 cuDSS 主版本为 1 |

~~~bash
python -m pip check
python - <<'PY'
import nhp, pyamg, skfem, scipy
print(nhp.__file__, pyamg.__version__, skfem.__version__, scipy.__version__)
PY
python -m research.sparse_solvers.campaign --probe
python -m research.sparse_solvers.campaign
python -m unittest discover -s tests -v
~~~

`--probe` 要求恰好一张可见卡，核对 FP64 计算、型号、计算能力、可用显存和 API 版本。核对实际加载的 `nhp` 在当前检出目录。保留测试总数、失败和每项跳过原因。若只验证此次变更，分别对 `test_campaign.py`、`test_multigrid.py`、`test_sparse_solvers.py`、`test_m3e_io.py`、`test_schur.py`、`test_contact_harmonics.py` 使用 `python -m unittest discover -s tests -p test_multigrid.py -v` 这样的命令。缺少可选后端须注明，CUDA 测试被跳过不能算完成 GPU 验证。

## 2　先验证三个算法

执行入口默认预览。传入阶段名和 `--execute "$SHA"` 才会运行一个阶段。每次复查版本和工作树，遇异常先核对输出再决定是否扩大规模。CUDA 任务还会单独调用一次探针。下面四个阶段均不需要下载数据。

~~~bash
python -m research.sparse_solvers.campaign cpu --execute "$SHA"
python -m research.sparse_solvers.campaign gpu --execute "$SHA"
python -m research.sparse_solvers.campaign schur --execute "$SHA"
python -m research.sparse_solvers.campaign contact --execute "$SHA"
~~~

| 阶段 | 后端与问题 | 对照与验收 |
|---|---|---|
| `cpu`、`gpu` | H8 悬臂梁，1,800 自由度，三列自由端角点力 | 同一全阶稀疏参考解。比较节点块 Jacobi、单候选 AMG、三平移和六个几何刚体候选。核对三向端点位移 |
| `cpu-medium`、`gpu-medium` | H8 梁，23,232 自由度，三列制造解 | 相同候选，跳过全局 LU。勿把载荷变化解释成纯网格效应 |
| `cpu-tight`、`gpu-tight` | 同一网格、载荷、预条件器与步数上限 | 只将双残差目标从 $10^{-8}$ 收紧到 $10^{-12}$，检查弱模态引起的端点误差能否降至 $10^{-6}$ 以内 |
| `schur` | CPU，H8 梁，2、4、8 子域 | 全局 SuperLU、全局 Jacobi PCG、界面 PCG，另加每个切面六个刚体方向。比较填充、步数和全成本 |
| `contact` | CPU，二维链，8 自由度，3 阶谐波 | 三频率、两幅值、三预压。每轮对照两种缓存设置及全阶 Newton，核对开离、滑移时间占比和分解数 |
| `ad` | CPU，固定频率 1.4、幅值 1、三预压 | 自动微分与全阶解对照，再与 `contact` 的相同工况比。它只跑两次正式轮，供核对导数路径 |
| `contact-large` | CPU，10,000 自由度，同一频率和三预压 | 跳过稠密 Newton，核对全阶力平衡与缓存开关的接触位移和反力。没有独立全阶解误差 |

### 物理与数值核对

**弹性多重网格。** [弹性入口](../../sparse_solvers/elasticity.py)沿用 [PCG](../../../nhp/fem/pcg.py)。在完整的节点 `xyz` 三元组上，三列候选是平移，六列再增加 $e_j\times(x_i-\bar x)/R$。按节点聚合，最细层插值只保留聚合内的局部基，后续层平滑插值。PyAMG 在主机建层，V 循环可在单卡执行。固定端已经消除自由刚体运动。候选帮助表达低能误差，不能代替约束。记录建层、传输与求解总成本，检查减少迭代是否值得。

**局部分解和界面迭代。** [SchurPCG](../../../nhp/fem/schur.py) 在每个子域复用内部稀疏 LU，通过回代计算
$S v=A_{\Gamma\Gamma}v-\sum_i B_i^T A_{ii}^{-1}B_i v$。
界面 PCG 后恢复内部位移，验收原方程。每个分割面有 6 个粗方向，宽度为 $w$、分为 $p$ 个子域时，一份稠密界面基占 $8\cdot3(w+1)^2\cdot6(p-1)^2$ 字节，还需投影副本、装配和局部因子。放大时用 `python -m research.sparse_solvers.schur --nx 64 --width 6 --parts 4 8 --manufactured --methods Jacobi Schur Schur-RBM`。后两个选项同时使用才能省去全局直接解。此处研究实正定系统。

**摩擦接触。** [ContactHarmonics](../../../nhp/fem/contact_harmonics.py) 将线性体缩到接触端口。设 $Z_\nu=K-\nu^2M+i\nu C$，对每个 $\nu=h\omega$ 缓存 $W_\nu=Z_\nu^{-1}[V,L]$。以 $d=V^Tx$ 迭代求 $d+V^TZ^{-1}VF(d)=V^TZ^{-1}Lb$，其中接触力耦合各谐波。重构全阶位移，再用它重新计算接触力。仅当 $M,C,K,V,L$ 不变且数值频率完全相同时复用该组响应列。改变激励幅值或接触律后仍须重求非线性根。预算只覆盖缓存列，奇异动刚度不适用。此处比较固定频率下同一解支，不能证明找齐孤立解。

## 3　工业与千万自由度

只有输入下载命令访问数据源。两机应各自在获准目录内离线复用已验证的同源缓存。在共享存储上只允许一个准备进程。先确认磁盘余量，两个 M³E 任务建议至少为输入和缓存预留 25 GiB。下载源、授权和摘要见[工业清单](../industrial/README.md)。可以逐例准备，用 `--workers 1` 避免并行解压依赖。

~~~bash
python -m research.sparse_solvers.industrial rail-79841 --download
python -m research.sparse_solvers.industrial rail-79841 --verify
python -m research.sparse_solvers.m3e Utemp20m --download
python -m research.sparse_solvers.m3e Utemp20m --prepare --workers 4
python -m research.sparse_solvers.m3e guenda11m --download
python -m research.sparse_solvers.m3e guenda11m --prepare --workers 4
~~~

按 `python -m research.sparse_solvers.campaign ten --execute "$SHA"` 的格式，每次替换一个阶段名。每次先核实当前资源和上阶段的误差。原始数据无须推到 Git，也不用从另一台测试机搬运。

| 阶段 | 等式或算子 | 比较条件 |
|---|---|---|
| `rail` | 79,841 阶钢轨传热，原始第一列载荷 | 同一 SuperLU 参照，比较 CPU、GPU V 循环和 6 路输出 |
| `direct` | 同一钢轨，原始 7 列载荷 | 可选 cuDSS 与 SuperLU，一次分解、批量回代。与 `rail` 的载荷数不同 |
| `ten` | $219^3=10,503,459$，七点模板加单位阵，制造解 | CPU 和 GPU 的 DST-I 与 Jacobi PCG。DST 只适用于可分离的规则模板 |
| `thermal` | Utemp20m，20,113,744 阶 | GPU 标量 AMG，250 步预算，间隔 8 步采样 |
| `reservoir`、`scalar` | guenda11m，11,452,398 阶 | GPU 节点块 Jacobi 与标量 AMG，各 64 步，分别每 8 步和 4 步采样 |

大型阶段的入口检查 Linux `MemAvailable`、可见的 cgroup v2 余量以及单卡空闲显存。`ten` 最少 12 / 6 GiB，三个 M³E 阶段最少 58 / 17 GiB，依次为主机和显卡。它们是起跑条件，无法保证峰值安全。调度器和容器还可能有更低限制。先核实实际配额，并在运行中持续监测。**不对 guenda11m 做全局数值分解**。直接法只按 [T03](../industrial/README.md) 做预算内的独立评估。`--trace` 是单次诊断，含观测和写盘时间，无预热。

### 额外研究，默认计划不启动

[guenda11m](../../sparse_solvers/m3e.py) 可从原压缩包读取作者的六列候选。校验 $[I_3\mid-[u_i]_\times]$、行数和解码摘要。第一个系数对全部节点都等于居中编号 $i-(N-1)/2$，所以 `archive6` 只代表原文件的候选空间，不能当作真实几何。以下首行只核验与制备。两条诊断直接调用研究模块，**不会经过 campaign 的内存检查**。需先通过 H8 及标量建层，单独估算 BSR 转换、粗层填充、设备副本和峰值余量。预算不明就保留待测。先试三列，复核峰值后再决定有无条件试六列。

~~~bash
python -m research.sparse_solvers.m3e guenda11m --prepare --basis archive6 --workers 4
~~~

~~~bash
# 有独立资源预算才逐项运行
python -m research.sparse_solvers.m3e guenda11m --trace --methods GPU-V --basis translations --interval 4 --maxiter 64
python -m research.sparse_solvers.m3e guenda11m --trace --methods GPU-V --basis archive6 --interval 4 --maxiter 64
~~~

M³E 的载荷是由原矩阵和固定种子 42 的参考位移生成的 $b=Ax_*$。对原矩阵保持 `--shift 0`。非零移位改变问题。多列复用另按 [T04](../industrial/README.md) 逐列记录，种子顺次递增。

## 4　读数与交接

**先看测点，再排速度。** 沿低刚度方向，$e=A^{-1}r$ 会放大很小的残差。`acceptance.json` 中的 `misses` 只检查各阶段的求解准则。`outputs_checked` 表示有输出误差列的正式行数，`output_warnings` 单列超过 $10^{-6}$ 的行数，`worst_output` 为最差相对输出误差。无测点时为零行和空值。警告保留正常退出码，供追查尚未达标的测点。若 `medium` 出现警告，在两端分别运行下列严格对照。比较同一批算法时只用同一容差下输出也达标的记录。

~~~bash
python -m research.sparse_solvers.campaign cpu-tight --execute "$SHA"
python -m research.sparse_solvers.campaign gpu-tight --execute "$SHA"
~~~

- 每个 `campaign` 目录位于 `research/sparse_solvers/results/runs/`。根层 `run.json` 记录版本、线程、软件包和探针，子目录保留求解器配置、CSV 和结束时间。`acceptance.json` 核对正式行数和残差，`misses` 非零时进程返回 1。中断、版本不符、缺行或缺少 `finished` 都要查日志。仅凭返回码不能判断数值收敛。
- 对线性解独立计算 $r=b-Ax$ 和 $D=\mathrm{diag}(A)$，要求 $\|r\|/\|b\|$ 与 $\|D^{-1/2}r\|/\|D^{-1/2}b\|$ 均不超过 $10^{-8}$，跨载荷取最差值。另查 `forward`、`energy` 和 `output`。若输出误差超过 $10^{-6}$，单独说明并复核参考解和弱模态，不纳入同精度物理量排名。SuperLU 与自己的参考解比较只检验一致性。
- 对接触解查 `residual`、`mismatch`，均要求不超过 $10^{-8}$。有全阶解时 `full_error` 须小于 $10^{-8}$。`port_difference` 记在配对的第二行，按先算一组的位移和力的联合范数与 1 的较大者归一，要求不超过 $10^{-10}$。默认 18 工况每轮冷算应有 72 次分解，缓存充足时按完全相同的数值频率去重。用同一轮全部工况求和后再比较中位数。
- 剔除 `trial=0`。其余按机型、算法、维数、载荷、精度分组，报正式轮中位数和范围。计时从已组装主机输入到主机输出，核对 `setup_ms`、`solve_ms`、`total_ms`，诊断使用秒。区分同机加速 $T_\mathrm{CPU}/T_\mathrm{GPU}$ 和整机比 $T_\mathrm{3090}/T_\mathrm{A40}$。主机建层、CPU 型号和线程设置会改变后者。限步未收敛只比相同步数下的误差，不能换算成达标速度。
- 另外记录 UTC 起止、CPU 型号与线程、驱动版本、ECC、功耗上限、其他作业、峰值 RSS、显存峰值、温度和时钟。可用 `/usr/bin/time -v` 包裹单阶段，并用现场监控或 `nvidia-smi dmon -s pucmt -d 1` 采样。探针只读启动瞬间。预留耗尽、发生换页、热降频或资源冲突时停止本次任务并标记原因。中断与重跑分开保存。
- 两机各输出一张汇总表。列出完整 SHA、阶段、硬件、矩阵与右端来源、载荷数、正式通过数、总时间中位数与范围、步数、双残差、输出误差、峰值内存、失败原因和证据目录。只交付代码和方案到 Git。数据、原始日志、结果和机器信息留在获准位置。

## 5　根据试验决定下一步

| 现象 | 下一步先做的小试验 |
|---|---|
| 六候选显著减步，端到端更慢 | 分开记录主机建层和设备迭代，多列复用同一层级，再决定是否压缩传递算子 |
| 界面迭代变少，LU 填充或粗空间过大 | 固定网格扫描分区数，比较 `factor_nnz` 和各阶段耗时，评估局部稀疏基 |
| 缓存命中率提高，接触求解仍慢 | 固定同一批工况，分别计时稀疏回代、事件投影和界面 Newton，核对切换附近的误差 |
| 原生气藏矩阵双残差与位移误差分离 | 保留原问题及失败曲线，核查自由度顺序、约束和候选空间，再决定是否扩展迭代预算 |
