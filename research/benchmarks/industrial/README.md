# 工业线性系统 · 下载与测试方案

[3090 与 A40 复测清单](../gpu_validation/README.md)包含钢轨对照、千万级内存检查和 guenda11m 三列与六列候选的可选试验。

从仓库根目录运行。这里仅维护公开输入的获取方式、试验条件与判据。原始文件、参考解和计时表均留在本机。[求解器原理](../../sparse_solvers/README.md) · [矩阵下载清单](../../sparse_solvers/industrial_data.py) · [机床模型清单](../../sparse_solvers/max_stand.py)

## 01　获取数据

Python 3.11 及以上。首次建议只用 NASA 小矩阵检查读取和求解。

~~~bash
python -m pip install -e .
python -m research.sparse_solvers.industrial nasa4704 --download
python -m research.sparse_solvers.industrial nasa4704 --verify
python -m research.sparse_solvers.industrial nasa4704 --methods CPU-J --rtol 1e-10 --maxiter 15000 --repeat 1
~~~

按需把 `nasa4704` 换成下表中的一个或多个输入名。完整数据约 1 GB，由 8 个 SuiteSparse MAT 文件、3 个钢轨 ZIP 和 4 个机床 MAT 组成。以下两条命令均不启动求解。

~~~bash
python -m research.sparse_solvers.industrial all --download
python -m research.sparse_solvers.industrial all --verify
~~~

- 默认缓存为 `research/benchmarks/industrial/inputs/`。在命令执行前设置环境变量 `NHP_INDUSTRIAL_DATA` 可改用已有目录，15 个文件直接放在该目录下。旧版缓存可从 `research/sparse_solvers/results/industrial/` 取 MAT、ZIP，从 `results/max_stand/` 取四个 MAT，保留原文件名。不要复制 CSV。
- `--download` 只下载缺失文件，按代码清单逐个验证 SHA-256。校验失败时保留原文件，核对来源后换空目录重新下载。`--verify` 只读本地文件，逐个校验摘要、加载矩阵、检查输入与观测维度。`all` 只允许用于这两种操作。
- 访问和复用遵循各来源条款。SuiteSparse 从佛罗里达大学 HTTPS 镜像读取对应组的 MAT 文件。钢轨模型由 J. Saak 和 M. Behr 提供，MAX 由 CRC/TR 96 提供，两套 Zenodo 数据均按 CC BY 4.0 发布。

| 输入名 | 方程规模 | 工况与核验目标 |
|---|---:|---|
| [nasa4704](https://sparse.tamu.edu/Nasa/nasa4704) | 4,704 | NASA 结构，原始右端，检查 CPU 求解链路 |
| [gyro](https://sparse.tamu.edu/Oberwolfach/gyro) | 17,361 | Butterfly 陀螺，静力输入 B，另核验 12 路检测位移的复频响 |
| [BenElechi1](https://sparse.tamu.edu/BenElechi/BenElechi1) | 245,874 | Arcelor 公开系统，比较单列与 8 列回代。原始 40,543 列先切片再转稠密 |
| [rail-79841、rail-317377、rail-1265537](https://zenodo.org/records/5113560) | 79,841 至 1,265,537 | 钢轨稳态冷却，7 个原始输入和 6 路输出，检查加密与预条件 |
| [max](https://zenodo.org/records/10039696) | 25,872 / 39,527 / 13,551 / 4,813 | 机床底座、立柱、电机和主轴，比较首步与连续换热 |
| [ct20stif](https://sparse.tamu.edu/Boeing/ct20stif)、[pwtk](https://sparse.tamu.edu/Boeing/pwtk) | 52,329 / 217,918 | 缸体、加压风洞，检查小残差和大解误差能否同时出现 |
| [crankseg_1、bmw7st_1、audikw_1](https://sparse.tamu.edu/GHS_psdef) | 52,804 / 141,347 / 943,695 | 曲轴局部、车身、大曲轴，检查量纲、填充和迭代预算 |

最后两行共五个系统只有刚度。取 `default_rng(42)` 生成标准正态制造解 $x_*$，令 $b=A x_*$。这里的解误差仅用于检验代数求解器。其余十个系统使用发布方给出的右端或输入模型。均不代替实机试验。

## 02　分层验证

| 层级 | 何时运行 | 检查内容 |
|---|---|---|
| 离线回归 | 每次修改读取、装配或求解代码 | 临时生成小型 MAT、Matrix Market 和 ZIP，独立稠密解、实块复方程、端口换热与限步失败 |
| 小型实数据 | 修改依赖或更换计算机 | 先跑第 01 节 NASA，再按需要取 `gyro`、`max`、`rail-79841`，检查物理输出 |
| 完整静态对照 | 新增求解器或预条件器 | S01–S09，固定矩阵和右端，对比真残差、解误差、内存和时间 |
| 频率与时间序列 | 改动分解复用或模型输入 | D01–D04，核对复幅相、多通道响应、时序与能量交换方向 |

~~~bash
python -m unittest discover -s tests -p "test_industrial*.py" -v
python -m unittest discover -s tests -p "test_gyro_response.py" -v
python -m unittest discover -s tests -p "test_max_stand.py" -v
~~~

没有真实输入时，依赖外部文件的用例跳过，其他测试不联网。硬件速度不作为 CI 断言。

## 03　静态对照 S01–S09

完整配置需 `python -m pip install -e ".[fem,cuda]" pyamg`、支持的 NVIDIA 环境及 [oneMKL LP64 配置](../../../docs/fem.md)。启动前将 `OMP_NUM_THREADS`、`MKL_NUM_THREADS`、`OPENBLAS_NUM_THREADS` 设为 1。`Torch-J-8` 与 `PARDISO-8` 分别请求 8 线程。每次只运行选定的一组，避免并发占用。大曲轴需先确认因子填充、可用内存和显存。监控温度、频率与热降频标记，出现降频时停止该批并单列，不与常规计时合并。

| 组 | 目的 | 解法配置数 | 预热后轮数 |
|---|---|---:|---:|
| S01 | 结构单列和四个机床部件首步 | 50 | 3 |
| S02 / S03 | 同一 Arcelor 矩阵的单列和 8 列，比较一次分解与回代 | 5 / 2 | 3 |
| S04 | 收紧缸体残差门槛，诊断弱方向误差 | 1 | 1 |
| S05 / S06 | 大曲轴的短预算与延长迭代 | 3 / 1 | 1 |
| S07 / S08 / S09 | 三档钢轨单通道，加密时比较 Jacobi 与 AMG | 6 / 6 / 4 | 3 |

~~~bash
# S01
python -m research.sparse_solvers.industrial nasa4704 gyro ct20stif bmw7st_1 crankseg_1 pwtk max --methods Torch-J-8 GPU-J GPU-Graph PARDISO-8 cuDSS --maxiter 2000
# S02
python -m research.sparse_solvers.industrial BenElechi1 --reference PARDISO-8 --methods Torch-J-8 GPU-J GPU-Graph PARDISO-8 cuDSS --maxiter 2000
# S03
python -m research.sparse_solvers.industrial BenElechi1 --reference PARDISO-8 --methods PARDISO-8 cuDSS --width 8 --maxiter 2000
# S04
python -m research.sparse_solvers.industrial ct20stif --methods GPU-Graph --rtol 1e-12 --maxiter 25000 --repeat 1
# S05
python -m research.sparse_solvers.industrial audikw_1 --methods PARDISO-8 cuDSS GPU-J --maxiter 2000 --repeat 1
# S06
python -m research.sparse_solvers.industrial audikw_1 --methods GPU-J --maxiter 10000 --repeat 1
# S07
python -m research.sparse_solvers.industrial rail-79841 --methods Torch-J-8 GPU-J GPU-Graph PARDISO-8 cuDSS CPU-AMG --maxiter 5000
# S08
python -m research.sparse_solvers.industrial rail-317377 --reference PARDISO-8 --methods GPU-J GPU-Graph CPU-AMG PARDISO-8 cuDSS Torch-J-8 --maxiter 5000
# S09
python -m research.sparse_solvers.industrial rail-1265537 --reference PARDISO-8 --methods GPU-J CPU-AMG PARDISO-8 cuDSS --maxiter 12000
~~~

## 04　动态与多通道校核 D01–D04

- **D01 陀螺五点计时**。取 1800、2300、2384、2398.8、2600 Hz。用逐频复 SuperLU 核验 GMRES 复用静刚度分解。每轮按方法合计五个频点的 `total_ms`，再比较三轮中位数。初始分解计入第一点。
- **D02 机床首小时**。按发布方停机工况，步长 10 秒。每部件复用一次准备，逐步重算真残差，检查 69 个温升通道和全部接触热流相对 SuperLU 轨迹的最大绝对差。步末温升决定下一步施加的换热通量。
- **D03 钢轨全部通道**。分别解 $KX=B$，$K=S+M_\Gamma$，对每列重算相对残差，比较两解法的 $CX$。核对 $K\mathbf{1}\approx3484.8 B\mathbf{1}$ 及 $3484.8X\mathbf{1}\approx\mathbf{1}$。该比例来自输入归一化，不调整原始载荷。
- **D04 陀螺加密**。2250–2550 Hz 每 5 Hz 一点，另含 2384 和 2398.8 Hz。固定 `det1pUX` 对照幅相，检查全部 12 个通道的复向量差。使用复动刚度 $Z=(1+i\omega\,10^{-6})K-\omega^2M$，不能直接调用 PCG。

~~~bash
# D01
python -m research.sparse_solvers.gyro --methods SuperLU PARDISO-8 cuDSS
# D02
python -m research.sparse_solvers.max_stand --methods PARDISO-8 cuDSS GPU-Graph --steps 360
~~~

D03 和 D04 为独立精度校核。在项目根目录的 Python 环境执行，按资源条件分开运行。

~~~python
# D03
import numpy as np
from research.sparse_solvers.industrial import systems
from research.sparse_solvers.solvers import backend

for n in (79841, 317377, 1265537):
    case, = systems(f"rail-{n}", 7, "PARDISO-8")
    k, b, c = case.a, case.b, case.observer
    with backend(k, 7, "cuDSS") as (solve, _):
        x = solve(b)
    np.testing.assert_allclose(k @ np.ones(n), 3484.8 * b.sum(axis=1), atol=1e-16)
    for u in (case.reference, x):
        r = np.linalg.norm(k @ u - b, axis=0) / np.linalg.norm(b, axis=0)
        assert r.max() <= 1e-8
        assert np.max(abs(3484.8 * u.sum(axis=1) - 1)) <= 1e-7
    assert np.linalg.norm(c @ (x - case.reference)) <= 1e-7 * np.linalg.norm(c @ case.reference)
~~~

~~~python
# D04
from research.sparse_solvers.gyro import sweep
from research.sparse_solvers.industrial_data import suite

hz = sorted(set(range(2250, 2551, 5)) | {2384, 2398.8})
rows = list(sweep(suite("gyro"), ("cuDSS",), hz=hz))
assert len(rows) == 2 * len(hz)
assert all(r["passed"] and r["info"] == 0 and r["output_error"] <= 1e-6 for r in rows)
for r in rows:
    print(r["method"], r["hz"], r["det1pUX_amplitude"], r["det1pUX_deg"])
~~~

**D04 的迭代与直接法扩展**。安装 oneMKL 并设置 `MKL_RT`。以下命令把相同 63 点按两种顺序输入。顺序扫描和先解两端使用同一首频点。逐轮对 `total_ms` 求和再取正式轮中位数，按频率对齐误差和幅相。两端预先扩基可能提高中间点精度，但不保证发现区间内未采样的共振。

~~~python
import subprocess
import sys

hz = sorted(set(range(2250, 2551, 5)) | {2384, 2398.8})
for order, methods in [
    (hz, ["Fresh-8", "Reuse-8", "Shifted-8"]),
    ([hz[0], hz[-1], *hz[1:-1]], ["Reuse-8", "Shifted-8"]),
]:
    subprocess.run([
        sys.executable, "-m", "research.sparse_solvers.gyro",
        "--methods", *methods, "--hz", *map(str, order),
        "--maxiter", "16", "--repeat", "3",
    ], check=True)
~~~

按 `method, trial` 分组，确认每组包含 63 个不同频点。新版 `gyro.csv` 的 `passed` 还要求 `info` 为零，并在力残差合格后检查全场和检测向量的误差。两者共用 `--response-rtol`，默认 $10^{-7}$。旧计划只另查检测向量不超过 $10^{-6}$，比较前须按相同条件重算判定。单独标记残差达标而输出不合格的点。`Shifted-8` 或 `Static-*` 的 `steps` 之和应等于本轮最后的 `basis_size`。对一般阻尼或变化的载荷方向请改用逐频分解。[稀疏算法复核](../../sparse_solvers/README.md)另含钢轨 V 循环、软模态与弹簧反力试验。

## 05　验收与记录

- 默认使用 FP64。`passed` 要求各列真残差 $\|b-Ax\|_2/\|b\|_2$ 都达到相应容差，通常为 $10^{-8}$。新增的 `-V` 和 `-Checked` 还要求对角缩放残差达标，`Shifted-8` 另查移位系统收敛状态。继续核对能量误差、解误差和输出误差。制造解相对误差超过 $10^{-3}$ 时标记复查，工程阈值按目标量另定。PARDISO 同源对照不能证明独立精度。
- 计时包含准备、分解或预条件、求解与主机传输。第 0 轮只预热。完整静态计划应有 78 组配置、302 条含预热记录和 224 条正式记录。用算例、右端列数、参考方法、解法、容差、迭代上限和轮次查重与查缺。保留限步失败，单轮测量只做诊断，不做稳定排名。
- 每次工业命令的输出放在 `research/sparse_solvers/results/runs/` 下的独立目录。`run.json` 记录参数、版本与线程环境，完成时才写 `finished`。缺结束标记的批次单列。静态表为 `static.csv`，复频响为 `gyro.csv`，机床另有 `max_stand.csv` 和 `max_stand_reference.csv`。使用相同数值矩阵才可直接复用因子。
- 记录硬件、驱动、运行库、可用内存与散热状态。输入和输出均由 Git 忽略，公开复现依靠下载清单及上述方案。

## 06　千万级原生矩阵 T01–T04

[M³E Matrix Collection](https://www.dmsa.unipd.it/~janna/Matrices/) 的两组大文件单独按需获取，不包含在 `industrial all` 中。见[文件名、校验摘要与驱动](../../sparse_solvers/m3e.py)、[分块读取器](../../sparse_solvers/m3e_io.py)。摘要用于固定本方案使用的版本。访问与复用按来源网站条款执行。

| 输入 | 原始方程数 | COO 存储条目 | 物理背景 |
|---|---:|---:|---|
| [Utemp20m](https://www.dmsa.unipd.it/~janna/Matrices/Utemp20m.coo.bz2) | 20,113,744 | 242,765,052 | 非均质地层的温度扩散，标量场 |
| [guenda11m](https://www.dmsa.unipd.it/~janna/Matrices/guenda11m.tar.bz2) | 11,452,398 | 512,484,300 | 气藏地质力学，3,817,466 节点，22,665,896 个线性四面体，每节点三个方向 |

### T01　输入与内存

压缩文件合计约 7 GB，另需 CSR 缓存与临时空间。安装 `indexed_bzip2` 可选用 `--workers 4`，默认用标准库串行解压。仅读取指定 COO 流，核对维度、行列顺序、正对角、两三角系数和文件完整性，清除显式零后保存 CSR。第一次成功转换后，可从已校验的本机只读缓存复算。若哈希不符，请检查源文件和本机缓存，不应自行替换清单中的摘要。

~~~bash
python -m research.sparse_solvers.m3e Utemp20m --download
python -m research.sparse_solvers.m3e Utemp20m --prepare
python -m research.sparse_solvers.m3e guenda11m --download
python -m research.sparse_solvers.m3e guenda11m --prepare
~~~

为处理导出时的末位差异，导入要求 $\|A-A^T\|_F/\|A\|_F\leq 10^{-12}$ 且 $\max_{ij}|a_{ij}-a_{ji}|/\sqrt{a_{ii}a_{jj}}\leq 10^{-12}$。第一项限制总体缺陷，第二项防止大刚度掩盖局部错误。接近零的耦合项以两端对角刚度定标。输入保留原始数值。若两侧有轻微差异，PCG 的迭代算子采用 $(A+A^T)/2$，PARDISO 按上三角工作，验收始终重算原始 $b-Ax$。对称性和正对角并不证明正定性。

两例均取固定随机种子的标准正态参考解 $x_*$，由原始 CSR 构造 $b=Ax_*$，不使用未知的现场载荷。文件中的刚体候选向量也不能当作实际外力。记录维数和实际非零数，含独立对角行的系统请另报耦合方程规模。原矩阵默认 `--shift 0`。非零 `--shift` 产生 $A+\tau\,\mathrm{diag}(A)$，只用于条件敏感性对照。

### T02　相同步数预算和等精度对照

~~~bash
python -m research.sparse_solvers.m3e Utemp20m --methods CPU-Checked GPU-Checked --maxiter 64 --repeat 1
python -m research.sparse_solvers.m3e Utemp20m --methods CPU-V --trace --interval 8 --maxiter 250
python -m research.sparse_solvers.m3e Utemp20m --methods GPU-V --trace --interval 8 --maxiter 250 --pause 2
python -m research.sparse_solvers.m3e guenda11m --methods CPU-Checked --trace --interval 8 --maxiter 64
python -m research.sparse_solvers.m3e guenda11m --methods GPU-Checked --trace --interval 8 --maxiter 64 --pause 2
python -m research.sparse_solvers.m3e guenda11m --methods GPU-Nodal --trace --interval 8 --maxiter 64 --pause 2
# 继续检查原始刚度的收敛过程，重头计算
python -m research.sparse_solvers.m3e guenda11m --methods GPU-Nodal --trace --interval 8 --maxiter 1024 --pause 3
# 大型 V 循环需额外核对建层的内存余量。只使用默认标量候选，未注入实体刚体向量
python -m research.sparse_solvers.m3e guenda11m --methods GPU-V --trace --interval 4 --maxiter 64 --pause 3
# 单独的对角移位对照，不能作为原方程的收敛证据
python -m research.sparse_solvers.m3e guenda11m --methods GPU-Nodal --trace --interval 8 --maxiter 64 --pause 2 --shift 0.5
~~~

`-Checked` 为 Jacobi，`-Nodal` 为三方向节点块 Jacobi，`-V` 为对称多重网格。`--trace` 每隔指定步数采样递推残差，并在终点独立复算原方程。`--pause` 是为硬件散热预留的主动暂停秒数，计入 `solve_s` 和 `total_s`，并单列 `paused_s`。暂停示例不能保证持续负荷下的温度。先用短批次监测设备、内存与时钟，遇降频应中止并单列该批。延长暂停后应从头重算，不拼接两批记录。只有两种相对残差均小于等于 $10^{-8}$ 才通过，另列解误差和能量误差。达到限步仍未收敛时只解释当前工作量的误差。

### T03　符号分析和直接分解

~~~bash
python -m research.sparse_solvers.m3e Utemp20m --analyze 8
python -m research.sparse_solvers.m3e guenda11m --analyze 8
~~~

先按[分解预算](../../../docs/fem.md)复核 `symbolic.csv` 的 `peak_kb`、可用 RAM 及额外工作区。若估算已超过预算，停止于这里。若容量允许，在 Bash 里把 `BUDGET_KB` 设为可分配给求解器内部的 KB 数，再单独运行如下命令。符号分析的结果不能当作完成了数值分解。

~~~bash
python -m research.sparse_solvers.m3e Utemp20m --direct 8 --budget-kb "$BUDGET_KB"
~~~

### T04　同矩阵多次求解

~~~bash
python -m research.sparse_solvers.m3e Utemp20m --direct 8 --budget-kb "$BUDGET_KB" --loads 3
python -m research.sparse_solvers.m3e Utemp20m --trace --methods GPU-V --interval 8 --pause 2 --maxiter 250 --loads 3
~~~

三次请求的种子依次为 42、43、44，迭代从零起步。`direct.csv` 或 `diagnostic.csv` 每行是一列新载荷。首行含一次准备，直接法末行含释放。按行累加 `total_s`，不含生成和外部复核。该模式按单次诊断记录，无预热。全程复用同一组数值因子或层级，仅适用于矩阵数值不变的情况。改变频率、接触状态或切线刚度后应重新判断复用条件。
