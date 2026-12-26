# 大型稀疏求解器怎样选？

目标是为有限元降阶和谐波平衡建立可复核的线性求解基准。比较一次建模成本、批量回代、迭代次数以及解的物理准确性。这里只向 CG 和 PCG 提供实对称正定矩阵。穿越固有频率后的不定系统和有阻尼的复数系统另见[动刚度分类](../../docs/rotor_fem.md)。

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

## 怎样读数

实对称正定系统 $Ax=b$ 使用正定的 $M$ 近似 $A$。PCG 对应的谱为 $S=M^{-1/2}AM^{-1/2}$。令 $\kappa=\lambda_{\max}(S)/\lambda_{\min}(S)$，有经典上界

$$
\frac{\|e_j\|_A}{\|e_0\|_A}\le 2\left(\frac{\sqrt\kappa-1}{\sqrt\kappa+1}\right)^j .
$$

上界没有利用特征值聚簇和载荷投影。`CPU-J` 采用 $M=\operatorname{diag}(A)$，可用 `CPU-CG` 检查预条件器的作用。`CPU-AMG` 使用 PyAMG 的平滑聚合与对称 V 循环，未为弹性配置刚体近零空间。[多线程基线](threaded.py)使用 PyTorch CSR。`GPU-J` 使用 CuPy CG。[GPU-Graph](graph.py)将一步 PCG 及自定义行核捕获为 CUDA Graph，仍每步读回残差标量。两个 GPU 版本的差值包括稀疏核和归约实现的影响。

[计时与误差](solvers.py)从主机 CSR 和主机载荷开始。`setup_ms` 包含预条件器或分解，`solve_ms` 包含求解和结果回传，`total_ms` 还覆盖上下文退出。库的内存池和 Python 对象可在计时外释放。网格、装配、参照解和验收不计入。每个算例先预热一轮，之后轮换顺序，取三轮整次耗时的中位数，不相加各阶段的中位数。

- `passed` 只表示各列重新计算的 $\|b-Ax\|_2/\|b\|_2$ 均达标。`steps` 是各列步数之和，`capped` 是触及步数上限的列数。失败记录保留。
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