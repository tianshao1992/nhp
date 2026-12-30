# 两种舍入误差如何改变稀疏平衡

[有限元接口](fem.md) · [主机复核](../nhp/fem/residual.py) · [Warp 乘法](../nhp/fem/warp_compensated.py) · [热环](../research/sparse_solvers/compensated.py) · [有理数对照](../tests/test_warp_compensated.py)

一圈导热很快的节点，只有一半能向外散热。即使各点温度看起来都是 1，极微弱的温差仍可能驱动与外加热流相当的热流。先把温度修正舍掉，再提高矩阵乘法的精度，已经无法找回这部分热流。类似的问题也发生在受微小外力的刚性结构中。先考察**给定解代回原方程**的准确性。

## 两个正定反例

按 $\rho=\|b-Ax\|_2/\|b\|_2$ 分别测试乘法和状态更新。取 $s=2^{-27}, k=2^{-35}, g=2^{-37}, t=2^{-56}$。第一组为

$$
A=\begin{pmatrix}1+s&-1\\-1&1-s+k\end{pmatrix},\quad
x=\begin{pmatrix}1-s\\1\end{pmatrix},\quad
b=\begin{pmatrix}-s^2\\k\end{pmatrix}.
$$

在双精度最近偶数舍入下，$(1+s)(1-s)$ 先舍成 1，随后减 1 得到 0。用一次融合乘加求出乘积余项即可找回 $-s^2$。第二组为

$$
A=\begin{pmatrix}1&-1\\-1&1+g\end{pmatrix},\quad
x=\begin{pmatrix}1\\1\end{pmatrix}+\begin{pmatrix}t\\0\end{pmatrix},\quad
b=\begin{pmatrix}t\\g-t\end{pmatrix}.
$$

这次问题出在 $1+t$ 先舍成了 1。两个矩阵的行列式分别为 $(1+s)k-s^2$ 和 $g$，均大于零。按存储值转成有理数并逐行求和，两个制造解都严格平衡。

| 问题 | 普通状态与普通逐项乘加 | 普通状态与补偿乘加 | 双分量状态与补偿乘加 |
|---|---:|---:|---:|
| 乘积相消 | 1.90735 × 10⁻⁶ | 0 | 0 |
| 温度修正丢失 | 2.69740 × 10⁻⁶ | 2.69740 × 10⁻⁶ | 0 |

普通列假定逐项舍入，编译器融合乘加会改变这一基线。表中的零只针对这些二进制可精确构造的输入。

## 周期热环的两列热流

编号从 0 开始，两相邻点间的热导取 1，偶数节点另以 $g$ 连接到零温热库。下标按 $N$ 取模，

$$
(Au)_i=2u_i-u_{i-1}-u_{i+1}+g_i u_i,\qquad
u^TAu=\sum_i(u_{i+1}-u_i)^2 + g\sum_{i\ \mathrm{even}}u_i^2.
$$

后式中非零常量场仍消耗能量，故稳态解唯一。令 $N$ 为 4 的倍数，初温皆为 1。第一列只给奇数节点加 $t$，第二列奇数节点交替加 $t$ 和 $-t$。每四点的热流分别按 $(g-2t,2t,g-2t,2t)$ 和 $(g,2t,g,-2t)$ 直接构造，避免从已舍入的温度反算载荷。取 1,048,576 个节点、3,145,728 个非零元，两条路径使用同一补偿乘法，只改变是否带入低位。

| 状态 | 同号 CPU | 同号 CUDA | 交替 CPU | 交替 CUDA |
|---|---:|---:|---:|---:|
| 舍掉低位 | 5.39482 × 10⁻⁶ | 5.39482 × 10⁻⁶ | 3.81470 × 10⁻⁶ | 3.81470 × 10⁻⁶ |
| 保留低位 | 0 | 0 | 0 | 0 |

![同号与交替温差下的原方程相对残差随修正幅度的变化](figures/compensated_csr.svg)

图中改用 4,096 点，每次从 1 重新开始。把 $t$ 乘以 1、2、3、4、6、7、8、9、10、12、14、15、16、18、20、22、24 后同步更新热流。1 的上、下邻点间距分别为 $16t$ 与 $8t$。舍入误差随步长起伏，在 $16t$ 两条曲线相交。CPU 与 CUDA 的 136 组读数均按列与独立主机残差核对。

## 保留低位并交叉核验

先用 TwoSum 分离更新和的舍入项，再把残量与已有低位一起加回，重新分成高低两部分。Warp 每个线程负责一行一列。对每个非零元算 $p=\mathrm{fl}(a x_h)$，尾部累加 $\mathrm{fma}(a,x_h,-p)$、$a x_l$ 和逐项求和的舍入项，最后再分离一次。仅乘积余项显式使用融合指令。独立主机路径用拆分乘积和 `math.fsum` 将载荷也纳入行和，避免先舍入矩阵作用再相减。

```python
import numpy as np
from nhp.fem import accurate_residual, compensated_add
from nhp.fem.warp_compensated import CompensatedCSR
from research.sparse_solvers.compensated import ring

a, base, step, b = ring(4096)
op = CompensatedCSR(a, device="cpu")
h, low = compensated_add(base, np.zeros_like(base), step)
y, tail = op.apply(h, low)
r = accurate_residual(a, h, b, low=low)
np.testing.assert_array_equal((b - y) - tail, r)
assert not r.any()
```

在装有 Warp 的环境中运行，CUDA 一行需要可用显卡。

```bash
python -m unittest discover -s tests -p test_warp_compensated.py
python -m research.sparse_solvers.compensated --size 1048576 --device cpu
python -m research.sparse_solvers.compensated --size 1048576 --device cuda:0
```

## 适用范围和成本

- `CompensatedCSR` 持有实双精度 CSR 的独立快照，维数和非零元数须能用有符号 32 位索引表示。矩阵变化后需重建。状态可为双精度实数或复数向量、列块。复数的实部、虚部分开计算，主机残差接口只接受实数，复数载荷也应拆开复核。
- 高低位必须一起传给下一步。只留高位时，把相同的高位代入更精确的求和器仍然会得到第二个反例中的误差。对于一般载荷，验收使用独立的原式残差，不能假定两次普通减法都精确。
- 需要正常指数范围、无溢出和小的低位。尾项本身仍会舍入，严重相消时还需另用更高精度复核。准确的代回残差不足以证明病态方程的解误差很小。
- 双分量使状态和输出的存储翻倍。矩阵可留在所选设备，使用主机接口时每次调用都传入主机状态并取回两部分结果，逐非零元增加了补偿操作。下节单独拆分这些成本。现有 PCG、直接分解和默认残差判断保持原路径。

## 多次稀疏乘法如何留在设备上

如果下一步仍在同一设备上使用结果，可预分配四个二维 Warp 数组。下例用热环的两列载荷检查目标值。将 `cpu` 改为 `cuda:0` 可在对应设备上运行。

```python
import numpy as np
import warp as wp
from nhp.fem.warp_compensated import CompensatedCSR
from research.sparse_solvers.compensated import ring

a, base, step, b = ring(4096)
op = CompensatedCSR(a, device="cpu")
x = wp.array(base, dtype=wp.float64, device=op.device)
low = wp.array(step, dtype=wp.float64, device=op.device)
out = wp.empty_like(x)
tail = wp.empty_like(x)
op.apply_device(x, low, out, tail)
wp.synchronize_device(op.device)
np.testing.assert_array_equal(out.numpy(), b)
np.testing.assert_array_equal(tail.numpy(), 0.0)
```

给定形状为 m × n 的稀疏矩阵，两个输入形状均为 n × k，两个输出形状均为 m × k，列数 k 至少为 1。所有缓冲区须在算子的同一设备上，使用连续的二维 float64 布局。单列也应保留第二个维度。复数自行将实部和虚部按相邻两列存放。输出区间不可相互重叠，也不可覆盖任何输入或矩阵系数。全零矩阵会把两部分输出都清零。

此接口覆盖调用方提供的输出，返回 `None`。为避免同步，不扫描数值。调用方保证数据有限，负责在验收时复核两部分输出。在 CUDA 上使用当前流。完成前保持数组及算子存活，同一流上的下一次运算可以直接使用结果。换流或交给主机前须安排同步。原来的 `apply` 仍然提供主机验证和独立的 NumPy 返回值。

### 往返成本与设备内调用

仍用上面的周期热环，在 Core Ultra 9 290HX Plus 和 RTX 5090 Laptop 上测试 Warp 1.20.1。矩阵只建一次。每尺寸和每设备先预热各路径 2 次，再用固定随机种子 187 交错运行各 11 次。每次前后同步，用主机时钟计时。主机数值库设为单线程。每次都在计时外核对高位等于制造载荷、低位为零。共 234 次包含预热的结果符合。下表单位为毫秒，括号为 25% 至 75% 分位。

| 节点 | 设备 | 普通主机接口 | 预分配且往返 | 已有设备数据 |
|---:|---|---:|---:|---:|
| 4,096 | CPU | 0.244 (0.231–0.251) | 0.193 (0.187–0.201) | 0.139 (0.135–0.151) |
| 4,096 | CUDA | 0.524 (0.475–0.564) | 0.419 (0.401–0.438) | 0.065 (0.063–0.073) |
| 65,536 | CPU | 4.94 (4.62–5.15) | 3.66 (3.39–3.72) | 2.50 (2.05–2.55) |
| 65,536 | CUDA | 2.98 (2.58–3.15) | 2.28 (2.18–2.46) | 0.177 (0.164–0.187) |
| 1,048,576 | CPU | 77.42 (73.92–80.56) | 53.10 (49.01–64.89) | 42.35 (40.05–46.71) |
| 1,048,576 | CUDA | 40.75 (37.76–47.49) | 29.82 (23.23–31.73) | 0.547 (0.510–0.557) |

第一列调用 `op.apply(base, step)`，包含输入与输出有限性检查。第二列先用 `assign` 更新两输入，再执行设备接口并对两个输出取 `.numpy().copy()`。第三列只计 `apply_device` 和完成同步，输入已经就位。后两列均省略主机有限性扫描。三列的边界不同，不能将差值全部归给传输。以 4,096 节点为例，CUDA 的设备内运算最快，但使用普通主机接口的 CPU 总耗时较低。复用四个缓冲区会占用常驻空间，百万节点两列约为 64 MiB，另计 CSR 和运行库。该组测试只计一次矩阵作用，不能据此估算端到端求解加速。

回归命令为 `python -m unittest tests.test_warp_csr_buffers tests.test_warp_compensated`，包括非默认 CUDA 流、矩形矩阵、空矩阵、局部重叠与非连续切片。
