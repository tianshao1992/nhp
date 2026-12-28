# 八叶盘上，哪两种失谐会一起触发分离？

[实体与接头求解](contact.py) · [原有事件积分整环](../../papers/mistuning.py) · [回归与故意用错模型的反例](../../tests/test_mistuned_contact.py) · [调谐结构的互易加速](../../docs/mistuning_transfer.md)

**把原来的预压数值沿周向挪一个接头，就能从全周期接触变为部分分离。** 在 2700 Hz、名义预压 0.10 N 时，单独引入叶身刚度差异，或单独引入接头预压差异，八个接头都保持闭合。两组差异同时存在且相对位置合适时，第 5 接头约有 5.05% 的周期处于分离状态。此时轴向响应最大的却是第 8 叶。判断是否有接头张开，需要看法向相对位移。

本例是公开网格上的数值实验。几何来自 [NDCSI4-2018 case 1](https://github.com/jenovencio/NDCSI4-2018/tree/cfa8da853e86cf47ac55d5d4d34b5b9080eb1c02/cases/case_1)，材料散差、预压和激励由本研究设定。原始网格没有逐叶弹性模量测量，也没有给出下述分离时长作为试验基准。

## 只改叶身，保留盘体与叶冠

[原模型](../../docs/disk_contact.md)每扇区 572 个节点、303 个 H8，整环在固支及盘切面约束后共 12,480 个独立位移。原输入只有一个实体集，以下分区按单元重心到转轴的半径人为定义。

| 重心半径 | 单元数 / 扇区 | 本例材料 |
|---|---:|---|
| 20 至 25 mm | 81 | 盘体，保持基准 |
| 25 至 45 mm | 60 | 狭长叶身，第 $j$ 叶取 $E_j=210(1+\delta_j)$ GPa |
| 45 至 50 mm | 162 | 叶冠，保持基准 |

固定密度 7860 kg/m³ 和泊松比 0.3。基准扇区刚度为 $K$，只组装叶身 60 个单元得到 $K_b$。设 $M$ 为一致质量，沿用原有 Rayleigh 系数，

$$
K_j=K+\delta_j K_b,\qquad C_j=\alpha M+\beta K_j .
$$

因此只改了叶身的弹性模量，比例阻尼中的刚度项也随之变化。这里是静止结构，未引入旋转、初应力、陀螺项或气动反馈。图表和文字中的叶片与接头编号从 1 开始，接头 $j$ 跨叶片 $j$ 和 $j+1$，第 8 个接头接回第 1 叶。

- 叶身弹性模量变化百分数按顺序取 `[0, -2, 1, 2, -1, -1.5, 1.5, 0]`。
- 预压方向 $d$ 为 `[1, -0.4, 0.6, -1, 0.2, -0.8, 0.5, -0.1]`。移动 $r$ 格后，$p_j=\bar p(1+0.1d_{j-r})$，下标按 8 循环。
- 激励在两侧叶冠面各按面积分配局部力 $(0.2,0,0.5)$ N，逐叶乘复数 $a_j$。默认 EO4 即 $a_j=(-1)^{j-1}$。各叶可以分别指定幅值和相位。轴向观测为各叶自身两侧面积平均位移的均值。

## 结构失谐后怎样求解

只改变接头预压时，开口叶冠的线性结构仍然周期。改变叶身模量后，不同空间阶次发生耦合。这里直接装配物理整环，使所有节径都参与，再在接头坐标中迭代。每个时间谐波保留全部有限元自由度。

令 $x_h$ 为独立位移，局部扇区位移为 $u_{j,h}=T_0x_{j,h}+T_1x_{j+1,h}$，所有扇区堆叠得到 $u_h=T x_h$。以 $e^{i h\omega t}$ 和复系数 $c_h-i s_h$ 表示实 Fourier 级数。$\omega_h=2\pi h f$，

$$
Z_h=T^T\,\mathrm{diag}_j(K_j+i\omega_h C_j-\omega_h^2 M)\,T.
$$

每叶输入端口依次为轴向相对力、法向压缩力和外载分布，输出依次为轴向滑移、法向压缩和本叶轴向观测。用 $B$ 表示这 24 个单位输入的转置，用 $P$ 表示测量。每阶只分解一次 $Z_h$，同时解出 24 列，

$$
Z_h U_h=B^T,\qquad G_h=10^6 P U_h .
$$

$U_h$ 使用 m/N，$G_h$ 使用 µm/N。读取其前两个输出后，沿用 `Ring.solve` 的非线性方程 $q-q_0+G_cF(q,p)=0$。每个接头有一个轴向 Jenkins 滑块，$k_t=0.10$ N/µm，$k_n=0.22$ N/µm，$\mu=0.3$。

$$
N_j^*(\theta)=p_j+k_n q_{n,j}(\theta),\quad
N_j=\max(N_j^*,0),\quad |F_{t,j}|\leq \mu N_j .
$$

法向残差使用 $N_j-p_j$，静预压已作为基准。分离期间实际压力为零，表格中的负号属于未截断试算法向力 $N^*$。由零点分段累积开口时间，用 $dN^*/d\theta=0$ 的根检查最低值。预压灵敏度仍通过同一非线性切线解八列右端。材料或频率变化时更新 $U_h$，只改预压、逐叶驱动或相对排列时可复用。改变谐波阶数必须重新求解接头状态。

## 一个很小的接头残差，也可能得到错误结论

在 2700 Hz、$\bar p=0.10$ N、移动一格、$H=5$ 的工况，故意把调谐柔度及其回代矩阵用到材料失谐结构上。这个反例在 `test_tuned_transfer_hides_a_large_physical_residual` 中复算。

| 核对项 | 错用调谐柔度 | 重算材料失谐柔度 |
|---|---:|---:|
| 接头残差 | $3.71\times10^{-11}$ µm，满足原判据 | 小于 $10^{-9}$ µm |
| 对实际材料的整环相对残差 | 33.64 | $7.03\times10^{-10}$ |
| 最大轴向幅值 | 45.04197 µm | 51.39138 µm |
| 分离时间 | 0 | 第 5 接头占 5.05459% |

完整核验先用 $U_h$ 回代全部节点，重新从相邻叶冠面的实际位移恢复滑移和压缩。随后通过 PyTorch 事件力路径重算接触力，把作用与反作用施加到相邻扇区的两个面。各扇区独立形成惯性、阻尼和弹性内力，按周期约束装配到自由坐标，检验所有保留谐波上的平衡。该复核绕开了凝聚柔度的残差表达，仍共用有限元网格、材料假设和接触定律。

$$
e_R=\frac{\big(\sum_h\|r_h\|_2^2\big)^{1/2}}
{\big(\sum_h\|f_{\mathrm{ext},h}-f_{\mathrm{contact},h}\|_2^2\big)^{1/2}},
\qquad
r_h=Z_h x_h-f_{\mathrm{ext},h}+f_{\mathrm{contact},h}.
$$

同时核对周期输入功、Rayleigh 耗散和摩擦耗散。以 N 和 µm 计算，切向损失单位为 µJ，

$$
W_j=\pi\sum_{h=1}^H h(F_{c,jh} q_{s,jh}-F_{s,jh}q_{c,jh}).
$$

本次主脚本输出 48 组，最大 $e_R$ 约 $1.03\times10^{-9}$，周期功最大相对差约 $6.3\times10^{-13}$。在 $\delta=0$ 时，整环柔度和原有全部八个行波独立求解的相对差分别为 $3.16\times10^{-10}$ 和 $9.31\times10^{-12}$。在上述分离工况沿 $d$ 方向将各预压正负扰动 $10^{-5}$ N 再求解，幅值方向导数对中心差分的最大差为 $2.67\times10^{-8}$ µm/N。

## 先做四组对照，再改变排列

以下是原序排列、$H=5$ 的最大逐叶轴向基频幅值，单位 µm。括号内为控制叶片。并列差值小于 $10^{-7}$ µm 时报告并列。表中是在两个固定频率上的响应，未作共振峰搜索。

| 频率 | 名义预压 | 无散差 | 仅预压 | 仅叶身刚度 | 二者共存 | 最大交互项 | 共存时 H3→H5 最大逐叶变化 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2700 Hz | 0.50 N | 31.91806（全部） | 32.63254（5） | 36.17621（8） | 35.88295（8） | 0.33724 | 0.00418 |
| 2700 Hz | 0.05 N | 45.97069（全部） | 45.99948（5） | 52.58366（8） | 52.57930（8） | 0.01544 | 0.0000843 |
| 2800 Hz | 0.50 N | 4.42330（全部） | 4.45807（1） | 5.24315（4） | 5.22807（4） | 0.00515 | 0.000638 |
| 2800 Hz | 0.05 N | 4.01009（全部） | 4.01072（1） | 4.80134（4） | 4.80102（4） | 0.000199 | 0.0000436 |

交互项按同一叶片逐项计算 $\max_j|A_{11,j}-A_{10,j}-A_{01,j}+A_{00,j}|$，不能把四列最大值直接相减。0.50 N 时各接头全程闭合，仍有摩擦耗能。0.05 N 时上述共存工况的最大分离占比分别为 35.44% 和 38.16%。

固定 2700 Hz、$\bar p=0.10$ N。只引入叶身刚度变化时，最小 $N^*$ 为 8.881 mN。只引入预压离散并移动一格时为 1.726 mN。二者同时存在时，八种循环排列中只有两种分离。

| 预压偏移 | 最小 $N^*$，H5 | 分离接头 | H3 | H5 | H7 | H9 | H5 最大位移 |
|---|---:|---|---:|---:|---:|---:|---:|
| 0 | +2.568 mN | 无 | — | 0 | — | — | 51.27954 µm |
| 1 | −1.146 mN | 5 | 5.05633% | 5.05459% | 5.05327% | 5.05311% | 51.39138 µm |
| 3 | +1.894 mN | 无 | — | 0 | — | — | 51.47376 µm |
| 5 | −0.106 mN | 1 | 1.54777% | 1.54757% | 1.54734% | 1.54727% | 51.27249 µm |

偏移 3 的幅值最高，但接头全闭合。偏移 5 仅有很小的开口裕量，模型误差或装配变动仍可能改变其判断。这里的移位检查没有涵盖 $8!$ 种任意重排。谐波增阶与能量平衡检查也没有证明周期解唯一、稳定或局部接触面无微滑。

## 运行与计时

从仓库根目录执行。第二行在缓存缺失时获取固定版本的公开网格。测试本身不下载输入。

~~~bash
python -m pip install -e ".[fem]"
python -c "from papers.geometry import sector; sector(download=True)"
python -m unittest tests.test_mistuned_contact tests.test_shroud_mistuning tests.test_shroud_worst -v
python -m research.mistuning.contact
~~~

一个逐叶复激励例子如下。输入相位和幅值都随叶片变化，作用在各叶本地坐标中。

~~~python
import numpy as np
from research.mistuning.contact import Structure, SCATTER, DIRECTION

model = Structure(SCATTER).condense(2700, 5)
p = 0.10 * (1 + 0.10 * np.roll(DIRECTION, 1))
drive = (1 + 0.03 * DIRECTION) * np.exp(1j * (np.arange(8) * np.pi/2 + 0.15 * DIRECTION))
result = model.solve(p, drive)
print(result.state.amplitude, result.separation, result.relative_residual)
~~~

在 2700 Hz、H5、EO4、$\bar p=0.10$ N、偏移一格的同一工况，只改变 SuperLU 列排序。`MMD_ATA` 根据 $A^TA$ 的图选取最小度排序，不显式求解正规方程。结构矩阵和全部 24 列右端保持相同。

| 单线程耗时，秒 | COLAMD 基线 | MMD_ATA 默认 | 中位耗时之比 |
|---|---:|---:|---:|
| 生成柔度和回代矩阵 | 2.691（2.632–2.762） | 1.175（1.168–1.202） | 2.29 倍 |
| 含接头求解和全阶核验 | 3.002（2.950–3.099） | 1.486（1.462–1.512） | 2.02 倍 |

环境为 Intel Core Ultra 9 290HX Plus、Python 3.11、NumPy 2.4.6、SciPy 1.17.1。每种路径预热一次后交替运行 7 对，报告中位数及最小至最大值，排除网格读取和初次实体装配。两种排序的柔度相对差 $3.58\times10^{-10}$，最大逐叶幅值差 $1.44\times10^{-8}$ µm，分离比例最大差 $1.12\times10^{-10}$。这组排序结果与网格编号和稀疏结构有关。复算前将 OpenMP、MKL 和 OpenBLAS 线程数设为 1。

~~~python
from time import perf_counter
import numpy as np
from research.mistuning.contact import Structure, SCATTER, DIRECTION
m = Structure(SCATTER)
p = 0.1*(1 + 0.1*np.roll(DIRECTION,1))
timings = {"COLAMD": [],"MMD_ATA": []}
for i in range(8):
    output={}
    for ordering in (list(timings) if i%2 else reversed(timings)):
        t=perf_counter()
        a=m.condense(2700,5,ordering=ordering)
        t1=perf_counter()
        u=a.solve(p)
        t2=perf_counter()
        if i:
            timings[ordering].append([t1-t,t2-t])
        output[ordering]=(a.kernel,u)
    (g,old),(h,new)=output.values()
    print(i,np.linalg.norm(g-h)/np.linalg.norm(g),max(abs(old.state.amplitude-new.state.amplitude)),max(abs(old.separation-new.separation)),old.relative_residual,new.relative_residual)
for k,t in timings.items():
    print(k,np.percentile(t,[0,50,100],axis=0))
~~~
