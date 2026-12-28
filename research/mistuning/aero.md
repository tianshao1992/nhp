# Rotor 67 的气动复刚度如何接入失谐叶盘

TD-45 的两个压力来源对应不同物理量。**EO2 给出外部激励，16 份 ND 文件给出振动诱发的气动反馈。** 前者进入方程右端，后者经模态投影成为左端复刚度。若把两者直接相加，气动力就失去了对振动幅值的依赖。

基于 [ANSYS 2025 R1 第 45 章](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_tec/tecmistuning.html) 的官方输入，先单独核验第一阶悬臂叶片的气动系数。默认方案与[图 45.21](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_tec/tecmistuningresults.html) 的 22 个复数读图值相差 **4.22%**。虚部同号，−6 节径的实部符号不同。本页没有运行 MAPDL 或 CFX，未据图调整模态、缩放和插值参数。

## 复算入口

[官方输入和使用范围](../full_annulus/td45.md) · [压力映射](pressure.md) · [实现](aero.py) · [测试](../../tests/test_aero.py)

在仓库根目录运行。单叶有限元需要 scikit-fem，默认用 SciPy。`--solver pardiso` 可选。只有 `--reference` 需要 Pillow 和联网，它在内存中读取厂商图，校验原图 SHA-256，不保存图片。默认从 `research/full_annulus/results/td45/td-45.zip` 只读原包，也可用 `--file` 指定路径。离线单测只在原包和 scikit-fem 均可用时重算单叶。

```bash
python -m research.mistuning.aero
python -m research.mistuning.aero --reference
python -m research.mistuning.aero --reference --softening
python -m research.mistuning.aero --reference --shared --order 9
python -m unittest discover -s tests -p test_aero.py -v
```

## 1　单叶参考模态和缩放

原包 `cyc_pre_mis_resp_analysis.dat` 的气动步骤先单独求悬臂叶片，固定 189 个叶根节点，施加绕全局 Z 轴的离心预载。叶片含 1140 个二十节点六面体，8139 个节点，约束后 23850 个自由度。此步骤与后续带热载和几何非线性的整盘静平衡分开。

取 $E=220$ GPa、$\nu=0.3$、$\rho=7840$ kg/m³，$\Omega=1680$ rad/s，$P=\mathrm{diag}(1,1,0)$ 逐节点施加。以线性静力解计算初应力刚度 $K_G$，在固定界面自由坐标上解

$$
K u_0 = \Omega^2 M P x,\qquad
K_b = K + K_G(u_0) - \chi\Omega^2 M P,\qquad
K_{b,ff}\phi_f = \lambda M_{ff}\phi_f.
$$

默认 $\chi=0$，对应单叶脚本在扰动模态阶段把角速度设为零的近似解释。`--softening` 取 $\chi=1$，保留随位移变化的离心载荷切线。两组共用同一静态载荷。两者都未计陀螺、热应力和大变形。NHP 的弹性和几何刚度用 $2^3$ 积分点、一致质量用 $3^3$ 个点，输入中的显式满积分设置可能被 `ETCONTROL,SET` 覆盖。见[整盘工作点的单元规则对照](rotor_steady.md)。单独修改整盘的积分与绑定时，悬臂叶片气动反馈仍使用此处的默认模型。

零填根部自由度后，令 $\phi^T M\phi=1$，选节点 74 的全局 $U_Z>0$ 固定模态符号。脚本提取两个单叶模态，但 16 份诱导压力均标记为第 1 模态激振、第 1 模态受力，仅能构造对应的自耦合。导出时的 CFD 振型文件未随包提供，不能逐节点确认它和本地模态的符号或缩放一致。原包给定的换算因子 $s=5.44/0.0005=10880$ 在两组中保持不变。独立测得的模态峰值只用于检查。

| 单叶近似 | 第一频率 Hz | 质量归一模态最大节点范数 | 模态相对残差 | 相对图 45.21 的复数差 |
|---|---:|---:|---:|---:|
| 仅初应力 | 593.7073 | 5.5822 | $1.80\times10^{-9}$ | 4.22% |
| 初应力及旋转软化 | 548.0768 | 5.4799 | $2.03\times10^{-9}$ | 4.60% |

以上为单线程 PARDISO，静态自由坐标相对残差 $6.88\times10^{-11}$。两种频率都是固定界面单叶结果，不能拿来匹配整盘的 522.70 Hz。CFD 诱导压力标注的 534.649597 Hz 是流动计算的激振频率，也不能单独作为单叶振型校验依据。

## 2　压力到复刚度的符号

[气动耦合指南 第 4.3.1.2–3](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_cycsym/cycsym_aero_coupling.html) 规定了 CFX 实虚部、左右端和模态缩放的约定。采用 $e^{i\omega t}$，令第 $d$ 个节径文件的存储值为 $p_d=p_R+i p_I$。以外法向 $\boldsymbol n$ 定义压力节点力和模态虚功

$$
f(p_d)=-\int_{\Gamma}N^T\boldsymbol n\,p_d\,dS,\qquad
W_d=\phi^T f(p_d),\qquad A_d=i s W_d .
$$

CFX 的实部对应负虚部，虚部对应实部，即先乘 $-i$。再把右端力移到左端，得到上式的 $+i$。$A_d$ 的单位是 $\mathrm{s}^{-2}$，虚部已经是复动刚度中的耗散项，不应再乘 $i\omega$。同时翻转压力与模态符号会保持 $A_d$ 不变。只翻转模态将使耗散方向反转。

16 组压力都对应相同的 23585 个初始坐标。默认采用叶面 Q8、$3\times3$ 积分和四近邻距离平方反比插值。对 $d=0,\pm1,\pm2,\pm3,\pm4,\pm6,\pm8,\pm10,-11$ 分别求 $A_d$。按原脚本在实部和虚部上独立线性补齐 $\pm5,\pm7,\pm9$。官方 [MAP](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_cmd/Hlp_C_MAP.html) 使用面插值、源区域外目标点置零。NHP 没有厂商映射后的节点力，不声称两者相同。

## 3　独立对照与失败模式

读图限定在发布版 540×371 像素图像。横轴从 −11 到 +10，三角形为刚度，方块为耗散项。纵向约 28.5 像素代表 $4\times10^4$。每个标记取中心附近的暗像素纵坐标均值。相对差为 $\|A-A_{\mathrm{fig}}\|_2/\|A_{\mathrm{fig}}\|_2$。若所有实、虚分量各有不超过 2 像素的定位偏差，合成扰动上界约为参考范数的 2.20%。这是读图敏感性假设，不代表厂商给出的误差范围。

- 默认方案在 16 个原始节径上相差 4.27%，补出的 6 个节径相差 4.11%。后六点沿用相同的插值规则，不能算独立流动计算。
- 固定同一组输入，只反转节径顺序时差值为 24.97%，只共轭系数为 174.91%，漏掉压力的相位旋转为 141.57%，只反转模态为 197.38%。这几项用来识别实现错误，不能据此调整物理参数。
- 单独看 −6 节径的实部，原图约为 $-9.1\times10^3$，默认约为 $+0.78\times10^3$。改用区分叶片两侧的 `--shared` 后，仍以 $3\times3$ 积分，得到 $-16.55\times10^3$，整组差值却升至 6.93%。改为 $9\times9$ 时分别为 $-16.22\times10^3$ 和 6.69%。接近零的刚度分量对跨面插值敏感，整体差值小不能保证局部符号正确。
- 各节径只提供一个频率、一个模态对。不能用该表推断频率导数、其他模态间的气动耦合、颤振边界或稳定区间。若振型方向、模态质量或压力相位未知，应先停在系数核验步骤。

## 4　投影到整盘时保留根部运动

参照 [Mechanical APDL Theory Reference 14–274 至 14–279 和 14–297](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_thry/thy_tool14.html#thy_aero_coupling)。设 $u_f$、$u_r$ 为叶片内部和叶根位移，$\Psi_c=-K_{b,ff}^{-1}K_{b,fr}$ 为约束模态。需要的坐标为

$$
w=\frac{K_b\phi}{\lambda},\qquad
q=w^T u=\phi_f^T M_{ff}(u_f-\Psi_c u_r).
$$

先用未删除接口行的单叶刚度构造 $w$，再按扇区补零。这样保留了根部反力项，不需要显式存储全部约束模态。单测验证 $w^T\phi=1$，纯约束模态的 $q=0$。直接对整片位移做质量投影会把部分叶根运动算入弹性振动。

NHP 用 $e^{-i n\theta_j}$ 展开，而厂商正节径按 $e^{+i d\theta_j}$ 排列。取 $d=(-n)\bmod22$。若 $\Psi_n$ 含完整扇区位移基，$b_n=w^T\Psi_n$，则加入该空间阶次的块为 $A_d b_n^H b_n$。对于正交归一的周向变换，无需再乘除 22。

```python
import numpy as np
from research.mistuning import aero

a = aero.study()
print(a.frequency, a.coordinate @ a.mode)
def aero_block(n, psi):
    b = a.coordinate @ psi
    return a.coefficients[(-n) % 22] * np.outer(b.conj(), b)
```

这是单模态参与因子的近似。若整盘与单叶使用不同预应力状态，还需核对约束模态和参与因子的一致性。整盘耦合后的峰值应分别在同载荷、同频带、同阻尼条件下对照调谐与失谐，有无气动反馈也要分开控制。

## 5　只做一次压力映射

若逐份计算节点力，需执行 16 次近邻检索和 16 次有限元组装。将虚位移插值到各积分点，再用压力插值的转置累加到 CFX 点，可构造一个实权重向量 $h$，批量计算 $[W_d]=h^T[p_d]$。权重依赖网格、法向、插值和模态，任一变化都需重算。

在 Core Ultra 9 290HX Plus，Python 3.11、NumPy 2.4.6、SciPy 1.17.1 下，限制 OpenMP、MKL 和 OpenBLAS 各一线程，预热一次后重复五次。两组都含几何检索，逐份路径还包含原节点力函数的合力与力矩检查。计时不含数据读取、模态求解和后续扫频。

| 同一默认压力投影 | 中位耗时 | 五次范围 |
|---|---:|---:|
| 逐份组装节点力，再投影 | 630.3 ms | 619.7–638.8 ms |
| 权重一次组装，16 列相乘 | 32.4 ms | 26.7–33.1 ms |

两组复虚功的相对二范数差为 $2.0\times10^{-15}$。约 19 倍的提速只适用于这项压力投影。若还需要各节点载荷，须保留节点力计算。接续前一段代码可复核。

```python
from timeit import repeat
from zipfile import ZipFile
from research.full_annulus import td45
from research.mistuning import rotor67

x, _, _, _, panels, _, _, _ = rotor67.inputs()
with ZipFile(td45.DEFAULT) as z:
    xyz, p = aero._pressures(z)

def direct():
    return np.array([
        a.mode @ rotor67.pressure(x, panels, np.c_[xyz, v.real, v.imag])[0] for v in p.T
    ])

def batch():
    return aero.work_weights(x, panels, a.mode, xyz) @ p

original, fast = direct(), batch()
print(np.linalg.norm(original-fast)/np.linalg.norm(original))
for fn in (direct, batch):
    print(fn.__name__, repeat(fn, number=1, repeat=5))
```
