# Rotor 67 的峰值到底在哪一片叶上？

[ANSYS 2025 R1，TD-45 第 45.8 节](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_tec/tecmistuningresults.html) 给出了两种不同的量。图 45.27 的第 10 叶是**失谐且有气动反馈时，整个频带内响应最大**的叶片。若固定在 522.76 Hz，图 45.28 中最高的是第 2 和第 5 叶，两柱只差一个像素。用这张柱图的最大值代替扫频峰值，会低估约 29%。

这是一组厂商有限元算例的读图基准。没有运行 MAPDL、CFX，也没有原始响应表或实验测量。以下幅值仅给出核对量级所需的摘要。图像和逐叶数据在复算时从发布页读取，不随仓库分发。

[算例输入](../full_annulus/td45.md) · [外部压力](pressure.md) · [气动反馈](aero.md) · [读图程序](rotor_reference.py) · [离线测试](../../tests/test_rotor_reference.py)

## 工况和频点

取每个扇区叶尖节点 74 的全局 Z 向复位移 $U_{ij}$，单位 m。行号 $i$ 是频点，列号 $j$ 是原始扇区顺序。比较位移幅值 $|U_{ij}|$，不能代入实部、三向位移模长或相邻叶片的相对位移。两组都含 EO2 外部压力，只有失谐组加入运动诱导的气动反馈。

| 工况 | 原始 50 个求解点 | 全带上包络峰值 | 522.76 Hz 单帧柱图 |
|---|---|---|---|
| 调谐，无反馈 | 514.26 至 538.76 Hz，每步 0.5 Hz | 图 45.19 约 94.8 µm，522.76 Hz | 图 45.20 第 18 点，22 叶均约 95.1 µm |
| 失谐，有反馈 | 504.76 至 553.76 Hz，每步 1 Hz | 图 45.27 约 80.0 µm，517.76 Hz，第 10 叶 | 图 45.28 第 19 点，第 2、5 叶约 56.7、56.5 µm |

核对原包的调谐与失谐循环对称输入，并按 [HARFRQ 的线性步进定义](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_cmd/Hlp_C_HARFRQ.html) 取 $f_i=f_b+i(f_e-f_b)/50,\ i=1,\dots,50$。两组起始边界分别为 513.76 和 503.76 Hz，均不进入求解点。数组下标从零开始，所以单帧下标分别是 17 和 18。把左端点也纳入 50 点会使整个网格错位。

两个频带、气动反馈以及叶片刚度分布同时改变，不能据表中峰值之差判定失谐本身是否减振。应另做同频带、同压力、同损耗下的调谐与失谐对照，分别开关反馈。

## 从图到可检验的量

调谐与失谐的曲线交叠程度不同。失谐多条曲线颜色重复，交叉处难以可靠追踪每片叶。选择两个互补指标

$$
E_i=\max_j |U_{ij}|,\qquad B_j=|U_{i_*j}|,\qquad f_{i_*}=522.76\ \mathrm{Hz}.
$$

- **扫频上包络**。用颜色通道极差排除灰度网格和文字。每列取最上段连续彩色线条的中心，再按原始频点线性插值。只从图 45.27 的文字标签取全带最大扇区。调谐图上柱高一致，程序不为它指定唯一最大扇区。
- **逐叶柱高**。每柱取中间几列的首个彩色像素，中位数向上修正一像素的深色描边。首柱左侧被坐标轴截断，仅读右半。图 45.28 的底线和顶线为 15 和 65 µm，若像素行号向下增大，幅值为 $15+50(361-y)/(361-79)$ µm。若把底线当成零，整列读数的相对二范数差为 24.7%。
- **同频交叉检查**。522.76 Hz 时曲线上包络与柱图最大值应相等。调谐图落差约 0.36 µm，失谐图约 0.71 µm，反映线宽、交点和轴定位的影响。仅看频带峰值无法发现扇区编号整体偏移。离线测试将叶序循环移动一格，扫频上包络不变，逐叶误差显著增大。

## 误差有多大

分别对上下两个指标计算 $\|x-x_{\mathrm{fig}}\|_2/\|x_{\mathrm{fig}}\|_2$。程序返回 `envelope_l2` 和 `blades_l2`。全频峰值与单帧最大值另按 $\max(x)/\max(x_{\mathrm{fig}})-1$ 计算有符号差，返回 `peak_error` 和 `frame_error`。例如 +0.1 代表高估 10%。所有量都在原网格、原叶序下计算，没有重排、拟合频移或调整幅值。

在同一图上只改变横轴定位，平移 −2、−1、+1、+2 像素，图外位置取最近端点。下表列出四次扰动相对默认读法的最大变化。它是读图敏感性检查，不是数值求解误差界或置信区间。

| 上包络 | 峰值可能落点 Hz | 50 点相对二范数差 | 最大局部差 µm |
|---|---|---:|---:|
| 调谐 | 522.26 或 522.76 | 3.39% | 3.51 |
| 失谐，有反馈 | 517.76 或 518.76 | 3.32% | 3.16 |

仅移动一个像素就可能改变峰值所在的频点。图 45.28 单柱的两像素约为 0.35 µm，高于第 2、5 叶之间的约 0.18 µm。应同时检查前几片叶、整体误差和幅值量级。若加密扫频，先在原始 50 点报告对照，再单列加密后的峰位，不用截图判断亚赫兹精度。方程残差、模态截断与网格收敛也需独立检验。

## 复算

仅联网读图需要 Pillow。程序校验四张原图的 SHA-256、尺寸和可辨识性，源图变动时停止。离线单测使用合成像素和复位移。

```bash
python -m research.mistuning.rotor_reference
python -m unittest discover -s tests -p test_rotor_reference.py -v
```

复查横轴定位影响，或将本地求解结果传给 `compare`。`frequency` 不联网，返回单位为 Hz 的原始采样点。`tip` 应是按此网格求得的 `(50, 22)` 复位移，单位 m，每列对应一片叶。

```python
import numpy as np
from research.mistuning import rotor_reference as rr

for mistuned in (False, True):
    raster = rr._image(27 if mistuned else 21)
    hz = rr.frequency(mistuned)
    baseline = rr._envelope(raster, mistuned)
    for shift in (-2, -1, 1, 2):
        values = rr._envelope(raster, mistuned, shift)
        diff = values - baseline
        print(shift, hz[values.argmax()],
              np.linalg.norm(diff) / np.linalg.norm(baseline), 1e6 * abs(diff).max())

def compare_tips(mistuned, hz, tip):
    ref = rr.read(mistuned)
    return rr.compare(ref, hz, tip)
```
