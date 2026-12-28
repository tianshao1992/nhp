# 变速穿越共振时，应变峰和同步激振差多少？

[原始数据说明](https://docs.bladesight.com/tutorials/datasets/diamond_et_al_2024_vary_ramp_rates_45/) · [扫速与包络](../research/mistuning/diamond.py) · [叶尖定时](../research/mistuning/diamond_timing.py) · [独立积分和错叶测试](../tests/test_diamond.py)

五叶整体叶盘受 45° 压缩空气激励，约 0 到 1450 rpm 再降回。30 秒档 EO7 升速时，在应变包络最高处，激振频率的中位数是 126.60 Hz，应变瞬时频率的中位数是 125.28 Hz。降速时两者为 123.00 和 124.48 Hz。**看到这样的峰位差，先检查有限扫速。** 线性振动的衰减时间也能使响应滞后。

## 哪些量来自传感器？

- Diamond, D.H. (2024), *Dataset – Diamond et al 2024 ramp rates at 45 degrees*, University of Pretoria, Sasol Laboratory，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。半径 164 mm，静止第一阶约 125 Hz。本文从公开记录计算包络、频率和误差，未标定应变片电压与叶尖位移的比例。
- OROS 每转脉冲时刻 $t_n$ 给出中点转频 $1/(t_{n+1}-t_n)$。在 800–1350 rpm，复核每转 80 个编码器脉冲。两路各按整转取平均，转频最大差 0.00606 Hz。编码器与每转基准脉冲位置有偏置，升降速会造成小差。
- 同时钟的应变片电压按原行序 $t_i=i/25600$ 秒。先用多相低通抽取到 800 Hz，再乘 $2\exp(-2\pi i f_c t)$，用标准差 35 ms 的高斯窗平滑，得到复包络 $z$，$f_c=125$ Hz。激振频率 $f_d=m f_{\mathrm{shaft}}$，$m=6,7,8$。只取 $|f_d-f_c|<5.8$ Hz 内跨度大于 11 Hz 的完整穿越。以最大 $|z|$ 的采样时刻 $t_*$ 读取两个频率。

$$
f_{\mathrm{sg}}(t_*)=f_c+
\frac{\arg[z(t_*+\Delta t)\overline{z(t_*-\Delta t)}]}{4\pi\Delta t},
\qquad \Delta t=1/800\ \mathrm{s}.
$$

十档各有四次升速和四次降速，100 秒档各有六次。三个阶次共 252 段。每段 $(f_d-f_{\mathrm{sg}})\,\dot f_d>0$。把窗宽改成 25 或 50 ms 后，符号仍相同。这个带限相位估计不等于无激励时的固有频率。

## 改一个假设，保留相同的观测处理

在每次穿越内对转速拟合直线，得到有符号的 $\alpha=df_d/dt$。在近共振的单极点近似下，用激振相位作为参考，相对复幅满足

$$
\dot a+[\gamma+2\pi i(f_d-f_0)]a=1,\qquad
a(f_d)=\int_0^\infty
  \exp\left[-(\gamma+2\pi i(f_d-f_0))u+i\pi\alpha u^2\right]du .
$$

$\gamma>0$ 是自由振动的幅值衰减率，单位为每秒。单位右端的尺度在归一化时消去。冻结频响令 $\dot a=0$，相当于只在积分里置 $\alpha=0$。瞬态计算保留二次相位，用 $p=\sqrt{-i\pi\alpha}$、$b=\gamma+2\pi i(f_d-f_0)$ 计算 $\sqrt{\pi}\,\mathrm{erfcx}(b/(2p))/(2p)$。测试用独立时间积分核对正负扫速和零速极限。

两种方法都保留观测窗内的扫频相位，使用同一个高斯滤波器。对每个 EO 分别拟合 $f_0,\gamma$。训练频率轴为 120–130 Hz，每 0.1 Hz 一个点。每段的观测和预测包络各除以自己的二范数，再拼接做最小二乘。预测在 119.5–130.5 Hz 每 0.02 Hz 采样，以三点抛物线细化最大值，复幅相位差给出应变频率。

```python
from research.mistuning.diamond import fit, predict

# rows 中仅含一个阶次 / One engine order and two disjoint sets of speeds.
train = [r for r in rows if r.seconds % 20 == 0]
test = [r for r in rows if r.seconds % 20 != 0]
pole = fit(train, transient=True, sigma=0.035)
drive_hz, strain_hz = predict(test, pole, transient=True, sigma=0.035)
```

## 同一批扫速留出对照

拟合使用 40、60、80、100、120 秒档。留出 30、50、70、90、110 秒档，每阶次 40 段。测试使用这些档的实测转速斜率，未用留出应变拟合极点。先浏览过记录，属于回顾性留出。同一台架的多次穿越可能相关，不能当作 120 台独立转子。下表误差均为留出段平均绝对误差，单位 Hz。

| EO | 瞬态 $f_0$ / Hz | 瞬态 $\gamma$ / s⁻¹ | 峰处激振频率，冻结 → 瞬态 | 峰处应变频率，冻结 → 瞬态 |
|---|---:|---:|---:|---:|
| 6 | 123.730 | 3.113 | 0.741 → 0.148 | 0.675 → 0.148 |
| 7 | 124.911 | 1.977 | 1.025 → 0.117 | 0.620 → 0.110 |
| 8 | 124.738 | 2.389 | 1.087 → 0.172 | 0.797 → 0.154 |
| 合计 | — | — | 0.951 → 0.146 | 0.698 → 0.137 |

25、35、50 ms 窗下，瞬态峰位平均误差分别是 0.148、0.146、0.154 Hz。35 ms 时最差一段是 110 秒档 EO6 升速，实测峰处激振频率 123.707 Hz，预测 124.331 Hz，相差 0.624 Hz。不能把单阶等效极点随 EO 变化直接解释为材料特性。模型未计入多模态拍振、气流随转速变化、接触切换或强非线性，也没有预测绝对振幅。

## 叶尖探头有没有跟错叶？

使用 Kraken 的 0.1 V 上升沿。将两套每转时刻按最近时刻配准，要求分析带内差小于 1 ms 且配对连续。各档用偶数序号脉冲估计固定偏移，用奇数序号核对，最大差为 114.4 μs。首探头的第一片叶位约 56°，其余每隔 72°。第二探头再加 20.1°，所以第 5 片会跨过每转基准。按连续转角配对，±4° 内缺失或重复的叶位剔除，不顺移后续叶号。

在每次穿越上分别计算叶位角偏差与同一时刻窄带应变的相关系数。两探头各有 252 个有效相关系数。第 5 片的中位数分别为 −0.820、−0.836，另四片的中位数在 0.006 到 0.511 之间。结果与作者标注的应变片叶位相符。符号取决于电桥和角度方向，不能据此换算位移。两通道还共享转速变化，相关性不能证明接触机理。

## 复算

```bash
python -m pip install duckdb==1.4.4
mkdir -p research/mistuning/results
curl -fL https://bladesight-datasets.s3.amazonaws.com/diamond_et_al/2024_ramp_rates_45_deg.db -o research/mistuning/results/ramp.db
python -m research.mistuning.diamond research/mistuning/results/ramp.db --sigma 0.035
python -m research.mistuning.diamond_timing research/mistuning/results/ramp.db
python -m unittest tests.test_diamond
```

将数据库放在仓库外或 `research/mistuning/results/`，运行命令时替换路径。文件为 300,953,600 字节。脚本只读打开前校验本次下载得到的 SHA-256，`332ca316b607f85ff9880ce00a2b73b5225181e6ef736b5acc5a6e7c5d9544bf`。发布方未提供此摘要。下载时间和完整实测信号不属于单元测试。
