# 数值计算入门 / Tutorials

四本 Notebook 相互独立，可在 [算例导航](../README.md) 中找到对应的完整脚本。这里使用小规模教学参数，角频率以 rad/s 表示。

| 教程 | 自己可以检查的结果 |
| --- | --- |
| [01 · 立方振子](01_cubic.ipynb) | $H=5$ 时基频幅值约为 0.324104。固定同一工作点，比较手推与自动微分的 Jacobian。 |
| [02 · 大刚度间隙](02_stiff_gap.ipynb) | 64 点均匀采样漏掉窄脉冲，事件积分给出均力 1.629744。再从 $10$ 扫到 $10^8$，检查 29 个平衡解的接触占比和残差。 |
| [03 · 摩擦与分离](03_friction.ipynb) | 三种法向载荷的分离占比分别为 0%、23.01%、37.76%。从力系数计算滞回功并核对能量平衡。 |
| [04 · 两自由度频响与追峰](04_response_peaks.ipynb) | 在三条频响上叠加峰值轨迹。刚度由 2 增至 4 时，峰频提高约 0.04974 rad/s，基频幅值下降约 0.84%。 |

## 运行并阅读

在仓库根目录执行。最后一行演示只重跑两本。

```powershell
python -m pip install -e ".[notebooks]"
python -m demo.tutorials
python -m demo.tutorials 02 04
```

从 `demo/results/tutorials/index.html` 进入本地网页。每本都保存带结果的 `.ipynb`、内嵌图片的 `.html` 和独立 `.png`。代码、图和公式均可离线阅读。网页优先调用系统 Pandoc，缺少时使用安装依赖自带的版本。源文件不写入结果。也可在 VS Code 或 Jupyter 中选择同一 Python 环境逐格运行。

## 下一步练习

- 固定第 02 课的位移波形，改变采样点数或相位偏移，观察漏检与过估。参阅[积分误差实验](../../docs/notebooks/01_gap_integration.ipynb)。
- 用第 03 课的系数检查滑移方向和摩擦功，再看[分段积分与切线](../../docs/notebooks/05_friction_events.ipynb)。
- 改变第 04 课的弧长步长，比较扫频最大值和校正峰频。遇到导数不连续的峰，参阅[非光滑共振](../../docs/notebooks/06_nonsmooth_resonance.ipynb)。
