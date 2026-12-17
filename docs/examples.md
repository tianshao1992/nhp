# Demo 教学算例与结果目录

[首页](../README.md) · [论文逐篇复算](../examples/) · [计算实验](notebooks/README.md) · [算法](algorithms.md) · [结果快照](../demo/results/reference/README.md)

[三个进阶算例](showcase.md)附模型图、公式与可运行的 Notebook。按顺序阅读 [01 摩擦分离与四参数追峰](../demo/01_contact_peaks.ipynb)、[02 三自由度高刚度限位](../demo/02_stiff_stops.ipynb)和 [03 灵敏度与稳定边界](../demo/03_contact_stability.ipynb)。新计算写入本机 `demo/results/`。原有的[转子碰摩](../demo/rub_peaks.py)和[立方振子折点](../demo/branch_stability.py)仍可单独运行。

首次使用可先运行 [两自由度工作流](../demo/workflow.py)（`python -m demo.workflow --derivatives analytic`），同时查看原始支、参数组合与局部共振峰。微分的精度与耗时另见[标准算例](derivatives.md)。

在项目根目录运行 `python -m demo.1_cubic_2d --derivatives analytic`。把最后一个模块名换成表中的任意入口。以下 15 个算例均有 `--derivatives ad|analytic`、`--no-show`、`--profile`。$H$ 是最高谐波阶数，$N_t$ 是每周期采样数。`event` 的求解力系数来自连续积分，时程图仍采用相位采样。

| 入口 | $H$ / $N_t$ | 内容与默认设置 |
| --- | --- | --- |
| [1_cubic_1d](../demo/1_cubic_1d.py) | 7 / 2048 | 10 档立方刚度，MAT 含位移时程 |
| [1_cubic_1d_](../demo/1_cubic_1d_.py) | 7 / 1024 | 独立的收敛诊断算例，两点割线定向 |
| [1_cubic_2d](../demo/1_cubic_2d.py) | 7 / 1024 | 软化立方耦合，两自由度响应与迭代次数 |
| [1_cubic_3d](../demo/1_cubic_3d.py) | 4 / 1024 | 历史文件名保留，实际使用双侧间隙 `DoubleGap` |
| [1_cubic_r](../demo/1_cubic_r.py) | 3 / 512 | 从线性解延拓基频驻点，纵轴画全波形采样峰值 |
| [1_gap_1d](../demo/1_gap_1d.py) | 4 / 1024 | $10^1$ 至 $10^8$ 八档，默认 `event`，可选 `aft` |
| [1_gap_1d_r](../demo/1_gap_1d_r.py) | 3 / 512 | 单侧间隙峰值到 $2\times10^6$，固定 `event` |
| [1_gap_3d](../demo/1_gap_3d.py) | 2 / 512 | 与 `1_cubic_3d` 共用[三自由度模型](../nhp/models/three_dof.py)，降低截断阶数与采样数 |
| [1_friction_1d](../demo/1_friction_1d.py) | 4 / 1024 | 规定法向载荷，幅值 400、800、3200 |
| [1_friction_1d_p](../demo/1_friction_1d_p.py) | 3 / 512 | 定频扫预载，保留原工况顺序 1、2.5、2、2.5 Hz |
| [1_friction_1d_r](../demo/1_friction_1d_r.py) | 2 / 512 | 恒预载寻峰及局部最优预载，默认 `event` |
| [1_friction_2d](../demo/1_friction_2d.py) | 6 / 512 | 法向运动耦合，8 档切向刚度 |
| [1_blade_lumped](../demo/1_blade_lumped.py) | 4 / 512 | 4 个扇区，16 个自由度，8 档预载 |
| [1_rub_2d](../demo/1_rub_2d.py) | 6 / 4096 | 同步不平衡载荷，正向扫至 $1.5\sqrt{K/M}$ |
| [1_rub_40d](../demo/1_rub_40d.py) | 5 / 1024 | 固定激励位置，移动六组碰摩自由度。读取仓库根目录 `matlab.mat` |

四个 `1_friction_*` 入口均可选 `--integration aft|event`，除寻峰外默认 `aft`。其余未标记的力元使用采样。

## 输出放在哪里

[Experiment.parse_demo](../nhp/tools/Experiment.py) 以脚本路径定位结果。默认写入 `demo/results/<脚本名>/<ad或analytic>/`。提供 `--integration` 选项的脚本还按方法分层。例如下列命令分别生成 `demo/results/1_gap_1d/analytic/event/` 和 `demo/results/1_friction_2d/ad/aft/`。

```powershell
python -m demo.1_gap_1d --derivatives analytic --integration event --no-show
python -m demo.1_friction_2d --derivatives ad --integration aft --no-show
```

两个寻峰入口 `1_gap_1d_r` 和 `1_friction_1d_r` 默认输出 `peaks.csv`、`frequency_response.csv` 和 `resonance.png`。`--no-show` 只关闭窗口。需要快速单独计算峰值轨迹时传 `--peaks-only`。

相同参数目录再次运行会更新同名输出。需要保留不同批次时，可用 `--output demo/results/<自定目录>` 指定最终路径。[参考结果](../demo/results/reference/) 与新运行的数据分开。每次运行产生的日志、完整时程和机器相关的批处理报告默认留在本地。论文复算在 `examples/<年份与关键词>/results/` 单独存放。

## 对比解析微分与自动微分

另有独立的 [7 个工况对照](../demo/compare_derivatives.py)。运行 `python -m demo.compare_derivatives --no-show`，在 `demo/results/compare_derivatives/` 同时输出两种后端的同点导数、中心差分检查和 Newton 完整耗时。[查看精度与速度](derivatives.md)

## 比较和归档

[批处理器](../nhp/tools/Benchmark.py) 默认遍历 15 个编号算例，给每个后端单独建目录。省略 `--output` 时按执行时间新建 `demo/results/backend_comparison_<时间戳>/`。批次中 `<脚本名>/<后端>/results/` 存放原始算例输出，求解日志和对比图另存。可以通过 `--demo 1_friction_1d_p 1_rub_2d` 只选一部分。

```powershell
python -m nhp.tools.Benchmark --output demo/results/run_01 --jobs 2
python -m demo.1_rub_2d --no-show
python -m demo.1_rub_40d --model matlab.mat --no-show
```

`1_rub_40d` 和批处理器默认都读取仓库根目录的 `matlab.mat`。这是 MATLAB v7.3 文件，`Model` 组必须含 `M0, C0, C1, K0, K1, K2` 六个 $40\times40$ 矩阵。在项目根目录运行时，`1_rub_2d` 写入 `demo/results/1_rub_2d/<ad或analytic>/result_rub.svg`，`1_rub_40d` 写入 `demo/results/1_rub_40d/<ad或analytic>/` 下的 `mat_(10, 11).mat` 至 `mat_(20, 21).mat`、`result_rubs.svg` 和 `loops.svg`。批处理把同一批文件放在 `<脚本名>/<后端>/results/`。缺少 `matlab.mat` 时，40 自由度计算标为 `blocked`。已有非 `blocked` 记录会复用；补上该文件后，`blocked` 记录按当前 `--model` 重试。修改算法后请指定新输出目录。

报告中 `solves.csv` 的 `coefficient_row` 指向 `coefficients.npz` 的 `X` 行。`accepted` 包括初始 Newton 点、试探频率和峰值校正等求解调用，因此通常比曲线点数多。`stages.csv` 的父阶段包含子阶段，不可逐行相加。并行时墙钟时间会受系统负载影响。`curve_comparison.csv` 只在同一横坐标网格上给出逐点误差，弧长曲线允许频率折返。
