# 教学算例的运行、导出与比较

[算例导航](../demo/README.md) · [基础算例 01–14](../demo/basics/README.md) · [数值方法实验](methods/README.md) · [逐篇复算](../papers/README.md) · [参考结果](../demo/results/reference/README.md)

## 同一个 Notebook，两种运行方式

在仓库根目录安装 `python -m pip install -e ".[demo,notebooks]"`。以 [05 · 单侧间隙扫频](../demo/basics/05_gap_1d.ipynb) 为例，第一条命令运行整本 Notebook，第二条命令只导出两档刚度的结果。

~~~bash
python -m demo.basics 05
python -m demo.basics.run 05 --stiffness 1e4 1e8 --derivatives analytic --profile --no-show
~~~

- **阅读推导和图**　`python -m demo.basics` 默认用解析微分，接受多个两位编号。省略编号时运行全部 14 本。打开 `demo/results/basics/index.html` 查看本机图册。
- **导出数据和图片**　`python -m demo.basics.run` 每次接收一个两位编号，默认用自动微分。可传 `--derivatives ad` 或 `--derivatives analytic` 指定后端。`--profile` 打印各阶段耗时，`--no-show` 关闭交互窗口并保留文件输出。具体参数见 `python -m demo.basics.run 05 --help`，将 05 替换为所需编号即可。

### 间隙和摩擦的专用选项

- [05 扫刚度](../demo/basics/05_gap_1d.ipynb)支持 `--stiffness` 列表和 `--harmonics`。默认用 `event` 连续积分求力系数，也可以用 `--integration aft` 改成相位采样。两种方法的时程图都使用离散相位。
- [06 追踪间隙峰值](../demo/basics/06_gap_peaks.ipynb)固定用事件积分，`--max-stiffness` 控制刚度终点。[11 追踪摩擦峰值](../demo/basics/11_friction_peaks.ipynb)支持 `--max-preload` 和 `--harmonics`。二者默认写出 `peaks.csv`、`frequency_response.csv` 和 `resonance.png`，加 `--peaks-only` 可跳过峰两侧的扫频。
- 09–12 均支持 `--integration aft` 和 `--integration event`。11 默认用事件积分，09、10、12 默认用相位采样。

## 输出放在哪里

单例导出沿用历史算例名作为目录名，以便与此前的计算对照。默认路径为 `demo/results/<算例名>/<后端>/`，支持 `--integration` 的算例还会按积分方式分目录。上面的 05 示例写入 `demo/results/1_gap_1d/analytic/event/`，包含 `frequency_response.csv` 和 `sweep_status.csv`。下方第一条命令写入 `demo/results/1_friction_2d/ad/aft/`，第二条用 `--output` 直接指定最终目录。

~~~bash
python -m demo.basics.run 12 --derivatives ad --integration aft --no-show
python -m demo.basics.run 13 --output demo/results/rotor_check --no-show
~~~

同一目录再次运行会更新同名输出。需要保留不同批次时，请分别指定目录。论文复算在 `papers/<年份与关键词>/results/` 单独存放。

## 比较解析微分和自动微分

若只关心微分精度与耗时，可运行 `python -m demo.compare_derivatives --no-show`。这组[标准算例](../demo/compare_derivatives.py)在 `demo/results/compare_derivatives/` 保存七个工况的同点导数、中心差分检查和 Newton 求解耗时。[查看对照结果](derivatives.md)

若要比较整段延拓，请使用[批处理器](../nhp/tools/Benchmark.py)。以下命令只对照 10 和 13。`--demo` 也接受历史算例名，例如 `--demo 1_friction_1d_p 1_rub_2d`。省略 `--demo` 会依次安排全部 14 个算例。

~~~bash
python -m nhp.tools.Benchmark --demo 10 13 --jobs 2 --output demo/results/run_01
~~~

省略 `--output` 时按时间新建 `demo/results/backend_comparison_<时间戳>/`。批次内的 `<历史算例名>/<后端>/results/` 存放算例输出。批处理器会复用已有的 `summary.json`，修改算法后请指定新目录。

- `solves.csv` 的 `coefficient_row` 指向 `coefficients.npz` 中 `X` 的对应行。`accepted` 包括初始 Newton 点、试探频率和峰值校正等调用，通常多于绘图点数。
- `stages.csv` 的父阶段包含子阶段，不能逐行相加。并行时墙钟时间会受系统负载影响。
- `curve_comparison.csv` 只在相同横坐标网格上给出逐点误差。频率允许折返，比较曲线时应保留延拓顺序。

## 进阶接触算例

[进阶算例导读](showcase.md)附模型图、公式和 Notebook。运行 `python -m demo.contact_peaks --jobs 4 --no-show` 可在固定的 5.3–12.4 rad/s 频窗内复算主图，四条参数切片共 97 个独立工况。`python -m demo.contact_boundary --no-show` 另求折点合并和分离次数变化的临界值。若要加宽频窗，可按[低频双分离专题](contact_wide.md)运行 `python -m demo.contact_wide --jobs 4 --refine --no-show`。
