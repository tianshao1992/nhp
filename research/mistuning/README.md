# 失谐、转速与控制叶片

**建议先看 [22 叶风扇的失谐频响与全阶核查](../../docs/blade_mistuning.md)。** 做结构失谐时，先量化各叶片的差别，再问差别能否通过轮盘耦合放大响应。下列输入分别覆盖不同问题，不能混作同一台机器的标定数据。

| 试件和资料 | 可独立复核 | 未验证的部分 |
|---|---|---|
| [13 叶船用涡轮增压器](wheel.md) | 逐叶七阶频率、原始手锤冲击和测量方法差异 | 邻叶经配重隔离，未实测自由整环的耦合 |
| [径流涡轮，100 次冲击](radial.md) | 同一片叶的导纳、复速度谱留出预测 | 不提供逐叶偏差 |
| [末级汽轮机，80 个测量叶位](steam.md) | 两次降速试验的空间谱、应变与频率、表图一致性 | 缺原始量纲和矩阵，遮挡点不插补 |
| [900 mm 汽轮机末级叶片](campbell.md) | 单叶和五叶拉筋组的五个 Campbell 临界转速 | 公开有限元表格复算，未取得原始网格 |
| [13 扇区航空燃机离心叶轮](impeller.md) | 两套独立网格的体积、接缝、压力、13 个测点与 [T10 单元质量](t10.md) | 绑定叶冠，厂商提供的参考解不含滑移 |
| [20 叶钛合金整体叶盘](blisk20.md) | 919,440 自由度，静止和 10,000 rpm 的 code_aster 整盘特征频率 | 参数化调谐模型，无制造失谐实测 |
| [22 叶 Rotor 67](../full_annulus/td45.md) | 真实网格、给定逐叶刚度偏差和 EO2 复压力，直接检验降阶误差 | 厂商输入，非运行试验。先做静止绑定结构 |
| [8 叶开口叶冠](../../docs/mistuning_transfer.md) | 同一非线性周期解上的预压离散、灵敏度和求解时间 | 各叶片结构矩阵相同，接头做面积平均 |

## 从实测频率到试算

在根目录安装 `python -m pip install -e ".[fem]"`。复制命令前请先按各来源说明核实使用条件。数据只保留在本机，各脚本的测试不会发起下载。

~~~bash
python -m research.mistuning.wheel --download
python -m research.mistuning.compare wheel
~~~

对七个频带分别取 13 个单位模态质量。$L$ 是环上最近邻差分的正半定拉普拉斯矩阵。对相同频带，两套输入都用自动锤的同一个平均频率 $\bar f$、同一 EO2 单位载荷和损耗因子 0.01。

$$
K=\operatorname{diag}[(2\pi f_j)^2]+0.01(2\pi\bar f)^2 L.
$$

耦合系数和损耗是假设。每个频带在 $0.89\bar f$ 至 $1.11\bar f$ 内等距扫 2,201 点。以 $f_j=\bar f$ 的调谐峰为基准，第一阶两套输入都在第 6 片达到 1.256 倍。第三阶则由第 1 片换成第 5 片。第六阶的自动锤和手锤分别指向第 1 和第 11 片，但手锤原始信号只重现了该阶 13 片中的 2 片。模型对这组差异敏感，不能据此指定运行实机的危险叶片。

## 22 叶静止结构

按 [TD-45 输入说明](../full_annulus/td45.md)把官方原包放在 `research/full_annulus/results/td45/td-45.zip`。固定结构参数取 $E=220$ GPa、$\nu=0.3$、$\rho=7840$ kg/m³。叶根绑定，监测 BLADETIP 的全局 Z 位移。计算前限定 BLAS 和 OpenMP 线程数。下列大模型实测采用 oneMKL PARDISO，需按[求解器说明](../sparse_solvers/README.md)配置。也可选择 `--solver scipy`，稀疏直接分解的耗时和峰值内存需另测。

~~~bash
python -m research.mistuning.compare rotor67 --solver pardiso --all-bases
python -m research.mistuning.verify --solver pardiso
python -m unittest discover -s tests -p test_wave_mistuning.py -v
~~~

第一条比较四种试空间，给出逐叶峰值和同精度计时。第二条用原始结构方程重算九个频点，并保留关掉动态校正的边界试验。`--dense` 增加三个窗口的整盘复核，预计需数小时。静态逆会同时保留十二份稀疏分解。请先用默认小批次核实内存。输出逐行追加在本地 `results/stationary.jsonl`，包含频率、迭代历史、是否通过和整盘各叶尖复位移。只对相同源文件、数据和配置续算，超限样本保留，修改配置时用 `--output` 换文件。避免多个进程同时写同一文件。

- [数据到扇区](rotor67.py)处理叶根非匹配面、叶面压力和周期边界。
- [选基与升阶](reduction.py)生成每一空间阶次的质量正交基。[通用矩阵投影](../../nhp/fem/mistuning.py)组装所有失谐耦合并批量扫频。
- [物理坐标复核](full.py)在所有独立自由度上恢复平衡。[实验入口](compare.py)与[验证入口](verify.py)保留了同工况对照。
