# `laplacian2d` 测试说明

本文说明 `laplacian2d` benchmark 的测试意义、数学形式和结果指标含义。它面向想读懂第一阶段 benchmark 闭环的新贡献者，也可作为后续解释测试结果时的参考。

## 测试意义

`laplacian2d` 是本项目第一阶段的模板 benchmark。它用一个小型、稳定、可验证的二维 stencil 计算，建立从输入生成、reference implementation、数值验证、重复计时到 CSV 结果记录的完整流程。

选择它作为第一个测试有几个原因：

- **代表常见科学计算访问模式**：CFD、LBM、热传导、Poisson 方程和许多后处理算法都会频繁访问某个网格点及其邻居。`laplacian2d` 用最小形式覆盖了这种邻域访问模式。
- **便于隔离语言和实现差异**：数学公式很短，边界条件固定，因此更容易确认性能差异主要来自语言、编译器、运行时、数组库、循环结构和内存访问方式，而不是来自算法差异。
- **适合比较 Python 实现层次**：同一个 kernel 可以分别写成 `pure_python_loop`、`numpy_vectorized` 和 `numba_jit`，用来观察解释器循环、向量化数组表达和 JIT 编译循环之间的差异。
- **适合接入原生语言实现**：C++、Fortran 和 Rust 都可以用同样的一维 row-major 数组表达相同计算，从而验证跨语言结果一致性。
- **能暴露基础工程问题**：它虽然小，但已经包含输入生成、边界处理、数组布局、双缓冲、多步迭代、warm-up、计时边界和结果字段设计等 benchmark 必需问题。

这个测试不用于证明某种语言在所有 CFD 场景中更快，也不实现完整 CFD、LBM 或 FW-H 求解器。合理的结论只能限定在当前 kernel、数据规模、精度、布局、编译器、运行时和硬件环境内。

## 数学形式

连续形式的二维 Laplacian 通常写作：

$$
\nabla^2 u =
\frac{\partial^2 u}{\partial x^2}
+ \frac{\partial^2 u}{\partial y^2}
$$

`laplacian2d` 使用规则二维网格上的 5 点离散 stencil。输入数组记为 `in`，输出数组记为 `out`，数组 shape 固定为 `(ny, nx)`，其中 `j` 是 y 方向索引，`i` 是 x 方向索引。

内部点的计算公式为：

$$
\mathrm{out}_{j,i}
= \mathrm{in}_{j,i-1}
+ \mathrm{in}_{j,i+1}
+ \mathrm{in}_{j-1,i}
+ \mathrm{in}_{j+1,i}
- 4.0\,\mathrm{in}_{j,i}
$$

计算范围为：

$$
1 \le j < n_y - 1,
\qquad
1 \le i < n_x - 1
$$

因此每一步实际更新的内部网格点数量为：

$$
(n_x - 2)(n_y - 2)
$$

这个 benchmark 没有显式乘以 `1 / dx²` 或 `1 / dy²`。可以把它理解为使用归一化网格间距后的离散 Laplacian，或者把尺度因子合并到结果解释之外。这样做不会影响不同语言实现之间的公平比较，因为所有实现都使用同一公式。

## 边界条件

每一步计算后，输出数组边界固定为 `0.0`：

$$
\begin{aligned}
\mathrm{out}_{0,i} &= 0.0, \\
\mathrm{out}_{n_y-1,i} &= 0.0, \\
\mathrm{out}_{j,0} &= 0.0, \\
\mathrm{out}_{j,n_x-1} &= 0.0.
\end{aligned}
$$

边界点不参与 stencil 更新。这样可以避免 ghost cell、周期边界或复杂物理边界带来的额外差异，让第一阶段聚焦于核心内部网格计算。

## 多步迭代

`num_steps` 表示连续执行 Laplacian 更新的步数。第 1 步使用确定性输入数组作为 `in`，产生 `out`；下一步再把上一轮输出作为新的输入。

实现时通常使用两个数组做双缓冲：

$$
\mathrm{current} \rightarrow \mathrm{next},
\qquad
\mathrm{next} \rightarrow \mathrm{current}
$$

双缓冲的意义是避免在同一步中读写同一个数组导致数据依赖被改变。所有语言实现都必须保持相同的迭代次数和交换规则。

## 输入生成

输入数组使用确定性公式生成，目的是让所有语言在相同 `nx`、`ny` 下得到可复现的初始场：

$$
\begin{aligned}
x &= \frac{i}{n_x - 1}, \\
y &= \frac{j}{n_y - 1}, \\
u_{j,i}
&= 1.0 + 0.25x - 0.5y + 0.125xy \\
&\quad + 0.01\left((i \bmod 17) - 8\right)
- 0.02\left((j \bmod 19) - 9\right).
\end{aligned}
$$

该公式只依赖基础浮点运算和整数取模，便于 Python、C++、Fortran 和 Rust 复现。它不是特定物理问题的初始条件，而是为验证和 benchmark 准备的稳定输入。

## 数据布局

Python 侧使用 C-contiguous NumPy 数组，逻辑 shape 为：

```text
(ny, nx)
```

C++、Fortran 和 Rust 原生实现使用 row-major 一维数组保存相同逻辑布局，二维坐标到一维索引的映射为：

$$
\mathrm{index}(j,i) = j n_x + i
$$

结果字段中的 `data_layout` 记录为：

```text
row_major_2d_shape_ny_nx
```

比较不同实现时，必须确认数据布局一致。否则性能差异可能来自内存连续性、缓存访问或索引顺序，而不是语言本身。

## 测试流程

一次 `laplacian2d` 运行通常包含下面几个阶段：

1. 根据 `nx`、`ny` 生成确定性输入。
2. 用 Python reference implementation 计算参考输出。
3. 运行待测实现，例如 `pure_python_loop`、`numpy_vectorized`、`numba_jit` 或原生可执行文件。
4. 将待测输出与 reference 输出比较，得到验证指标。
5. 只有验证通过时，才记录正式计时指标。
6. 将实现信息、验证指标和计时指标写入 CSV。

默认命令示例：

```bash
.venv\Scripts\python.exe -m benchmarks.laplacian2d validate --nx 64 --ny 48 --steps 3
.venv\Scripts\python.exe -m benchmarks.laplacian2d bench --nx 512 --ny 512 --steps 20 --runs 5
```

## 结果指标含义

当前 CSV 字段含义如下。

| 字段 | 含义 | 解读方式 |
| --- | --- | --- |
| `kernel_name` | benchmark 名称 | 对本测试应为 `laplacian2d`。 |
| `language` | 实现所属语言 | 例如 `python`、`cpp`、`fortran`、`rust`。 |
| `implementation` | 具体实现方式 | 例如 `pure_python_loop`、`numpy_vectorized`、`numba_jit`。比较 Python 时必须看这个字段。 |
| `compiler_or_runtime` | 编译器或运行时信息 | 用于解释不同机器或不同工具链下的差异。 |
| `compiler_flags` | 编译参数或运行配置 | 原生实现尤其需要记录优化级别，例如 `-O3` 或 `/O2`。 |
| `precision` | 浮点精度 | 当前固定为 `float64`。不同精度结果不能直接比较。 |
| `data_layout` | 数据布局 | 当前为 `row_major_2d_shape_ny_nx`。布局不同会显著影响内存访问。 |
| `array_size` | 网格规模 | 通常写作 `nx` by `ny`，比较性能时必须保持规模一致。 |
| `num_steps` | 重复 Laplacian 更新步数 | 影响总工作量，也能降低单次计时噪声。 |
| `max_abs_error` | 最大绝对误差 | 待测输出与 reference 输出逐点差值绝对值的最大值。 |
| `relative_l2_error` | 相对 L2 误差 | 用整体向量范数衡量输出场的相对偏差。 |
| `checksum` | 输出数组求和 | 轻量诊断字段，便于发现明显异常，但不能替代误差验证。 |
| `runs` | 重复计时次数 | 用于说明计时统计来自多少次重复运行。 |
| `wall_time_seconds` | 核心 kernel 总耗时 | 默认只覆盖核心计算循环，不包含输入生成、编译、文件 I/O 和验证。 |
| `time_per_step_seconds` | 平均每步耗时 | 通常为 `wall_time_seconds / num_steps`。 |
| `throughput_mcells_per_second` | 每秒百万内部网格点更新数 | 用于表示有效 stencil 更新吞吐量。 |
| `validation_passed` | 是否通过验证 | 只有为 `true` 时，计时结果才可进入正式性能对比。 |

## 验证指标

`max_abs_error` 关注单个网格点上最坏的绝对偏差：

$$
\mathrm{max\_abs\_error}
= \max_{j,i}
\left|
\mathrm{actual}_{j,i} - \mathrm{reference}_{j,i}
\right|
$$

它适合发现局部错误，例如索引偏移、边界处理错误或某个方向邻居取错。

`relative_l2_error` 关注整体输出场的相对偏差：

$$
\mathrm{relative\_l2\_error}
=
\frac{
\left\lVert \mathrm{actual} - \mathrm{reference} \right\rVert_2
}{
\left\lVert \mathrm{reference} \right\rVert_2
}
$$

它适合判断整体数值结果是否接近 reference。某些局部误差不一定造成很大的整体误差，因此它应和 `max_abs_error` 一起看。

`checksum` 是输出数组元素求和：

$$
\mathrm{checksum}
= \sum_{j,i}\mathrm{actual}_{j,i}
$$

它方便快速定位结果是否明显不同，但不同错误有可能得到相近的 checksum，因此不能把 checksum 当作验证通过的充分条件。

默认验证阈值为：

$$
\mathrm{max\_abs\_error} \le 10^{-12},
\qquad
\mathrm{relative\_l2\_error} \le 10^{-12}
$$

如果 `validation_passed=false`，runner 会保留误差和 checksum 字段，但不会写入正式 `wall_time_seconds`、`time_per_step_seconds` 和 `throughput_mcells_per_second`。这表示该实现可以继续调试，但不能进入正式性能结论。

## 计时指标

`wall_time_seconds` 是待测实现执行核心 kernel 的总耗时。按照本项目规则，它不应包含：

- 输入生成；
- reference 计算；
- 结果验证；
- CSV 写出；
- 编译时间；
- Numba 首次 JIT 编译时间；
- 原生进程启动之外未明确计入的准备工作。

`time_per_step_seconds` 用来把多步运行归一化到每一步：

$$
\mathrm{time\_per\_step\_seconds}
=
\frac{\mathrm{wall\_time\_seconds}}{\mathrm{num\_steps}}
$$

`throughput_mcells_per_second` 表示每秒完成多少百万个内部网格点更新：

$$
\mathrm{throughput\_mcells\_per\_second}
=
\frac{
(n_x - 2)(n_y - 2)\,\mathrm{num\_steps}
}{
\mathrm{wall\_time\_seconds} \times 10^6
}
$$

这个吞吐量只统计内部点，因为边界固定为零，不执行同样的 5 点 stencil 更新。

## 如何解读结果

解读 `laplacian2d` 结果时，建议按以下顺序：

1. 先看 `validation_passed`，未通过验证的实现不进入性能比较。
2. 再看 `max_abs_error` 和 `relative_l2_error`，确认误差接近阈值以内而不是勉强异常。
3. 确认 `precision`、`data_layout`、`array_size`、`num_steps` 和测试环境一致。
4. 对同一场景比较 `wall_time_seconds`、`time_per_step_seconds` 和 `throughput_mcells_per_second`。
5. 解释差异时同时报告 `language`、`implementation`、`compiler_or_runtime` 和 `compiler_flags`。

常见但不严谨的说法是“某语言更快”。更合理的表述应类似：

```text
在 nx=512、ny=512、num_steps=20、float64、row-major 布局、
某编译器和某硬件环境下，某实现的 laplacian2d throughput 更高。
```

如果两个实现性能接近，应优先考虑计时噪声、CPU 频率变化、后台负载、缓存状态和编译参数，而不是立刻归因于语言差异。

## 与后续 benchmark 的关系

`laplacian2d` 的价值不仅是得到一组性能数字，更重要的是建立后续 kernel 可以复用的规范：

- 数学定义先固定；
- 输入可重复生成；
- reference 输出可验证；
- 验证失败不记录正式计时；
- 计时边界清楚；
- 结果字段包含足够的环境和实现信息；
- 结论限定在具体 kernel 和具体实验条件内。

后续 `scalar_advection2d`、`lbm_d2q9` 和 `fwh_surface_integral` 应继续沿用这种验证优先的工作方式，再逐步增加更复杂的物理结构和数据访问模式。
