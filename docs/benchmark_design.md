# Benchmark 设计

## 设计原则

本项目只实现代表性计算核，不实现完整求解器。每个 benchmark 都应尽量小、独立、可验证，并能对应真实科学计算中的常见瓶颈。

所有语言版本必须保持相同的数学定义，包括离散格式、边界条件、数据规模、迭代次数、浮点精度和验证标准。性能差异应尽量来自语言、编译器、运行时和实现方式，而不是来自算法差异。

## 验证优先

每个 benchmark 都必须先通过数值验证，再记录性能结果。推荐至少记录：

```text
max_abs_error
relative_l2_error
checksum
```

不同语言的浮点结果不要求 bitwise identical，但必须满足文档中定义的误差阈值。若验证失败，不应把对应计时结果作为有效性能数据。

## 计时边界

kernel timing 默认只包含核心计算循环。除非某个 benchmark 明确说明，否则不要计入：

- 输入生成；
- 内存分配；
- 文件读取或写入；
- 编译时间；
- Numba 首次 JIT 编译时间；
- 结果验证和绘图时间。

建议使用 warm-up 和 repeated runs，报告稳定值，并在结果中记录重复次数和统计口径。

## 计划 benchmark

### `laplacian2d`

用于测试二维 stencil 访问、内存带宽、循环结构和 Python 向量化差异。

第一版已固定为二维 5 点 Laplacian：

```text
out[j, i] = in[j, i - 1] + in[j, i + 1]
          + in[j - 1, i] + in[j + 1, i]
          - 4.0 * in[j, i]
```

循环范围只覆盖内部点，边界输出固定为 `0.0`。默认规模为 `nx=512`、`ny=512`、`num_steps=20`，精度为 `float64`，数据布局记录为 `row_major_2d_shape_ny_nx`。

当前统一入口为：

```bash
.venv\Scripts\python.exe -m benchmarks.laplacian2d validate --nx 64 --ny 48 --steps 3
.venv\Scripts\python.exe -m benchmarks.laplacian2d bench --nx 512 --ny 512 --steps 20 --runs 5
```

默认 Python 实现包括 `pure_python_loop`、`numpy_vectorized` 和 `numba_jit`。C++、Fortran 和 Rust 原生实现需要先按 `docs/native_build.md` 构建，再通过 `--cpp-exe`、`--fortran-exe` 或 `--rust-exe` 显式传入 runner。
默认 CSV 输出路径为 `results/laplacian2d/benchmarks/latest.csv`，临时验证结果应放入 `results/laplacian2d/smoke/`，正式重复计时结果应放入 `results/laplacian2d/benchmarks/`。

### `scalar_advection2d`

用于测试 CFD residual 计算结构。第一版只计算二维标量对流方程 residual，不推进完整时间步。

当前已固定为 cell-centered 标量场、一圈 periodic ghost cells 和常速度一阶迎风格式。内部场 shape 为 `(ny, nx)`，ghost cells 在每次 residual 计算前从相对侧复制。

固定参数为：

```text
u = 0.75
v = 0.25
dx = 1.0 / nx
dy = 1.0 / ny
```

因为速度均为正，x/y 两个方向都使用后向迎风差分：

```text
residual[j, i] = -(
    u * (phi[j, i] - phi[j, i - 1_periodic]) / dx
  + v * (phi[j, i] - phi[j - 1_periodic, i]) / dy
)
```

`--steps` 表示重复 residual 计算次数，用于扩大计时工作量；它不表示物理时间推进，`phi` 不会被 `residual` 覆盖。

当前统一入口为：

```bash
.venv\Scripts\python.exe -m benchmarks.scalar_advection2d validate --nx 64 --ny 48 --steps 3
.venv\Scripts\python.exe -m benchmarks.scalar_advection2d bench --nx 512 --ny 512 --steps 20 --runs 5
```

默认 Python 实现包括 `pure_python_loop`、`numpy_vectorized` 和 `numba_jit`。C++、Fortran 和 Rust 原生实现需要先按 `docs/native_build.md` 构建，再通过 `--cpp-exe`、`--fortran-exe` 或 `--rust-exe` 显式传入 runner。所有语言版本必须复用同一 residual、周期边界、精度和数据布局。

### `lbm_d2q9`

用于测试 LBM 主计算负载。第一版应限定为 D2Q9、BGK collision、periodic boundary、宏观变量计算、collision 和 streaming。

不应在第一版加入复杂边界条件、湍流模型、多相流或工程算例。pull/push streaming 与 SoA/AoS 布局可以作为后续对比维度逐步加入。

当前已固定第一版为 q-major D2Q9 分布函数数组，shape 为 `(9, ny, nx)`。每个 step 先由 9 个方向的分布函数计算 `rho`、`ux` 和 `uy`，再执行 BGK collision：

```text
post[q] = f[q] - omega * (f[q] - feq[q])
```

其中：

```text
omega = 1.1
feq[q] = w[q] * rho * (1 + 3*cq·u + 4.5*(cq·u)^2 - 1.5*|u|^2)
```

streaming 使用 periodic pull 形式：

```text
next[q, j, i] = post[q, (j - cy[q]) periodic, (i - cx[q]) periodic]
```

当前统一入口为：

```bash
.venv\Scripts\python.exe -m benchmarks.lbm_d2q9 validate --nx 32 --ny 24 --steps 3
.venv\Scripts\python.exe -m benchmarks.lbm_d2q9 bench --nx 128 --ny 128 --steps 20 --runs 5
```

默认 Python 实现包括 `pure_python_loop`、`numpy_vectorized` 和 `numba_jit`。C++、Fortran 和 Rust 原生实现需要先按 `docs/native_build.md` 构建，再通过 `--cpp-exe`、`--fortran-exe` 或 `--rust-exe` 显式传入 runner。CSV 中的 `throughput_mcells_per_second` 对本 kernel 表示 MLUPS，即每秒百万 lattice node updates。

### `fwh_surface_integral`

用于测试气动声学后处理中的三重循环、retarded time 查找、线性插值和表面积分。

第一版应使用合成数据，避免真实 FW-H 输入格式、复杂几何和完整 Farassat 1A 公式带来的范围膨胀。

当前已固定第一版为简化 retarded-time surface integral。输入包含合成 surface face
中心、法向、面积、face-major 源项时间历程、observer 坐标和 observer 时间序列。
对每个 observer 和观测时间样本，遍历所有 surface faces：

```text
r = |observer - center[f]|
retarded_time = t_obs - r / c0
source_value = linear_interpolate(source_history[f], retarded_time)
p += area[f] * dot(normal[f], observer - center[f]) / r
   * source_value / (4*pi*r)
```

其中 `c0 = 340.0`，源项历史范围外的插值结果为 `0.0`。`--steps` 表示重复整段
观测信号积分的次数，用于扩大计时工作量，不表示声学时间推进。

当前统一入口为：

```bash
.venv\Scripts\python.exe -m benchmarks.fwh_surface_integral validate --faces 32 --observers 3 --times 16 --steps 1
.venv\Scripts\python.exe -m benchmarks.fwh_surface_integral bench --faces 512 --observers 8 --times 128 --steps 3 --runs 5
```

默认 Python 实现包括 `pure_python_loop`、`numpy_vectorized` 和 `numba_jit`。C++、
Fortran 和 Rust 原生实现需要先按 `docs/native_build.md` 构建，再通过
`--cpp-exe`、`--fortran-exe` 或 `--rust-exe` 显式传入 runner。CSV 中的
`throughput_mcells_per_second` 对本 kernel 表示每秒百万 face-observer-time
contributions。

## Python 实现分类

Python 结果必须明确标记实现类型：

- `pure_python_loop`：测试解释器循环开销。
- `numpy_vectorized`：测试向量化表达和底层数组库性能。
- `numba_jit`：测试 JIT 后显式循环性能。
- `python_native_binding`：测试 Python 作为 glue language 调用原生库的模式。

不要只写“Python 比某语言快或慢”，必须说明是哪一种 Python 实现。
