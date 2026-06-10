# `scalar_advection2d`

`scalar_advection2d` 是第二个 benchmark，用于测试 CFD residual 计算中的周期边界填充、二维差分和通量散度访问模式。

第一版只计算 residual，不推进完整时间步，也不实现完整 CFD 求解器。

## 数学定义

输入数组为 `float64`，内部标量场 shape 固定写作 `(ny, nx)`。计算时临时构造一圈 periodic ghost cells：

```text
ghost[1:ny+1, 1:nx+1] = phi[:, :]
```

四条 ghost 边和四个 ghost 角都从相对侧复制。随后在每个内部 cell 上计算常速度二维一阶迎风 residual：

```text
residual[j, i] = -(
    u * (phi[j, i] - phi[j, i - 1_periodic]) / dx
  + v * (phi[j, i] - phi[j - 1_periodic, i]) / dy
)
```

第一版固定：

```text
u = 0.75
v = 0.25
dx = 1.0 / nx
dy = 1.0 / ny
```

因为 `u` 和 `v` 都为正，x/y 两个方向都使用后向迎风差分。后续若要比较负速度、中心差分或高阶格式，必须先新增独立配置并更新验证规则。

## 输入、规模和布局

默认参数：

```text
nx = 512
ny = 512
num_steps = 20
precision = float64
data_layout = row_major_2d_shape_ny_nx_with_periodic_ghost_cells
```

`num_steps` 表示重复 residual 计算次数，只用于扩大计时工作量；它不表示物理时间推进。每次重复都从同一份 `phi` 计算 residual，最终输出是最后一次 residual 数组。

Python 使用 C-contiguous NumPy 数组表达内部场 `(ny, nx)`。ghost cells 只在 kernel 内部临时分配或复用，不写入 CSV 的 `array_size`。

确定性输入公式使用零基 cell 索引：

```text
x = (i + 0.5) / nx
y = (j + 0.5) / ny
phi[j, i] = 1.0 + 0.20*x - 0.15*y + 0.07*x*y
          + 0.01*(((3*i + 5*j) mod 23) - 11)
```

## 验证标准

所有实现都与 Python reference 输出比较，并记录：

```text
max_abs_error
relative_l2_error
checksum
```

默认阈值：

```text
max_abs_error <= 1e-12
relative_l2_error <= 1e-12
```

周期残差的全局 checksum 可能接近 `0.0`，这只是输出指纹，不替代误差验证。

## 运行入口

Python 侧统一入口：

```bash
.venv\Scripts\python.exe -m benchmarks.scalar_advection2d validate --nx 64 --ny 48 --steps 3
.venv\Scripts\python.exe -m benchmarks.scalar_advection2d bench --nx 512 --ny 512 --steps 20 --runs 5
```

默认结果写入 `results/scalar_advection2d/benchmarks/latest.csv`。小规模 smoke 结果应放入 `results/scalar_advection2d/smoke/`，正式重复计时结果应放入 `results/scalar_advection2d/benchmarks/`。

默认启用：

- `pure_python_loop`
- `numpy_vectorized`
- `numba_jit`

原生可执行文件需要显式传入：

```bash
.venv\Scripts\python.exe -m benchmarks.scalar_advection2d validate --cpp-exe build/native/scalar_advection2d/cpp/scalar_advection2d.exe
.venv\Scripts\python.exe -m benchmarks.scalar_advection2d bench --rust-exe build/native/scalar_advection2d/rust/release/scalar_advection2d.exe
```

## 语言子目录职责

- `python/`：保存 reference、pure Python loop、NumPy、Numba 以及未来的 native binding 入口；
- `cpp/`：保存 C++20 实现；
- `fortran/`：保存 Fortran 实现；
- `rust/`：保存 Rust stable 实现。

所有实现必须服从同一份 residual 定义。若未来需要改变定义，应先更新本文件和相关验证规则，再同步修改所有语言版本。
