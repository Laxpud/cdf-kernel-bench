# `lbm_d2q9`

`lbm_d2q9` 用于测试 LBM 主循环中的局部矩计算、BGK collision、周期 streaming 和多方向分布函数访问模式。

第一版只实现一个小型、可验证的 D2Q9 kernel，不实现完整 LBM 求解器，也不加入复杂边界条件、湍流模型或工程算例。

## 数学定义

输入数组为 `float64`，shape 固定写作 `(9, ny, nx)`。第一个维度是 D2Q9 方向，方向顺序为：

```text
q:  0  1  2   3   4  5   6   7  8
cx: 0  1  0  -1   0  1  -1  -1  1
cy: 0  0  1   0  -1  1   1  -1 -1
```

权重为：

```text
w0 = 4/9
w1..w4 = 1/9
w5..w8 = 1/36
```

每个 step 包含三部分：

```text
rho = sum_q f[q]
ux = (f1 + f5 + f8 - f3 - f6 - f7) / rho
uy = (f2 + f5 + f6 - f4 - f7 - f8) / rho

feq[q] = w[q] * rho * (1 + 3*cq·u + 4.5*(cq·u)^2 - 1.5*(ux^2 + uy^2))
post[q, j, i] = f[q, j, i] - omega * (f[q, j, i] - feq[q])

next[q, j, i] = post[q, (j - cy[q]) periodic, (i - cx[q]) periodic]
```

第一版固定：

```text
omega = 1.1
precision = float64
data_layout = q_major_3d_shape_9_ny_nx_periodic_pull_streaming
```

## 输入、规模和布局

默认参数：

```text
nx = 128
ny = 128
num_steps = 20
```

Python 使用 C-contiguous NumPy 数组表达 `(9, ny, nx)`；C++、Fortran 和 Rust 都使用 q-major 一维数组，flat index 为：

```text
index = q * ny * nx + j * nx + i
```

确定性输入先构造小幅宏观量，再加一个很小的方向扰动：

```text
x = (i + 0.5) / nx
y = (j + 0.5) / ny
rho = 1.0 + 0.02*(x - y) + 0.001*(((3*i + 5*j) mod 17) - 8)
ux = 0.04*(x - 0.5) + 0.002*(((i + 2*j) mod 13) - 6)
uy = -0.03*(y - 0.5) + 0.002*(((2*i + j) mod 11) - 5)
f[q, j, i] = feq(q, rho, ux, uy)
           + 1e-4*w[q]*rho*(((q + 1)*(i + 1) + (q + 3)*(j + 2)) mod 7 - 3)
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
max_abs_error <= 1e-11
relative_l2_error <= 1e-11
```

周期 streaming 和 BGK collision 应保持全域质量守恒；checksum 只是输出指纹，不替代逐点误差验证。

## 性能字段

CSV 中的 `throughput_mcells_per_second` 对本 kernel 表示 MLUPS：

```text
MLUPS = nx * ny * num_steps / wall_time_seconds / 1e6
```

这里的更新单位是 lattice node，而不是 9 个方向的单独 population。

## 运行入口

Python 侧统一入口：

```bash
.venv\Scripts\python.exe -m benchmarks.lbm_d2q9 validate --nx 32 --ny 24 --steps 3
.venv\Scripts\python.exe -m benchmarks.lbm_d2q9 bench --nx 128 --ny 128 --steps 20 --runs 5
```

默认结果写入 `results/lbm_d2q9/benchmarks/latest.csv`。小规模 smoke 结果应放入 `results/lbm_d2q9/smoke/`，正式重复计时结果应放入 `results/lbm_d2q9/benchmarks/`。

默认启用：

- `pure_python_loop`
- `numpy_vectorized`
- `numba_jit`

原生可执行文件需要显式传入：

```bash
.venv\Scripts\python.exe -m benchmarks.lbm_d2q9 validate --cpp-exe build/native/lbm_d2q9/cpp/lbm_d2q9.exe
.venv\Scripts\python.exe -m benchmarks.lbm_d2q9 bench --rust-exe build/native/lbm_d2q9/rust/release/lbm_d2q9.exe
```

## 语言子目录职责

- `python/`：保存 reference、pure Python loop、NumPy、Numba 以及未来的 native binding 入口；
- `cpp/`：保存 C++20 实现；
- `fortran/`：保存 Fortran 实现；
- `rust/`：保存 Rust stable 实现。

所有实现必须服从同一份 D2Q9/BGK/pull-streaming 定义。若未来需要改变定义，应先更新本文件和相关验证规则，再同步修改所有语言版本。
