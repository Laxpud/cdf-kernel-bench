# `laplacian2d`

`laplacian2d` 是第一阶段的模板 benchmark，用于建立输入生成、reference implementation、验证、计时和结果记录闭环。

## 数学定义

输入数组为 `float64`，shape 固定写作 `(ny, nx)`。内部点使用二维 5 点 Laplacian：

```text
out[j, i] = in[j, i - 1] + in[j, i + 1]
          + in[j - 1, i] + in[j + 1, i]
          - 4.0 * in[j, i]
```

计算范围为：

```text
1 <= j < ny - 1
1 <= i < nx - 1
```

每一步输出边界固定为 `0.0`。多步运行时，将上一轮输出作为下一轮输入，不改变离散格式、精度或边界规则。

## 输入、规模和布局

默认参数：

```text
nx = 512
ny = 512
num_steps = 20
precision = float64
data_layout = row_major_2d_shape_ny_nx
```

Python 使用 C-contiguous NumPy 数组表达 `(ny, nx)`；C++、Fortran 和 Rust 都使用 row-major 一维数组，flat index 为：

```text
index = j * nx + i
```

确定性输入公式使用零基索引：

```text
x = i / (nx - 1)
y = j / (ny - 1)
u[j, i] = 1.0 + 0.25*x - 0.5*y + 0.125*x*y
        + 0.01*((i mod 17) - 8)
        - 0.02*((j mod 19) - 9)
```

该公式只依赖基础浮点运算和整数取模，便于所有语言复现。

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

验证失败的结果不能进入正式性能对比；统一 runner 会在验证失败时保留误差字段，但不写入正式 timing 字段。

## 运行入口

Python 侧统一入口：

```bash
.venv\Scripts\python.exe -m benchmarks.laplacian2d validate --nx 64 --ny 48 --steps 3
.venv\Scripts\python.exe -m benchmarks.laplacian2d bench --nx 512 --ny 512 --steps 20 --runs 5
```

默认结果写入 `results/laplacian2d/benchmarks/latest.csv`。小规模 smoke 结果应放入 `results/laplacian2d/smoke/`，正式重复计时结果应放入 `results/laplacian2d/benchmarks/`。

默认启用：

- `pure_python_loop`
- `numpy_vectorized`
- `numba_jit`

原生可执行文件需要显式传入：

```bash
.venv\Scripts\python.exe -m benchmarks.laplacian2d validate --cpp-exe build/native/laplacian2d/cpp/laplacian2d.exe
.venv\Scripts\python.exe -m benchmarks.laplacian2d bench --rust-exe kernels/laplacian2d/rust/target/release/laplacian2d.exe
```

## 语言子目录职责

- `python/`：保存 reference、pure Python loop、NumPy、Numba 以及未来的 native binding 入口；
- `cpp/`：保存 C++20 实现；
- `fortran/`：保存 Fortran 实现；
- `rust/`：保存 Rust stable 实现。

所有实现必须服从同一份数学定义。若未来需要改变定义，应先更新本文件和相关验证规则，再同步修改所有语言版本。
