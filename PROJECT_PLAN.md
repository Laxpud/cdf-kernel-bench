# cfd-kernel-bench 项目方案

## 1. 项目定位

`cfd-kernel-bench` 是一个面向科学计算性能测试的 GitHub 项目，重点关注 CFD、LBM 和气动声学后处理中的典型计算核。项目目标不是实现完整求解器，而是通过若干代表性 kernel 和 mini-app，对比 Fortran、C++、Rust、纯 Python 以及 Python 调用高性能库时的计算性能、开发复杂度和可维护性。

本项目应避免陷入完整 CFD/LBM/FW-H 求解器开发。所有测试内容都应尽量保持小型、独立、可验证，并能代表真实科学计算中的主要性能瓶颈。

## 2. 核心目标

本项目主要回答以下问题：

1. Fortran、C++、Rust 在典型科学计算循环中的性能差异如何？
2. 纯 Python 在科学计算中的性能瓶颈有多明显？
3. NumPy、Numba 等 Python 加速方式在什么类型的计算中有效？
4. Python 作为 glue language 调用底层高性能库时，性能损失主要来自哪里？
5. 对 CFD、LBM、FW-H 这类任务，不同语言在性能、代码复杂度和工程体验上各有什么优劣？

项目重点不是证明某种语言绝对更好，而是构建一套可复现实验，用于比较不同实现方式在相同计算任务下的表现。

## 3. 总体设计原则

### 3.1 不实现完整求解器

项目只实现代表性计算核，不实现完整 CFD、LBM 或 FW-H 求解器。每个测试项应尽量控制在较小规模，避免引入复杂物理模型、网格生成、复杂边界条件和大规模 I/O。

### 3.2 算法一致

不同语言版本必须尽量保持算法一致，包括：

* 相同的离散格式；
* 相同的数据规模；
* 相同的边界条件；
* 相同的时间步数或迭代次数；
* 相同的浮点精度；
* 相同的验证标准。

性能对比应尽量反映语言和实现方式差异，而不是算法差异。

### 3.3 先验证，再计时

每个 benchmark 都应包含数值结果验证。只有结果满足误差要求时，性能数据才有意义。

推荐验证指标包括：

```text
max_abs_error
relative_l2_error
checksum
```

对于浮点计算，不要求不同语言结果完全 bitwise identical，但应满足合理的数值误差阈值。

### 3.4 区分 pure Python 和 Python 调库

Python 相关实现应明确区分：

```text
pure Python loop
NumPy vectorized
Numba JIT
Python calling native library
```

不要简单地把所有 Python 实现混在一起比较。纯 Python 测的是解释器循环性能，NumPy 测的是向量化和底层库性能，Numba 测的是 JIT 后的循环性能，Python 调用原生库则测试 Python 作为胶水语言时的工程模式。

### 3.5 明确数据布局

科学计算性能高度依赖数据布局。尤其是 LBM，必须明确数组维度顺序。

例如：

```text
f[q, i, j]
f[i, j, q]
```

这两种布局在不同语言中的 cache 友好性和向量化效果可能不同。所有测试结果必须记录数据布局。

## 4. 推荐测试内容

第一版项目建议包含四类测试内容。

---

## 4.1 基础科学计算 kernel

这部分用于测试最基础的数组计算、内存访问和循环性能。

建议实现：

```text
AXPY:        y = a*x + y
Reduction:  sum(x)
Laplacian:  2D/3D stencil
Gradient:   二阶中心差分
```

其中第一版优先实现：

```text
2D Laplacian stencil
```

原因是它足够简单，又能代表 CFD 中常见的 stencil 访问模式。

测试目标：

* 内存带宽；
* 数组访问连续性；
* 编译器优化效果；
* Python 循环与向量化差异；
* 不同语言的基础循环性能。

---

## 4.2 CFD 残差计算 kernel

建议实现一个二维标量对流方程残差计算，而不是完整 Navier-Stokes 或 Euler 求解器。

方程形式：

```text
∂u/∂t + a ∂u/∂x + b ∂u/∂y = 0
```

建议只实现 residual 计算，不必推进完整时间步。

可以包含：

* cell-centered 数据；
* ghost cells；
* 周期边界；
* x/y 方向通量；
* 一阶或二阶差分格式；
* L2 residual 计算。

该测试项可以命名为：

```text
scalar_advection2d
```

测试目标：

* CFD 中典型 stencil 与 flux 计算结构；
* 边界处理开销；
* 数组布局影响；
* 循环结构对性能的影响；
* Python 向量化与显式循环的差异。

---

## 4.3 LBM D2Q9 kernel

这是本项目中最重要的测试项之一。建议实现 D2Q9 BGK LBM 的核心 collision-streaming kernel。

第一版只需要包含：

```text
D2Q9 lattice
BGK collision
periodic boundary
rho, ux, uy macroscopic variables
collision step
streaming step
```

不需要实现复杂边界条件、湍流模型、多相流或完整工程算例。

建议测试两个版本：

```text
pull streaming
push streaming
```

并比较两种数据布局：

```text
SoA: f[q, i, j]
AoS: f[i, j, q]
```

该测试项可以命名为：

```text
lbm_d2q9
```

测试目标：

* LBM 典型规则网格计算性能；
* streaming 中的内存访问模式；
* collision 中的局部浮点运算；
* 数据布局对 cache 和 SIMD 的影响；
* Fortran、C++、Rust、NumPy、Numba 在规则计算中的表现。

---

## 4.4 FW-H / Farassat 1A 简化声学积分 kernel

不建议完整实现 FW-H 或 Farassat 1A。第一版只实现一个代表性声学后处理计算核。

可以假设已经有旋翼表面离散点和时间历程数据，测试内容为：

```text
observer × time × surface_element
```

三重循环中的延迟时间计算、插值和面积积分。

输入可以使用合成数据生成，例如：

```text
p(t, x)  = p0 + A sin(ωt - kx)
vn(t, x) = B cos(ωt - kx)
```

主要计算步骤：

1. 给定若干观察点；
2. 给定若干表面面元；
3. 给定每个面元上的压力或法向速度时间历程；
4. 对每个观察点和观察时间，计算 retarded time；
5. 对源时间历程进行线性插值；
6. 对表面面元求和积分。

该测试项可以命名为：

```text
fwh_surface_integral
```

测试目标：

* 气动声学后处理中常见的三重循环；
* retarded time 查找与插值开销；
* 观察点数量、时间步数量和面元数量对性能的影响；
* Python 调用底层实现时的适用性；
* 后处理计算与 CFD 主求解计算的性能差异。

## 5. 第一版测试矩阵

第一版不宜过大。建议先实现以下内容：

| 类别         | 测试项                            | 建议名称                   | 目的                        |
| ---------- | ------------------------------ | ---------------------- | ------------------------- |
| 基础 kernel  | 2D Laplacian stencil           | `laplacian2d`          | 测试数组访问和 stencil 性能        |
| CFD kernel | 2D scalar advection residual   | `scalar_advection2d`   | 代表有限差分/有限体积残差计算           |
| LBM kernel | D2Q9 BGK collision-streaming   | `lbm_d2q9`             | 代表 LBM 主计算负载              |
| 声学后处理      | retarded-time surface integral | `fwh_surface_integral` | 代表 FW-H/Farassat 1A 后处理计算 |

第一版语言实现建议包括：

```text
Fortran
C++
Rust
pure Python
NumPy
Numba
```

后续再考虑加入：

```text
Cython
JAX
CuPy
Taichi
PyTorch
OpenMP
MPI
CUDA
```

但第一版不建议过早引入 GPU 和分布式并行，否则项目复杂度会迅速上升。

## 6. 推荐项目结构

建议项目目录如下：

```text
cfd-kernel-bench/
│
├── README.md
├── LICENSE
├── PROJECT_PLAN.md
├── AGENTS.md
├── pyproject.toml
├── CMakeLists.txt
├── Makefile 或 justfile
│
├── benchmarks/
│   ├── run_all.py
│   ├── configs/
│   ├── results/
│   └── plots/
│
├── kernels/
│   ├── laplacian2d/
│   │   ├── README.md
│   │   ├── fortran/
│   │   ├── cpp/
│   │   ├── rust/
│   │   └── python/
│   │
│   ├── scalar_advection2d/
│   │   ├── README.md
│   │   ├── fortran/
│   │   ├── cpp/
│   │   ├── rust/
│   │   └── python/
│   │
│   ├── lbm_d2q9/
│   │   ├── README.md
│   │   ├── fortran/
│   │   ├── cpp/
│   │   ├── rust/
│   │   └── python/
│   │
│   └── fwh_surface_integral/
│       ├── README.md
│       ├── fortran/
│       ├── cpp/
│       ├── rust/
│       └── python/
│
├── common/
│   ├── data/
│   ├── validation/
│   ├── timing/
│   └── plotting/
│
└── docs/
    ├── benchmark_design.md
    ├── implementation_notes.md
    ├── data_layout.md
    └── results_notes.md
```

## 7. 每个 benchmark 的基本要求

每个 benchmark 应包含：

```text
README.md
input generator
reference implementation
validation script
benchmark script
language-specific implementations
```

每个测试项的 README 应说明：

1. 该 kernel 对应的物理或数值背景；
2. 数学形式或计算流程；
3. 输入数据规模；
4. 数据布局；
5. 验证方法；
6. 计时方法；
7. 当前已实现的语言版本；
8. 已知限制。

## 8. 计时与性能记录

计时应尽量统一，避免把初始化、编译、文件读取等开销混入核心计算时间。

推荐记录：

```text
kernel_name
language
implementation
compiler_or_runtime
compiler_flags
array_size
num_steps
precision
data_layout
wall_time
time_per_step
throughput
validation_error
```

对于不同类型 kernel，可以记录不同吞吐量指标，例如：

```text
MLUPS: million lattice updates per second
MCells/s
MDOF/s
surface_integral_evaluations/s
```

LBM 推荐使用：

```text
MLUPS
```

即每秒百万格点更新数。

## 9. 编译选项建议

不同语言应使用合理的优化选项。

Fortran 示例：

```text
gfortran -O3 -march=native
ifx -O3 -xHost
```

C++ 示例：

```text
g++ -O3 -march=native -std=c++20
clang++ -O3 -march=native -std=c++20
```

Rust 示例：

```text
cargo build --release
```

并在 `Cargo.toml` 中考虑：

```toml
[profile.release]
opt-level = 3
lto = true
codegen-units = 1
```

Python 示例：

```text
pure Python
NumPy
Numba @njit
```

注意：不同编译器、不同 BLAS、不同 CPU 架构会显著影响结果，因此所有 benchmark 结果都必须记录环境信息。

## 10. 结果展示建议

最终结果可以通过 Python 脚本统一生成图表。

建议输出：

```text
CSV
JSON
Markdown table
PNG plots
```

推荐图表：

1. 不同语言 wall time 对比；
2. 不同语言相对加速比；
3. 不同数据规模下的性能变化；
4. LBM 中 AoS 和 SoA 数据布局对比；
5. pure Python、NumPy、Numba 对比；
6. Fortran、C++、Rust 原生实现对比。

## 11. 开发顺序建议

建议按以下顺序开发：

```text
1. 创建项目骨架
2. 编写 README.md 和 PROJECT_PLAN.md
3. 实现 laplacian2d 的 Python reference version
4. 实现 laplacian2d 的 Fortran / C++ / Rust 版本
5. 建立统一 benchmark runner
6. 加入结果验证和 CSV 输出
7. 实现 lbm_d2q9
8. 实现 scalar_advection2d
9. 实现 fwh_surface_integral
10. 增加绘图和结果文档
```

其中 `laplacian2d` 适合作为项目模板。先把一个简单 kernel 的完整流程跑通，再复制结构到其他 benchmark。

## 12. 对 Codex 的开发要求建议

使用 Codex 辅助开发时，应遵循以下规则：

1. 优先进行小步、局部修改；
2. 不要一次性生成过大的完整系统；
3. 每次只实现一个 kernel 或一个语言版本；
4. 先保证正确性，再优化性能；
5. 每个实现都必须有验证脚本；
6. 不要擅自改变 benchmark 的数学定义；
7. 不要为了某种语言特性改写算法；
8. 性能优化必须记录具体修改；
9. 不要引入不必要的复杂依赖；
10. 对无法确认的性能结论保持保守。

## 13. AGENTS.md 可用规则草案

项目可以在根目录放置一个简洁的 `AGENTS.md`，用于约束 Codex 的行为。

建议内容如下：

```markdown
# AGENTS.md

## Project Purpose

This repository contains small benchmark kernels for comparing Fortran, C++, Rust, pure Python, and Python-based accelerated implementations in CFD-related scientific computing.

The project focuses on representative kernels and mini-apps, not full solvers.

## General Rules

- Make small, local, technically accurate changes.
- Preserve the mathematical definition of each benchmark.
- Do not introduce a different algorithm for one language unless explicitly requested.
- Prioritize correctness and validation before performance optimization.
- Keep implementations simple and readable before adding advanced optimizations.
- Avoid unnecessary dependencies.
- Do not restructure the whole repository unless explicitly requested.

## Benchmark Rules

Each benchmark should include:

- a clear README;
- input generation;
- a reference implementation;
- validation;
- one or more language-specific implementations;
- timing scripts.

When adding or modifying a benchmark, record:

- language;
- implementation type;
- compiler or runtime;
- compiler flags;
- precision;
- data layout;
- array size;
- number of iterations;
- validation error;
- timing result.

## Python Rules

Separate Python implementations into:

- pure Python loops;
- NumPy vectorized implementation;
- Numba JIT implementation;
- Python calling native libraries, if applicable.

Do not describe Python performance without specifying which implementation type is being tested.

## Performance Rules

Do not include initialization, compilation, or file I/O in kernel timing unless the benchmark explicitly says so.

Use repeated runs and report stable timing values.

Do not claim one language is universally faster based on a single benchmark.
```

## 14. README 开头草案

```markdown
# cfd-kernel-bench

`cfd-kernel-bench` is a collection of small scientific-computing benchmarks focused on CFD, LBM, and aeroacoustic post-processing kernels.

The goal is not to provide full solvers, but to compare the performance, implementation complexity, and maintainability of Fortran, C++, Rust, pure Python, and Python-based accelerated approaches on representative computational kernels.

## Planned Benchmarks

- `laplacian2d`: 2D stencil computation.
- `scalar_advection2d`: scalar advection residual calculation.
- `lbm_d2q9`: D2Q9 BGK LBM collision-streaming kernel.
- `fwh_surface_integral`: simplified retarded-time surface integral for aeroacoustic post-processing.
```

## 15. 第一阶段最小可行版本

第一阶段只需要完成：

```text
laplacian2d/
├── python pure loop
├── python numpy
├── python numba
├── fortran
├── cpp
├── rust
├── validation
└── benchmark runner
```

只要这个 kernel 跑通，就可以形成完整项目模板。后续的 LBM、CFD residual 和 FW-H integral 都可以复用这个结构。

第一阶段完成标准：

1. 所有实现输出一致；
2. 可以一键运行 benchmark；
3. 结果保存为 CSV；
4. README 能说明如何复现实验；
5. 至少能比较 pure Python、NumPy、Numba、Fortran、C++、Rust 的性能。

## 16. 项目总结

`cfd-kernel-bench` 应定位为一个轻量级、可复现、面向 CFD 相关科学计算的性能测试项目。

它不追求完整物理求解能力，而是通过少量代表性 kernel 比较不同语言和实现方式在真实科学计算结构中的表现。

推荐优先顺序是：

```text
laplacian2d
lbm_d2q9
scalar_advection2d
fwh_surface_integral
```

其中 `laplacian2d` 用于搭建项目框架，`lbm_d2q9` 作为最重要的核心 benchmark，`scalar_advection2d` 代表传统 CFD 残差计算，`fwh_surface_integral` 代表气动声学后处理。
