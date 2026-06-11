# cfd-kernel-bench

[English](../README.md) | 中文

`cfd-kernel-bench` 是一个面向 CFD 相关科学计算核的轻量级 benchmark 项目。
它关注 CFD、LBM 和气动声学后处理中的代表性计算核，而不是完整求解器。

项目目标是在相同数学定义和验证规则下，对比 Fortran、C++、Rust、pure Python 以及基于 Python 的加速实现的性能、实现复杂度和可维护性。

## 计划中的 Benchmark

- `laplacian2d`：二维 stencil 计算，用于测试基础数组访问和内存带宽行为。
- `scalar_advection2d`：二维标量对流 residual 计算，用于测试 CFD 风格的 stencil 和 flux 计算模式。
- `lbm_d2q9`：D2Q9 BGK LBM collision-streaming kernel，用于测试规则网格更新性能。
- `fwh_surface_integral`：简化 retarded-time surface integral，用于测试气动声学后处理计算。

当前工作流包含 `laplacian2d`、`scalar_advection2d`、`lbm_d2q9` 和 `fwh_surface_integral`。

## 这个项目适合做什么

当你希望完成以下任务时，可以使用这个仓库：

- 对比多个语言中的小型科学计算核；
- 研究 pure Python loop、NumPy、Numba 和原生实现之间的差异；
- 将 benchmark 定义控制在足够小、可验证、可复现的范围内；
- 在记录性能结果时同步记录编译器、运行时、精度、规模和数据布局元数据。

本项目不打算成为完整的 CFD、LBM 或 FW-H 求解器。

## 第一次使用需要准备什么

最终工具链取决于启用了哪些实现。计划中的基础环境包括：

- 通过 `uv` 创建的 Python 3.12 本地虚拟环境；项目元数据允许 Python 3.11 或更新版本；
- Python 实现所需的 NumPy 和 Numba；
- Fortran 编译器，例如 `gfortran` 或 Intel `ifx`；
- C++20 编译器，例如 `g++`、`clang++`、MSVC `cl` 或 Intel `icx`；
- 带有 `cargo` 的 Rust stable toolchain；
- VS Code 或其他能够打开普通项目文件夹的编辑器。

对于当前 Python 侧骨架，统一使用 `uv` 创建本地虚拟环境。
仓库包含 `.python-version`，因此本机存在 Python 3.12 时，`uv` 会优先选择 3.12：

```bash
uv venv
uv pip install -e ".[dev]"
```

可以用下面的命令记录当前 benchmark 环境：

```bash
.venv\Scripts\python.exe -m common.environment --pretty
```

## 获取项目

可以通过 Git clone 获取仓库：

```bash
git clone <repository-url>
cd cfd-kernel-bench
```

也可以下载 GitHub ZIP 压缩包，解压后打开解压出的文件夹。

## 在 VS Code 中打开

打开 VS Code，选择 `File > Open Folder`，然后选择 `cfd-kernel-bench` 目录。

当语言相关代码加入后，可以按需要安装 Python、Fortran、C++、Rust 和 Markdown 扩展。

## 新贡献者应该从哪里开始

建议先看：

- `README.md`：项目概览；
- `docs/README.cn.md`：中文 README；
- `TODO.md`：当前里程碑和验收标准；
- `pyproject.toml`：Python 项目配置；
- `benchmarks/`：后续 benchmark runner 和计时入口；
- `common/`：共享验证、计时、结果记录和环境记录工具；
- `kernels/laplacian2d/`：第一个完整 benchmark；
- `kernels/scalar_advection2d/`：标量对流 residual benchmark；
- `kernels/lbm_d2q9/`：D2Q9 LBM collision-streaming benchmark；
- `kernels/fwh_surface_integral/`：简化 retarded-time surface integral benchmark。

新贡献者不应随意修改编译选项、benchmark 计时规则或数学定义。这些细节只有在相关文档和验证规则同步更新时才应改动。

## 运行 Benchmark

可以用下面的命令记录当前 benchmark 环境：

```bash
.venv\Scripts\python.exe -m common.environment --pretty
```

当前可运行里程碑已提供确定性输入生成、数值验证、重复计时和 CSV 输出：

```bash
.venv\Scripts\python.exe -m benchmarks.laplacian2d validate --nx 64 --ny 48 --steps 3
.venv\Scripts\python.exe -m benchmarks.laplacian2d bench --nx 512 --ny 512 --steps 20 --runs 5
.venv\Scripts\python.exe -m benchmarks.scalar_advection2d validate --nx 64 --ny 48 --steps 3
.venv\Scripts\python.exe -m benchmarks.scalar_advection2d bench --nx 512 --ny 512 --steps 20 --runs 5
.venv\Scripts\python.exe -m benchmarks.lbm_d2q9 validate --nx 32 --ny 24 --steps 3
.venv\Scripts\python.exe -m benchmarks.lbm_d2q9 bench --nx 128 --ny 128 --steps 20 --runs 5
.venv\Scripts\python.exe -m benchmarks.fwh_surface_integral validate --faces 32 --observers 3 --times 16 --steps 1
.venv\Scripts\python.exe -m benchmarks.fwh_surface_integral bench --faces 512 --observers 8 --times 128 --steps 3 --runs 5
```

默认 runner 会验证并计时 `pure_python_loop`、`numpy_vectorized` 和 `numba_jit`。
C++、Fortran 和 Rust 原生可执行文件只在显式传入路径时启用，例如 `--cpp-exe`、`--fortran-exe` 或 `--rust-exe`。
默认 CSV 输出按 kernel 分组，例如 `results/laplacian2d/benchmarks/latest.csv`、`results/scalar_advection2d/benchmarks/latest.csv`、`results/lbm_d2q9/benchmarks/latest.csv` 或 `results/fwh_surface_integral/benchmarks/latest.csv`；只有需要长期保留某次具名运行时，才需要显式传入 `--output`。

除非某个 benchmark 明确说明，否则初始化、编译、文件 I/O 和 Numba 首次 JIT 编译不应混入 kernel timing。

生成一个或多个 CSV 后，可以用下面的命令生成 Markdown 表格和 SVG 图表：

```bash
.venv\Scripts\python.exe -m common.results_display --results-root results
```

展示工具只读取已有 CSV，默认写出 `results/summaries/latest.md`，并在 `results/<kernel_name>/plots/` 下生成 wall time、相对加速比和规模变化趋势图。

## 文档与报告

技术文档位于 `docs/`。建议先看：

- `docs/project_structure.md`：目录职责；
- `docs/native_build.md`：C++、Fortran 和 Rust 构建约定；
- `docs/environment.md`：环境元数据记录；
- `kernels/lbm_d2q9/README.md`：D2Q9 LBM 定义和 MLUPS 字段说明；
- `kernels/fwh_surface_integral/README.md`：简化 retarded-time surface integral 定义；
- `docs/laplacian2d_test_explanation.md`：`laplacian2d` 测试意义、数学形式和结果指标说明；
- `docs/scalar_advection2d_test_explanation.md`：`scalar_advection2d` residual 定义和测试说明；
- `docs/benchmark_design.md`、`docs/data_layout.md` 和 `docs/results_notes.md`：benchmark 规则。

如果后续脚本支持 PDF 或 Word 导出，相关命令会记录在 `docs/README.cn.md` 中。

## 参与贡献

保持改动小而集中。保留每个 benchmark 的数学定义，先验证数值结果再比较计时，不要基于单个测试宣称某种语言普遍更快。
