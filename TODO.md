# TODO

## 文档初始化

- [x] 建立英文根目录 `README.md`，说明项目定位、计划 benchmark、首次使用入口和贡献原则。
- [x] 建立中文 `docs/README.cn.md`，作为英文 `README.md` 的中文翻译版本。
- [x] 建立中文技术文档，覆盖可行性、benchmark 设计、数据布局和结果解释。
- [x] 更新 `AGENTS.md`，将代码注释规则从 Python 扩展到所有编程语言。

## 项目骨架

- [x] 创建基础目录结构。
  - 验收标准：包含 `benchmarks/`、`common/`、`kernels/` 和 `docs/`，目录职责在文档中有说明。
- [x] 确定 Python 项目配置。
  - 验收标准：提供 `pyproject.toml`，声明运行 benchmark 所需的最小 Python 依赖。
- [x] 确定原生语言构建入口。
  - 验收标准：明确 C++、Fortran、Rust 的构建方式，并记录优化选项和可复现要求。
- [x] 添加统一环境记录方式。
  - 验收标准：benchmark 结果能够记录 CPU、操作系统、编译器、运行时和依赖版本。

## `laplacian2d` 最小闭环

- [x] 定义 `laplacian2d` 的数学形式、边界条件、输入规模和误差阈值。
  - 验收标准：对应 README 或技术文档中可以清楚复现实验定义。
- [x] 实现 Python reference version。
  - 验收标准：生成确定性输入，输出可作为其他语言版本的验证基准。
- [x] 实现 pure Python loop、NumPy 和 Numba 三类 Python 版本。
  - 验收标准：三类实现均通过同一套验证脚本，并在结果中明确标记 implementation type。
- [x] 实现 Fortran、C++ 和 Rust 版本。
  - 验收标准：所有原生实现使用相同离散格式、精度、边界条件和迭代次数。
- [x] 建立统一验证脚本。
  - 验收标准：至少输出 `max_abs_error`、`relative_l2_error` 和 `checksum`。
- [x] 建立统一 benchmark runner。
  - 验收标准：能够重复运行各实现，排除初始化、编译和文件 I/O，输出 CSV。
- [x] 补充已实现主链路的中文阅读注释。
  - 验收标准：Python runner、Python 实现、共享验证/环境工具以及 C++、Fortran、Rust 原生实现的关键数据流、数组布局、边界条件、双缓冲和计时边界都有块级说明。

## 后续 benchmark

- [x] 实现 `scalar_advection2d` Python 最小闭环。
  - 验收标准：只计算 residual，不扩展为完整 CFD 求解器，并记录边界处理和数据布局。
  - 已完成：固定周期边界、一阶迎风 residual、确定性输入、Python reference、pure Python loop、NumPy、Numba、统一验证、benchmark runner、测试和文档。
- [x] 为 `scalar_advection2d` 追加 C++、Fortran 和 Rust 原生实现。
  - 验收标准：所有原生实现使用相同 residual、周期 ghost cells、精度、布局和 `--mode compute` / `--mode bench` CLI 协议。
  - 已完成：新增 C++、Fortran、Rust 源码和 README，并接入统一 Python runner 的显式原生执行参数。
- [x] 实现 `lbm_d2q9`。
  - 验收标准：至少包含 D2Q9、BGK collision、periodic boundary、pull 或 push streaming，并记录 MLUPS。
  - 已完成：固定 q-major `(9, ny, nx)` 布局、D2Q9 BGK collision、periodic pull streaming、确定性输入、Python reference、pure Python loop、NumPy、Numba、C++、Fortran、Rust、统一验证、benchmark runner、测试、文档和 all-language 结果 CSV。
- [x] 实现 `fwh_surface_integral`。
  - 验收标准：使用合成时间历程数据，覆盖 retarded time、线性插值和表面积分三重循环。
  - 已完成：新增合成 surface/observer/time-history 输入、Python reference、pure Python loop、NumPy、Numba、C++、Fortran、Rust、统一验证、benchmark runner、测试、文档，并可通过现有结果展示工具生成 SVG 图表。

## 结果展示

- [x] 规范结果目录结构。
  - 验收标准：`results/README.md` 说明 smoke、正式 benchmark、图表和汇总文件的分目录规则；`laplacian2d` 默认输出不再平铺到 `results/` 根目录。
- [x] 生成 Markdown 表格。
  - 验收标准：可以按 kernel、语言、实现类型和数据规模比较结果。
  - 已完成：新增 `common.results_display`，可从已有 CSV 生成 `results/summaries/latest.md`。
- [x] 生成图表。
  - 验收标准：至少包含 wall time、相对加速比和规模变化趋势。
  - 已完成：默认生成每个 kernel 的 `wall_time.svg`、`relative_speedup.svg` 和 `scale_trend.svg`。
- [x] 编写结果解释说明。
  - 验收标准：明确测试环境、数据布局、验证误差和不能外推的结论边界。
