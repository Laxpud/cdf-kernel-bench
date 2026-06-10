# cfd-kernel-bench 中文文档

`cfd-kernel-bench` 是一个面向 CFD 相关科学计算的轻量级 benchmark 项目。它关注小型、独立、可验证的计算核，而不是完整 CFD、LBM 或 FW-H 求解器。

根目录 `README.md` 使用英文，适合作为 GitHub 首页和第一次访问入口。本目录下的文档使用中文，用于记录更具体的设计约束、技术细节和阶段规划。

## 项目目标

本项目希望回答：

- Fortran、C++、Rust 在典型科学计算循环中的性能差异如何；
- pure Python loop 的瓶颈在哪里；
- NumPy、Numba 等 Python 加速方式适合哪些计算结构；
- Python 调用底层高性能实现时，主要开销来自哪里；
- 对 CFD、LBM 和气动声学后处理任务，不同语言在性能、复杂度和维护性上各有什么取舍。

性能结论必须基于相同数学定义、相同验证规则和明确记录的运行环境。

## 计划中的 benchmark

- `laplacian2d`：二维 Laplacian stencil，用于搭建第一版完整流程。
- `scalar_advection2d`：二维标量对流 residual，代表传统 CFD stencil 与 flux 计算。
- `lbm_d2q9`：D2Q9 BGK LBM collision-streaming kernel，代表规则网格主计算负载。
- `fwh_surface_integral`：简化 retarded-time surface integral，代表气动声学后处理三重循环。

第一阶段应优先完成 `laplacian2d` 的完整闭环，再复制结构到其他 benchmark。

## 文档索引

- [可行性分析](feasibility.md)：分析 `PROJECT_PLAN.md` 的可行性、风险和阶段建议。
- [Benchmark 设计](benchmark_design.md)：说明 benchmark 范围、验证、计时和四类 kernel 的设计边界。
- [数据布局](data_layout.md)：说明 SoA/AoS、行主序/列主序和 LBM 布局记录要求。
- [结果说明](results_notes.md)：说明结果字段、输出格式、图表建议和性能结论边界。
- [待办清单](../TODO.md)：记录当前阶段任务、状态和验收标准。

## 新手应该先看什么

第一次阅读建议按以下顺序：

1. 根目录 `README.md`，了解项目做什么和不做什么。
2. 本文档，了解中文技术文档入口。
3. `TODO.md`，了解当前推荐开发顺序。
4. `docs/feasibility.md`，理解为什么第一阶段应收敛到 `laplacian2d`。
5. `docs/benchmark_design.md`，确认后续实现不能随意改变数学定义和计时边界。

## 运行与导出状态

当前仓库还没有可运行的 benchmark 命令，也没有 PDF 或 Word 导出脚本。后续如果加入文档构建能力，应在这里记录具体命令、依赖和输出位置。
