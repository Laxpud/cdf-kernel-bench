# 项目可行性分析

## 总体判断

`PROJECT_PLAN.md` 的总体方向可行：用小型科学计算 kernel 比较 Fortran、C++、Rust、pure Python、NumPy 和 Numba，能够避开完整求解器的复杂度，同时保留 CFD 相关计算的主要性能特征。

真正的风险不在单个 kernel 的数学难度，而在范围膨胀。若第一版同时推进四个 benchmark、六类实现、统一 runner、绘图和完整结果文档，项目很容易在骨架尚未稳定时积累大量不一致实现。

因此第一阶段应只围绕 `laplacian2d` 建立最小可行闭环。

## 可行部分

- `laplacian2d` 足够简单，适合作为项目模板。它能覆盖 stencil 访问、数组布局、边界处理、验证和计时等基础问题。
- `lbm_d2q9` 很适合作为第二阶段核心 benchmark。它有明确的 MLUPS 指标，也能体现 streaming 与数据布局对性能的影响。
- `scalar_advection2d` 可代表传统 CFD residual 计算，但应限制为 residual kernel，不应扩展成时间推进求解器。
- `fwh_surface_integral` 可代表气动声学后处理，但第一版应使用合成数据，避免真实 FW-H 数据格式和复杂几何带来的额外负担。
- pure Python、NumPy、Numba、Fortran、C++、Rust 的比较有价值，但必须明确 implementation type，不能把所有 Python 结果混成一个类别。

## 主要风险

- 算法不一致：不同语言版本如果边界条件、循环范围或精度不同，性能对比会失去意义。
- 计时边界不清：如果把初始化、编译、JIT 首次编译或文件 I/O 计入 kernel 时间，结果会误导读者。
- 数据布局不清：尤其是 LBM，`f[q, i, j]` 与 `f[i, j, q]` 的 cache 行为差异很大，必须记录。
- 环境不可复现：编译器、优化选项、BLAS、CPU 架构和 Python 依赖版本都会影响结果。
- 过早优化：在验证和结果记录稳定前加入 OpenMP、MPI、CUDA 或复杂 SIMD 优化，会让问题变得难以定位。

## 推荐阶段划分

第一阶段只做 `laplacian2d`：

- 定义数学形式、边界条件、输入规模和误差阈值；
- 提供 Python reference version；
- 实现 pure Python loop、NumPy、Numba、Fortran、C++ 和 Rust；
- 建立统一验证脚本；
- 建立统一 benchmark runner；
- 输出 CSV，并记录环境、实现类型、数据布局、精度和误差。

第二阶段做 `lbm_d2q9`：

- 先选定一种 streaming 方式和一种布局；
- 验证流程稳定后，再比较 pull/push 和 SoA/AoS；
- 使用 MLUPS 作为主要吞吐量指标。

第三阶段加入 `scalar_advection2d` 和 `fwh_surface_integral`：

- 保持 kernel 级别，不扩展成完整求解器；
- 每个新增 benchmark 都复用第一阶段的验证、计时和结果记录约定。

## 第一阶段完成标准

第一阶段只有在以下条件满足时才算完成：

- 所有实现输出通过同一套数值验证；
- benchmark runner 可以一键运行已启用实现；
- 结果保存为 CSV；
- 结果包含编译器或运行时、实现类型、精度、数据规模、迭代次数、验证误差和计时结果；
- README 和中文技术文档能说明如何复现实验。
