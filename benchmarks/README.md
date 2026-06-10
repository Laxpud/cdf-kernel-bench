# Benchmark 入口

`benchmarks/` 用于放置统一的 benchmark runner、计时脚本和结果输出逻辑。

本目录不保存某个语言专属的 kernel 实现。每个 runner 应从 `kernels/` 读取对应 benchmark 的实现入口，并复用 `common/` 中的验证、计时和环境记录工具。

第一阶段计划围绕 `laplacian2d` 建立最小闭环：

- 生成确定性输入；
- 调用 reference implementation；
- 调用各语言或各实现类型的 kernel；
- 验证 `max_abs_error`、`relative_l2_error` 和 `checksum`；
- 重复计时，并将结果写入 CSV。

计时默认只覆盖核心 kernel，不应包含输入生成、文件 I/O、编译过程或 Numba 首次 JIT 编译。
