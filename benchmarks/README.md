# Benchmark 入口

`benchmarks/` 用于放置统一的 benchmark runner、计时脚本和结果输出逻辑。

本目录不保存某个语言专属的 kernel 实现。每个 runner 应从 `kernels/` 读取对应 benchmark 的实现入口，并复用 `common/` 中的验证、计时和环境记录工具。

当前已围绕 `laplacian2d`、`scalar_advection2d` 和 `lbm_d2q9` 建立验证、计时和结果记录闭环：

- 生成确定性输入；
- 调用 reference implementation；
- 调用各语言或各实现类型的 kernel；
- 验证 `max_abs_error`、`relative_l2_error` 和 `checksum`；
- 重复计时，并将结果写入 CSV。

可运行入口：

```bash
.venv\Scripts\python.exe -m benchmarks.laplacian2d validate --nx 64 --ny 48 --steps 3
.venv\Scripts\python.exe -m benchmarks.laplacian2d bench --nx 512 --ny 512 --steps 20 --runs 5
.venv\Scripts\python.exe -m benchmarks.scalar_advection2d validate --nx 64 --ny 48 --steps 3
.venv\Scripts\python.exe -m benchmarks.scalar_advection2d bench --nx 512 --ny 512 --steps 20 --runs 5
.venv\Scripts\python.exe -m benchmarks.lbm_d2q9 validate --nx 32 --ny 24 --steps 3
.venv\Scripts\python.exe -m benchmarks.lbm_d2q9 bench --nx 128 --ny 128 --steps 20 --runs 5
```

默认结果写入 `results/<kernel_name>/benchmarks/latest.csv`。小规模 smoke 结果和正式 benchmark 结果应分目录保存，具体约定见 `results/README.md`。

计时默认只覆盖核心 kernel，不应包含输入生成、文件 I/O、编译过程或 Numba 首次 JIT 编译。
