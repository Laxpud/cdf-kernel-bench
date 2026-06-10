# 结果记录与解释

## 推荐结果字段

每条 benchmark 结果建议至少包含：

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

如果同一次运行包含多个重复样本，还应记录 repeated runs 的统计口径，例如最小值、中位数或平均值。

## 吞吐量指标

不同 benchmark 可以使用不同吞吐量指标：

- `laplacian2d`：可使用 `MCells/s` 或 `MDOF/s`。
- `scalar_advection2d`：可使用 `MCells/s` 或 residual evaluations per second。
- `lbm_d2q9`：推荐使用 `MLUPS`，即 million lattice updates per second。
- `fwh_surface_integral`：可使用 surface integral evaluations per second。

吞吐量定义必须在结果文档中写清楚，避免不同 benchmark 之间被误比较。

## 输出格式

推荐优先输出机器可读结果，再生成展示材料：

- CSV：适合后续绘图和表格处理；
- JSON：适合保留嵌套环境信息；
- Markdown table：适合在文档和 README 中展示少量结果；
- PNG plots：适合展示趋势、加速比和布局对比。

第一阶段只需要 CSV。绘图和 Markdown 汇总可以等结果字段稳定后再添加。

## 结果目录约定

结果目录按 kernel 和运行类型分组，避免把临时验证、正式重复计时和图表产物混在同一层：

```text
results/
  README.md
  <kernel_name>/
    smoke/
    benchmarks/
    plots/
    summaries/
```

- `smoke/`：保存小规模冒烟测试结果，只用于确认实现链路和验证逻辑可用，不作为正式性能结论。
- `benchmarks/`：保存正式 repeated timing 结果。`laplacian2d` runner 默认写入 `results/laplacian2d/benchmarks/latest.csv`。
- `plots/`：保存由结果 CSV 生成的图表。
- `summaries/`：保存由原始结果整理出的 Markdown 或其他摘要。

需要保留多次运行时，文件名应写清实现组合、数据规模、步数或日期等场景信息。不要把所有 CSV 平铺在 `results/` 根目录。

当前 `laplacian2d` 和 `scalar_advection2d` runner 写出的 CSV 字段为：

```text
kernel_name
language
implementation
compiler_or_runtime
compiler_flags
precision
data_layout
array_size
num_steps
max_abs_error
relative_l2_error
checksum
runs
wall_time_seconds
time_per_step_seconds
throughput_mcells_per_second
validation_passed
```

`laplacian2d` 的 throughput 使用每秒百万内部网格点更新数：

```text
throughput_mcells_per_second =
    (nx - 2) * (ny - 2) * num_steps / wall_time_seconds / 1e6
```

`scalar_advection2d` 的 throughput 使用每秒百万 residual cell 计算数：

```text
throughput_mcells_per_second =
    nx * ny * num_steps / wall_time_seconds / 1e6
```

验证失败时，runner 会保留误差与 checksum 字段，但不写入正式 `wall_time_seconds`、`time_per_step_seconds` 和 `throughput_mcells_per_second`。

## 图表建议

后续可以生成：

- 不同语言和实现类型的 wall time 对比；
- 相对加速比；
- 不同数据规模下的性能变化；
- pure Python、NumPy、Numba 对比；
- Fortran、C++、Rust 原生实现对比；
- `lbm_d2q9` 中 AoS/SoA 和 pull/push 对比。

图表标题和说明必须写明测试环境、数据规模、精度、数据布局和是否通过验证。

## 解释边界

不要基于单个 benchmark 得出某种语言“总是更快”的结论。合理的表述应限定在具体 kernel、数据规模、实现方式、编译器和硬件环境内。

如果结果差异很小，应优先检查计时噪声、CPU 频率波动、后台负载、编译选项和内存布局，而不是立刻归因于语言本身。

如果某个实现验证失败，对应计时只能作为调试线索，不能进入正式性能对比。
