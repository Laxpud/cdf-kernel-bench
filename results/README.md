# results

本目录保存本机生成的 benchmark 结果。CSV、图表和汇总文件默认属于本地运行产物，不应直接提交到版本库；版本库只保留这份目录约定说明。

推荐目录结构：

```text
results/
  README.md
  summaries/
  <kernel_name>/
    smoke/
    benchmarks/
    plots/
    summaries/
```

- `summaries/`：保存跨 kernel 汇总 Markdown，例如 `results/summaries/latest.md`。
- `smoke/`：保存小规模冒烟测试结果，只用于确认 runner、验证和原生可执行文件调用链可用，不作为正式性能结论。
- `benchmarks/`：保存正式重复计时结果。runner 默认写入 `results/<kernel_name>/benchmarks/latest.csv`，例如 `results/laplacian2d/benchmarks/latest.csv` 或 `results/scalar_advection2d/benchmarks/latest.csv`。
- `plots/`：保存由 CSV 生成的 SVG 图表，例如 wall time、相对加速比和规模变化趋势。
- `<kernel_name>/summaries/`：保存某个 kernel 的局部 Markdown 或其他摘要。

从已有 CSV 生成 Markdown 表格和图表：

```bash
.venv\Scripts\python.exe -m common.results_display --results-root results
```

默认会读取 `results/<kernel_name>/benchmarks/*.csv`，写出 `results/summaries/latest.md`，并为每个 kernel 写出：

```text
results/<kernel_name>/plots/wall_time.svg
results/<kernel_name>/plots/relative_speedup.svg
results/<kernel_name>/plots/scale_trend.svg
```

如果需要长期保留多次正式结果，文件名应包含可读场景信息，例如实现组合、网格规模、步数或日期；不要把所有结果平铺在 `results/` 根目录。
