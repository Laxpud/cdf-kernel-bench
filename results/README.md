# results

本目录保存本机生成的 benchmark 结果。CSV、图表和汇总文件默认属于本地运行产物，不应直接提交到版本库；版本库只保留这份目录约定说明。

推荐目录结构：

```text
results/
  README.md
  <kernel_name>/
    smoke/
    benchmarks/
    plots/
    summaries/
```

- `smoke/`：保存小规模冒烟测试结果，只用于确认 runner、验证和原生可执行文件调用链可用，不作为正式性能结论。
- `benchmarks/`：保存正式重复计时结果。runner 默认写入 `results/<kernel_name>/benchmarks/latest.csv`，例如 `results/laplacian2d/benchmarks/latest.csv` 或 `results/scalar_advection2d/benchmarks/latest.csv`。
- `plots/`：保存后续由 CSV 生成的图片。
- `summaries/`：保存后续由原始结果整理出的 Markdown 或其他摘要。

如果需要长期保留多次正式结果，文件名应包含可读场景信息，例如实现组合、网格规模、步数或日期；不要把所有结果平铺在 `results/` 根目录。
