# 通用工具

`common/` 保存跨 benchmark 复用的工具代码，例如：

- 环境元数据采集；
- 数值误差计算；
- 计时辅助函数；
- CSV/JSON 结果记录；
- 各语言实现共享的 schema 定义。

当前已提供：

- `common.environment`：采集 CPU、操作系统、Python 依赖和原生工具链版本；
- `common.validation`：计算 `max_abs_error`、`relative_l2_error` 和 `checksum`；
- `common.results_display`：从 runner 写出的 CSV 生成 Markdown 汇总表和 SVG 图表。

结果展示工具只读取已有 CSV，不运行 kernel，也不改变验证、计时或结果记录规则：

```bash
.venv\Scripts\python.exe -m common.results_display --results-root results
```

新增工具时应保持职责小而清晰。不要在这里放置某个特定 kernel 的数学定义或语言专属优化。
