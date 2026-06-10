# 通用工具

`common/` 保存跨 benchmark 复用的工具代码，例如：

- 环境元数据采集；
- 数值误差计算；
- 计时辅助函数；
- CSV/JSON 结果记录；
- 各语言实现共享的 schema 定义。

当前已提供：

- `common.environment`：采集 CPU、操作系统、Python 依赖和原生工具链版本；
- `common.validation`：计算 `max_abs_error`、`relative_l2_error` 和 `checksum`。

新增工具时应保持职责小而清晰。不要在这里放置某个特定 kernel 的数学定义或语言专属优化。
