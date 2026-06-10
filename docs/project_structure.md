# 项目结构

本项目采用小而明确的目录结构，避免在 benchmark 骨架尚未稳定时提前引入复杂工程系统。

## 根目录

- `README.md`：英文项目入口，只保留项目定位、首次使用、主要目录和贡献规则。
- `docs/README.cn.md`：中文 README，应与根目录 `README.md` 保持结构对应。
- `TODO.md`：阶段任务和验收标准，使用复选框记录进度。
- `pyproject.toml`：Python 项目配置、运行依赖和命令行入口。
- `.python-version`：`uv` 创建虚拟环境时优先使用的 Python 版本。
- `.gitignore`：忽略本地虚拟环境、构建产物、缓存和结果文件。

## `benchmarks/`

`benchmarks/` 保存统一 benchmark runner 和计时入口。

runner 的职责是组织输入、调用实现、执行验证、重复计时并写出结果。它不应保存某个语言专属 kernel，也不应把输入生成、文件 I/O、编译或首次 JIT 编译混入 kernel timing。

当前已有 `benchmarks.laplacian2d` 和 `benchmarks.scalar_advection2d`，都提供 `validate` 和 `bench` 两个子命令。

## `common/`

`common/` 保存跨 benchmark 复用的工具，例如环境记录、误差计算、计时辅助和结果 schema。

当前已提供 `common.environment`，可输出 CPU、操作系统、Python、Python 依赖和原生工具链版本。`common.validation` 提供 `max_abs_error`、`relative_l2_error` 和 `checksum` 的通用计算。后续新增工具应保持与具体 kernel 解耦。

## `kernels/`

`kernels/` 保存每个 benchmark 的数学定义和各语言实现。推荐每个 kernel 使用以下结构：

```text
kernels/
  <kernel_name>/
    README.md
    python/
    cpp/
    fortran/
    rust/
```

`<kernel_name>/README.md` 是该 kernel 的定义源，应说明数学形式、边界条件、输入规模、精度、数据布局、迭代次数和误差阈值。语言子目录只能实现同一份定义。

## `docs/`

`docs/` 保存中文技术文档，包括 benchmark 设计、数据布局、环境记录、原生构建、结果解释和阶段分析。

根目录 README 不展开实现细节；需要解释实验设计或可复现要求时，应新增或更新 `docs/` 下的技术文档。

## `results/`

`results/` 保存本地生成的 benchmark CSV、图表和汇总文件。结果文件默认不提交到版本库，只保留 `results/README.md` 说明目录约定。

结果应按 `<kernel_name>/<run_type>/` 分组，例如 `results/laplacian2d/smoke/` 和 `results/laplacian2d/benchmarks/`，不要把不同用途的 CSV 平铺在 `results/` 根目录。

## `tests/`

`tests/` 保存自动化检查。第一阶段优先测试通用工具和验证逻辑；具体 kernel 完成后，再补充同一输入下不同实现的一致性测试。
