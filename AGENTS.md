# AGENTS.md

## 项目目标

`cfd-kernel-bench` 用小型、独立、可验证的科学计算 kernel，对比 Fortran、C++、Rust、pure Python、NumPy、Numba 等实现方式在 CFD、LBM 和气动声学后处理相关场景中的性能、复杂度和可维护性。

本项目不实现完整 CFD、LBM 或 FW-H 求解器。

## 工作原则

- 保持每个 benchmark 的数学定义稳定；不要为了某种语言特性擅自改变算法、边界条件、精度或迭代次数。
- 先验证正确性，再记录性能；验证失败的实现不能进入正式性能对比。
- 不要过早引入 GPU、MPI、复杂 SIMD 或重型依赖；第一阶段优先完成 `laplacian2d` 的完整闭环。

## 常用入口

- `README.md`：英文项目入口。
- `docs/README.cn.md`：中文 README，应作为 `README.md` 的对应翻译版本。
- `TODO.md`：阶段任务和验收标准。
- `docs/`：中文技术文档。

## README 与技术文档分工

根目录 `README.md` 保持简洁，只回答：

- 这个项目适合做什么。
- 第一次使用需要准备什么环境。
- 如何通过 Git clone 或 GitHub ZIP 获取项目。
- 如何在 VS Code 中打开项目文件夹。
- 新手主要改哪些文件。
- 新手暂时不用动哪些文件。
- 去哪里看技术细节。
- 如何参与贡献。

如果后续支持 PDF、Word 或其他报告导出，再在 README 或 `docs/` 中说明导出方式。

实现细节、benchmark 设计、数据布局、结果解释和阶段分析放到 `docs/`。

## 语言规则

- 代码标识符、模块名、CLI 命令、终端输出、日志消息、异常消息和配置键使用英文。
- AI 代理新增或编辑代码注释、docstring、函数说明和复杂逻辑说明时，这些说明使用中文。
- 根目录 `README.md` 使用英文；其他面向用户的文档默认使用中文。修改 `README.md` 时，同步维护 `docs/README.cn.md`。

## 代码风格

- 所有编程语言都应遵循本语言常见格式规范和本项目已有风格。
- Python 代码遵循 PEP 8 格式规范和 PEP 257 docstring 规范。
- 本项目面向编程经验较少但愿意学习科学计算的读者。AI 代理新增或修改代码时，必须把“读者能否顺着代码读懂数据流、数组布局、边界条件和计时边界”作为验收标准之一。
- 新增或大幅修改的计算模块必须包含文件级说明，说明该文件负责什么、输入输出是什么、和 benchmark runner 或具体 kernel 的关系是什么。
- 公共类、公共函数、公共过程、公共模块和复杂的私有方法必须有中文说明，说明其职责、关键输入、输出以及重要副作用。
- 关键代码块前必须写简短中文块注释，尤其是输入生成、验证、计时、warm-up、双缓冲交换、数组布局转换、坐标到一维索引映射、边界条件处理、CLI 参数解析、原生进程调用和结果写出。
- 对 Fortran、C++、Rust 等非 Python 实现，也要在主流程、核心循环、内存布局和 benchmark 计时边界处补充中文注释，不能只给 Python 写说明。
- 避免逐行写只复述赋值或函数调用的噪声注释；注释应说明目的、数据流、假设或这样选择的原因。
- 如果一次改动让某个文件的逻辑更复杂，必须同步补充或更新注释；不要留下“代码能跑但新手读不懂”的实现。

## Benchmark 规则

- 每个 benchmark 都应包含输入生成、reference implementation、验证、计时和结果记录。
- Python 结果必须区分 `pure_python_loop`、`numpy_vectorized`、`numba_jit` 和 `python_native_binding`。
- 计时默认只覆盖核心 kernel；不要把初始化、编译、文件 I/O 或 Numba 首次 JIT 编译混入 kernel timing。
- 结果至少记录 language、implementation、compiler or runtime、compiler flags、precision、data layout、array size、num steps、validation error 和 timing result。
- 不要基于单个 benchmark 宣称某种语言普遍更快；结论必须限定在具体 kernel、规模、布局、编译器和硬件环境内。

## TODO 维护规则

- `TODO.md` 使用复选框记录进度。
- 完成或部分完成 `TODO.md` 中的事项时，在同一轮改动中同步更新对应主项和子项状态。
- 新增 TODO 时保持中文描述，写清目标、当前状态、建议实现或验收标准。
- 不要把已经完成的事项直接删除；优先保留完成记录，除非是在专门整理历史 TODO。

## Git 规则

- 完成一轮文件改动后，检查状态、运行适用测试，并提交本轮相关改动；用户明确要求暂不提交、只修改不提交或需要先人工检查时除外。
- 提交信息使用 Conventional Commits：

```text
type(scope): concise summary
```

- 使用清晰的 type，例如 `feat`、`fix`、`docs`、`test`、`refactor`、`style`、`build`、`ci` 或 `chore`。
- scope 能说明影响范围时添加简短 scope，例如 `docs`、`bench`、`kernel`、`python`、`cpp`、`fortran`、`rust` 或 `tests`。
- summary 使用英文祈使句，并保持具体；不要使用 `update files` 或 `misc changes` 这类笼统信息。
- 除非改动非常小，否则在提交正文中使用独立换行的 bullet 子条目概括主要改动、验证方式或迁移说明。
