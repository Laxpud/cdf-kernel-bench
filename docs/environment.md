# 环境记录

benchmark 结果必须和运行环境一起保存，否则不同机器、编译器或依赖版本之间的结果很难解释。

## 命令入口

当前项目使用 `uv` 管理 Python 虚拟环境。首次使用时在仓库根目录执行：

```bash
uv venv
uv pip install -e ".[dev]"
```

仓库包含 `.python-version`，用于让 `uv` 优先选择已验证的 Python 3.12。若本机没有可用的 Python 3.12，可以先执行 `uv python list` 查看本机和可下载版本。

创建环境后，使用 `.venv` 中的解释器采集环境：

```bash
.venv\Scripts\python.exe -m common.environment --pretty
```

安装项目后也可以在已激活的虚拟环境中使用：

```bash
cfd-kernel-env --pretty
```

该命令输出 JSON，适合作为 benchmark CSV 的补充元数据，或写入单独的环境记录文件。

## 当前字段

`common.environment` 当前记录：

- `system`：操作系统、发行版本和平台字符串；
- `cpu`：CPU 架构、处理器标识和逻辑核心数；
- `python`：Python 实现、版本和解释器路径；
- `python_dependencies`：`numpy` 和 `numba` 版本，缺失时记录为 `null`；
- `native_toolchains`：`gfortran`、`ifx`、`ifort`、`g++`、`clang++`、`cl`、`icx`、`icpx`、`icx-cl`、`dpcpp`、`rustc`、`cargo` 和 `rustup` 的路径与版本信息。

## 使用规则

- 每次正式 benchmark 前都应采集一次环境元数据。
- 采集命令应在实际运行 benchmark 的同一个终端中执行。若 Fortran 使用 Intel oneAPI，请先打开 oneAPI 专用终端，或先执行 `setvars.bat`。
- Python 依赖应以 `.venv` 中的版本为准，不要混用系统 Python 或 Codex bundled Python 的结果。
- 若某个编译器命令不可见，应保留 `path=null`，不要手工删除字段。
- 对 Windows 上的 `cl`、`icx` 和 `ifx`，还应确认 `link.exe` 以及对应运行时库在同一终端中可见；否则只能说明编译器前端可用，不能说明可以完成原生 benchmark 构建。
- 若结果使用了额外环境变量，例如 `RUSTFLAGS` 或线程数限制，应在对应 benchmark 结果中另外记录。
- 环境记录只能说明测试上下文，不能替代数值验证。
