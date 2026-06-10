# 原生语言构建入口

本项目第一阶段不引入统一的大型构建系统。C++、Fortran 和 Rust 先各自使用本语言常见入口，benchmark runner 只记录产物路径、编译器版本和完整 flags。

所有原生实现必须使用与文档一致的数学定义、边界条件、精度、数组规模和迭代次数。构建方式不能成为改变算法的理由。

## 输出目录

建议将本地构建产物放在：

```text
build/native/<kernel_name>/<language>/
```

`build/` 属于本地生成目录，不提交到 Git。

## C++

第一阶段 C++ 使用 C++20，推荐可复现基线 flags：

```bash
g++ -O3 -DNDEBUG -std=c++20 -o build/native/laplacian2d/cpp/laplacian2d kernels/laplacian2d/cpp/laplacian2d.cpp
```

也可以使用 `clang++`。如果使用 `-march=native`、链接外部库或启用平台相关选项，必须在结果中记录完整 `compiler_flags`。

## Fortran

第一阶段 Fortran 推荐将 `gfortran` 作为开源可复现基线，但本项目不强制要求本机必须安装 `gfortran`。如果机器上已有 Intel oneAPI Fortran，可以使用 `ifx`；旧项目或历史对比也可以记录 `ifort`。

`gfortran` 基线 flags：

```bash
gfortran -O3 -o build/native/laplacian2d/fortran/laplacian2d kernels/laplacian2d/fortran/laplacian2d.f90
```

Windows + Intel oneAPI 推荐在 oneAPI 专用终端中构建，或先初始化环境：

```bat
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64
ifx /O2 /nologo kernels\laplacian2d\fortran\laplacian2d.f90 /exe:build\native\laplacian2d\fortran\laplacian2d.exe
```

使用 `ifx` 时必须确认同一个终端里能找到 Microsoft linker `link.exe`。`ifx --version` 能输出版本只说明编译器前端可见，不等于可以完成可执行文件链接。若只运行 `ifx /c file.f90` 成功但链接失败，应先修复 Visual Studio Build Tools 或 oneAPI 专用终端环境，再记录正式 benchmark。

如果后续需要预处理、模块目录或额外优化选项，应记录完整命令，并确保输出仍通过同一套验证脚本。

## Rust

第一阶段 Rust 使用 stable toolchain 和 release profile：

```bash
cargo build --release --manifest-path kernels/laplacian2d/rust/Cargo.toml
```

Rust 结果至少记录 `rustc --version`、`cargo --version` 和 release profile 中影响优化的设置。若调整 `RUSTFLAGS` 或 `Cargo.toml` profile，应同步写入结果元数据。

## 可复现要求

每条原生 benchmark 结果至少应记录：

```text
language
implementation
compiler_or_runtime
compiler_flags
precision
data_layout
array_size
num_steps
validation_error
wall_time
```

不要只记录“C++”或“Rust”这样的语言名称；必须能看出具体编译器、版本和优化选项。

## 本机 Intel oneAPI 检查记录

2026-06-10 在当前 Windows 机器的 Codex shell 中检查：

- 普通 PATH 中未直接发现 `ifx`；
- 已发现 `C:\Program Files (x86)\Intel\oneAPI\compiler\2026.0\bin\ifx.exe`，版本输出为 `ifx (IFX) 2026.0.0 20260331`；
- 调用 `setvars.bat` 后，`ifx /c` 可以把简单 Fortran 源文件编译为 `.obj`；
- 当前 Codex shell 未配置 Visual Studio command-line linker，完整链接失败，错误为找不到 `link.exe`。

因此，本机不需要为了第一阶段额外安装 `gfortran`；使用 `ifx` 即可。但正式运行 Fortran benchmark 时，应从 oneAPI 专用终端或已配置 Visual Studio Build Tools 的终端启动，并保存对应环境记录。
