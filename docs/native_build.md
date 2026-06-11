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
g++ -O3 -DNDEBUG -std=c++20 -o build/native/scalar_advection2d/cpp/scalar_advection2d kernels/scalar_advection2d/cpp/scalar_advection2d.cpp
g++ -O3 -DNDEBUG -std=c++20 -o build/native/lbm_d2q9/cpp/lbm_d2q9 kernels/lbm_d2q9/cpp/lbm_d2q9.cpp
g++ -O3 -DNDEBUG -std=c++20 -o build/native/fwh_surface_integral/cpp/fwh_surface_integral kernels/fwh_surface_integral/cpp/fwh_surface_integral.cpp
```

也可以使用 `clang++`。如果使用 `-march=native`、链接外部库或启用平台相关选项，必须在结果中记录完整 `compiler_flags`。

Windows 上可以使用 MSVC `cl`：

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
cl /nologo /utf-8 /std:c++20 /EHsc /O2 /DNDEBUG kernels\laplacian2d\cpp\laplacian2d.cpp /Fe:build\native\laplacian2d\cpp\laplacian2d.exe /Fo:build\native\laplacian2d\cpp\laplacian2d.obj
cl /nologo /utf-8 /std:c++20 /EHsc /O2 /DNDEBUG kernels\scalar_advection2d\cpp\scalar_advection2d.cpp /Fe:build\native\scalar_advection2d\cpp\scalar_advection2d.exe /Fo:build\native\scalar_advection2d\cpp\scalar_advection2d.obj
cl /nologo /utf-8 /std:c++20 /EHsc /O2 /DNDEBUG kernels\lbm_d2q9\cpp\lbm_d2q9.cpp /Fe:build\native\lbm_d2q9\cpp\lbm_d2q9.exe /Fo:build\native\lbm_d2q9\cpp\lbm_d2q9.obj
cl /nologo /utf-8 /std:c++20 /EHsc /O2 /DNDEBUG kernels\fwh_surface_integral\cpp\fwh_surface_integral.cpp /Fe:build\native\fwh_surface_integral\cpp\fwh_surface_integral.exe /Fo:build\native\fwh_surface_integral\cpp\fwh_surface_integral.obj
```

若使用 Intel oneAPI C++ `icx`，需要同时具备 MSVC linker 环境和 oneAPI 运行时库路径。推荐先初始化 MSVC，再初始化 oneAPI：

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64
icx /nologo /utf-8 /std:c++20 /EHsc /O2 /DNDEBUG kernels\laplacian2d\cpp\laplacian2d.cpp /Fe:build\native\laplacian2d\cpp\laplacian2d.exe /Fo:build\native\laplacian2d\cpp\laplacian2d.obj
icx /nologo /utf-8 /std:c++20 /EHsc /O2 /DNDEBUG kernels\scalar_advection2d\cpp\scalar_advection2d.cpp /Fe:build\native\scalar_advection2d\cpp\scalar_advection2d.exe /Fo:build\native\scalar_advection2d\cpp\scalar_advection2d.obj
icx /nologo /utf-8 /std:c++20 /EHsc /O2 /DNDEBUG kernels\lbm_d2q9\cpp\lbm_d2q9.cpp /Fe:build\native\lbm_d2q9\cpp\lbm_d2q9.exe /Fo:build\native\lbm_d2q9\cpp\lbm_d2q9.obj
icx /nologo /utf-8 /std:c++20 /EHsc /O2 /DNDEBUG kernels\fwh_surface_integral\cpp\fwh_surface_integral.cpp /Fe:build\native\fwh_surface_integral\cpp\fwh_surface_integral.exe /Fo:build\native\fwh_surface_integral\cpp\fwh_surface_integral.obj
```

## Fortran

第一阶段 Fortran 推荐将 `gfortran` 作为开源可复现基线，但本项目不强制要求本机必须安装 `gfortran`。如果机器上已有 Intel oneAPI Fortran，可以使用 `ifx`；旧项目或历史对比也可以记录 `ifort`。

`gfortran` 基线 flags：

```bash
gfortran -O3 -o build/native/laplacian2d/fortran/laplacian2d kernels/laplacian2d/fortran/laplacian2d.f90
gfortran -O3 -o build/native/scalar_advection2d/fortran/scalar_advection2d kernels/scalar_advection2d/fortran/scalar_advection2d.f90
gfortran -O3 -o build/native/lbm_d2q9/fortran/lbm_d2q9 kernels/lbm_d2q9/fortran/lbm_d2q9.f90
gfortran -O3 -o build/native/fwh_surface_integral/fortran/fwh_surface_integral kernels/fwh_surface_integral/fortran/fwh_surface_integral.f90
```

Windows + Intel oneAPI 推荐在 oneAPI 专用终端中构建，或先初始化环境：

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64
ifx /O2 /nologo kernels\laplacian2d\fortran\laplacian2d.f90 /exe:build\native\laplacian2d\fortran\laplacian2d.exe
ifx /O2 /nologo kernels\scalar_advection2d\fortran\scalar_advection2d.f90 /exe:build\native\scalar_advection2d\fortran\scalar_advection2d.exe
ifx /O2 /nologo kernels\lbm_d2q9\fortran\lbm_d2q9.f90 /exe:build\native\lbm_d2q9\fortran\lbm_d2q9.exe
ifx /O2 /nologo kernels\fwh_surface_integral\fortran\fwh_surface_integral.f90 /exe:build\native\fwh_surface_integral\fortran\fwh_surface_integral.exe
```

使用 `ifx` 时必须确认同一个终端里能找到 Microsoft linker `link.exe` 和 Intel Fortran 运行时库。`ifx --version` 能输出版本只说明编译器前端可见，不等于可以完成可执行文件链接。若只运行 `ifx /c file.f90` 成功但链接失败，应先修复 Visual Studio Build Tools 或 oneAPI 专用终端环境，再记录正式 benchmark。

如果后续需要预处理、模块目录或额外优化选项，应记录完整命令，并确保输出仍通过同一套验证脚本。

## Rust

第一阶段 Rust 使用 stable toolchain 和 release profile：

```bash
cargo build --release --manifest-path kernels/laplacian2d/rust/Cargo.toml --target-dir build/native/laplacian2d/rust
cargo build --release --manifest-path kernels/scalar_advection2d/rust/Cargo.toml --target-dir build/native/scalar_advection2d/rust
cargo build --release --manifest-path kernels/lbm_d2q9/rust/Cargo.toml --target-dir build/native/lbm_d2q9/rust
cargo build --release --manifest-path kernels/fwh_surface_integral/rust/Cargo.toml --target-dir build/native/fwh_surface_integral/rust
```

构建后的可执行文件位于：

```text
build/native/laplacian2d/rust/release/laplacian2d.exe
build/native/scalar_advection2d/rust/release/scalar_advection2d.exe
build/native/lbm_d2q9/rust/release/lbm_d2q9.exe
build/native/fwh_surface_integral/rust/release/fwh_surface_integral.exe
```

Linux 或 macOS 上通常没有 `.exe` 后缀。不要直接使用 Cargo 默认的 `kernels/laplacian2d/rust/target/` 作为正式 benchmark 产物目录；该默认目录只适合临时开发检查。

Rust 结果至少记录 `rustc --version`、`cargo --version` 和 release profile 中影响优化的设置。若调整 `RUSTFLAGS` 或 `Cargo.toml` profile，应同步写入结果元数据。

Windows 上如果 `cargo` 不在当前 PATH，但已安装到用户目录，可以临时使用完整路径：

```bat
"C:\Users\YangFan\.cargo\bin\cargo.exe" build --release --manifest-path kernels\laplacian2d\rust\Cargo.toml --target-dir build\native\laplacian2d\rust
"C:\Users\YangFan\.cargo\bin\cargo.exe" build --release --manifest-path kernels\scalar_advection2d\rust\Cargo.toml --target-dir build\native\scalar_advection2d\rust
"C:\Users\YangFan\.cargo\bin\cargo.exe" build --release --manifest-path kernels\lbm_d2q9\rust\Cargo.toml --target-dir build\native\lbm_d2q9\rust
"C:\Users\YangFan\.cargo\bin\cargo.exe" build --release --manifest-path kernels\fwh_surface_integral\rust\Cargo.toml --target-dir build\native\fwh_surface_integral\rust
```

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

## 原生 CLI 约定

`laplacian2d`、`scalar_advection2d`、`lbm_d2q9` 和 `fwh_surface_integral` 的 C++、Fortran 和 Rust 实现都支持相同的命令行形态。二维网格类 kernel 使用：

```text
--mode compute --nx N --ny M --steps S --output path
--mode bench --nx N --ny M --steps S --warmups W --runs R
```

`fwh_surface_integral` 使用 surface/observer/time 参数：

```text
--mode compute --faces F --observers O --times T --steps S --output path
--mode bench --faces F --observers O --times T --steps S --warmups W --runs R
```

`compute` 模式用于验证，输出文本矩阵或分布函数。`laplacian2d` 和 `scalar_advection2d` 的第一行是：

```text
ny nx
```

后续按 row-major flat 顺序逐行写出 `float64` 数值。Python runner 读取该文件并与 Python reference 比较。

`lbm_d2q9` 输出完整 D2Q9 分布函数，第一行是：

```text
9 ny nx
```

后续按 q-major flat 顺序逐行写出 `float64` 数值。Python runner 读取该文件并 reshape 成 `(9, ny, nx)` 后与 Python reference 比较。

`fwh_surface_integral` 输出 observer-time 信号，第一行是：

```text
num_observers num_time_samples
```

后续按 observer-major row-major 顺序逐行写出 `float64` 数值。Python runner 读取该文件并 reshape 成 `(num_observers, num_time_samples)` 后与 Python reference 比较。

`bench` 模式由原生程序内部计时，只输出 `key=value` 行。Python runner 解析这些 timing 字段，并用单独的 `compute` 模式结果完成验证。这样可以避免把 Python 进程启动、文件 I/O 或结果解析混入原生 kernel timing。

## 本机环境检查记录

2026-06-10 在当前 Windows 机器的 Codex shell 中检查：

- Python：项目改用 `uv` 创建 `.venv`；当前 `.venv` 使用 CPython `3.12.12`，可导入 `numpy 2.4.6`、`numba 0.65.1` 和 `pytest 9.0.3`。Codex bundled Python 为 `3.12.13`，可导入 `numpy 2.3.5`，当前缺少 `numba`；系统 `C:\Python314\python.exe` 为 `3.14.4`，可导入 `numpy`，当前也缺少 `numba`。
- C++：普通 PATH 中未直接发现 `g++`、`clang++`、`cl` 或 `icx`；`vcvars64.bat` 初始化后，MSVC `cl` 可以编译并运行 hello 程序。
- Intel C++：已发现 `icx 2026.0.0`；只执行 oneAPI `setvars.bat` 时找不到 MSVC 标准库头文件；只执行 `vcvars64.bat` 时会缺少 `libircmt.lib`；按 `vcvars64.bat` 后接 `setvars.bat` 的顺序初始化后，`icx` 可以编译并运行 hello 程序。
- Fortran：普通 PATH 中未直接发现 `gfortran`、`ifx` 或 `ifort`；已发现 `ifx 2026.0.0`；只执行 oneAPI `setvars.bat` 时链接找不到 `link.exe`；只执行 `vcvars64.bat` 时链接缺少 `ifconsol.lib`；按 `vcvars64.bat` 后接 `setvars.bat` 的顺序初始化后，`ifx` 可以编译并运行 hello 程序。
- Rust：普通 Codex PATH 中未直接发现 `rustc` 或 `cargo`，但 `C:\Users\YangFan\.cargo\bin` 下的 `rustc 1.96.0` 和 `cargo 1.96.0` 可以运行；`rustc` 直接编译运行 hello 成功，`cargo build --release --offline --target-dir build/native/laplacian2d/rust` 也成功。

因此，本机不需要为了第一阶段额外安装 `gfortran` 或 GNU C++。正式运行原生 benchmark 时，应从对应工具链终端启动，或先显式初始化环境，并保存同一终端下的环境记录。
