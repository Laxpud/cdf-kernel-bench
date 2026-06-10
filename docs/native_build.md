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

第一阶段 Fortran 推荐使用 `gfortran`，基线 flags：

```bash
gfortran -O3 -o build/native/laplacian2d/fortran/laplacian2d kernels/laplacian2d/fortran/laplacian2d.f90
```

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
