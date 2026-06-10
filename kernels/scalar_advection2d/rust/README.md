# `scalar_advection2d` Rust 实现

本目录保存 `scalar_advection2d` 的 Rust stable 实现。

当前实现文件：

```text
Cargo.toml
src/main.rs
```

基准构建方式记录在 [docs/native_build.md](../../../docs/native_build.md)。第一阶段默认使用 `cargo build --release --target-dir build/native/scalar_advection2d/rust`，并在结果中记录 `rustc`、`cargo` 和 release profile 相关设置。

不要把 Cargo 默认生成的 `target/` 目录作为正式 benchmark 产物位置；正式构建应和 C++、Fortran 一样放到仓库根目录下的 `build/native/`。

可执行文件支持：

```text
--mode compute --nx N --ny M --steps S --output path
--mode bench --nx N --ny M --steps S --warmups W --runs R
```
