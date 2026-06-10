# `laplacian2d` Rust 实现

本目录保存 `laplacian2d` 的 Rust stable 实现。

当前实现文件：

```text
Cargo.toml
src/main.rs
```

基准构建方式记录在 [docs/native_build.md](../../../docs/native_build.md)。第一阶段默认使用 `cargo build --release`，并在结果中记录 `rustc`、`cargo` 和 release profile 相关设置。

可执行文件支持：

```text
--mode compute --nx N --ny M --steps S --output path
--mode bench --nx N --ny M --steps S --warmups W --runs R
```
