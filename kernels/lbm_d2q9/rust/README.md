# `lbm_d2q9` Rust 实现

本目录保存 `lbm_d2q9` 的 Rust stable 原生实现。程序没有外部 crate 依赖，使用 release profile 运行正式 benchmark。

构建示例：

```bash
cargo build --release --manifest-path kernels/lbm_d2q9/rust/Cargo.toml --target-dir build/native/lbm_d2q9/rust
```

构建后的可执行文件通常位于 `build/native/lbm_d2q9/rust/release/lbm_d2q9.exe`。
