# `lbm_d2q9` Fortran 实现

本目录保存 `lbm_d2q9` 的 Fortran 原生实现。虽然 Fortran 默认列主序，本实现仍显式使用 q-major 一维数组：

```text
index = q * ny * nx + j * nx + i
```

这样输出能与 Python、C++ 和 Rust 逐点对齐。程序支持与其他原生实现相同的 `compute` 和 `bench` CLI 协议。
