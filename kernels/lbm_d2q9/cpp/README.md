# `lbm_d2q9` C++ 实现

本目录保存 `lbm_d2q9` 的 C++20 原生实现。程序支持两种模式：

```text
--mode compute --nx N --ny M --steps S --output path
--mode bench --nx N --ny M --steps S --warmups W --runs R
```

`compute` 写出完整 q-major 分布函数，第一行是 `9 ny nx`，后续逐行写入 `float64` 值。`bench` 在进程内部计核心 D2Q9/BGK/pull-streaming 循环，并输出 `key=value` 字段供 Python runner 解析。
