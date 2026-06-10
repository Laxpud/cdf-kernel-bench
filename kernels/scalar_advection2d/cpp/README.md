# `scalar_advection2d` C++ 实现

本目录保存 `scalar_advection2d` 的 C++20 实现。

当前实现文件：

```text
scalar_advection2d.cpp
```

基准构建方式记录在 [docs/native_build.md](../../../docs/native_build.md)。第一阶段默认使用 `-O3 -DNDEBUG -std=c++20`，如使用 `-march=native` 或其他平台相关选项，必须在结果中记录完整 flags。

可执行文件支持：

```text
--mode compute --nx N --ny M --steps S --output path
--mode bench --nx N --ny M --steps S --warmups W --runs R
```
