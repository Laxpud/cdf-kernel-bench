# `scalar_advection2d` Fortran 实现

本目录保存 `scalar_advection2d` 的 Fortran 实现。

当前实现文件：

```text
scalar_advection2d.f90
```

基准构建方式记录在 [docs/native_build.md](../../../docs/native_build.md)。第一阶段默认使用 `gfortran -O3` 作为可复现基线；如启用额外优化选项，必须在结果中记录完整 flags。

可执行文件支持：

```text
--mode compute --nx N --ny M --steps S --output path
--mode bench --nx N --ny M --steps S --warmups W --runs R
```
