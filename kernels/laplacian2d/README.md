# `laplacian2d`

`laplacian2d` 是第一阶段的模板 benchmark，用于建立输入生成、reference implementation、验证、计时和结果记录闭环。

当前目录先只提供项目骨架。正式实现前需要在本文件中补齐：

- 数学形式；
- 边界条件；
- 输入规模；
- 浮点精度；
- 数据布局；
- 迭代次数；
- `max_abs_error`、`relative_l2_error` 和 `checksum` 的误差阈值。

语言子目录职责：

- `python/`：保存 reference、pure Python loop、NumPy、Numba 以及未来的 native binding 入口；
- `cpp/`：保存 C++20 实现；
- `fortran/`：保存 Fortran 实现；
- `rust/`：保存 Rust stable 实现。

所有实现必须服从同一份数学定义。若未来需要改变定义，应先更新本文件和相关验证规则，再同步修改所有语言版本。
