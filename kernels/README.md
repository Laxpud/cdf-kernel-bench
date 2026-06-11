# Kernel 实现

`kernels/` 保存每个 benchmark 的数学定义、输入约定和各语言实现。

推荐结构如下：

```text
kernels/
  <kernel_name>/
    README.md
    python/
    cpp/
    fortran/
    rust/
```

其中 `<kernel_name>/README.md` 负责说明数学形式、边界条件、数据布局、误差阈值和结果字段。语言子目录只实现同一个定义，不能自行改变算法、精度、边界条件或迭代次数。

当前已有：

- `laplacian2d`：包含 Python、C++、Fortran 和 Rust 实现；
- `scalar_advection2d`：包含 Python、C++、Fortran 和 Rust 实现；
- `lbm_d2q9`：包含 Python、C++、Fortran 和 Rust 实现；
- `fwh_surface_integral`：包含 Python reference、pure Python loop、NumPy 和 Numba 实现。

后续新增 kernel 时，应先固定数学定义和验证规则，再复制到不同语言实现中。
