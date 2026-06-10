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

当前第一阶段只应推进 `laplacian2d`，其余 kernel 在验证、计时和结果记录闭环稳定后再添加。
