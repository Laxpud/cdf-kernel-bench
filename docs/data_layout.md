# 数据布局

## 为什么要记录数据布局

科学计算性能高度依赖内存访问模式。同一个数学公式，如果数组维度顺序、行列主序或循环顺序不同，cache 命中率、SIMD 效果和预取行为都可能发生明显变化。

因此 benchmark 结果必须记录数据布局，不能只记录语言名称。

## 基本概念

SoA 表示 structure of arrays，通常把同一物理量或同一方向的数据连续存放。AoS 表示 array of structures，通常把同一个格点上的多个变量放在一起。

在 LBM 中可以用下面两种布局表示 D2Q9 分布函数：

```text
SoA: f[q, j, i]
AoS: f[j, i, q]
```

两种布局都可能有合理使用场景，但必须在 benchmark 配置和结果中明确记录。

## 行主序与列主序

C、C++、Rust、NumPy 默认更接近行主序习惯，最后一个索引通常连续。Fortran 默认是列主序，第一个索引通常连续。

这并不意味着某一种语言天然更快，而是说明循环顺序应与实际内存布局一起记录。若不同语言为了保持连续访问而采用不同循环顺序，文档中必须说明它们仍然对应相同数学定义。

## 记录要求

每条 benchmark 结果建议至少记录：

```text
data_layout
index_order
memory_order
precision
array_shape
loop_order
```

对于 `lbm_d2q9`，还应记录：

```text
streaming_scheme
q_axis_position
macroscopic_variable_layout
```

其中 `streaming_scheme` 建议使用 `pull` 或 `push`，`q_axis_position` 建议使用 `first` 或 `last`。

## 实现建议

第一阶段不要同时比较太多布局。`laplacian2d` 已固定为 `row_major_2d_shape_ny_nx`：

```text
logical shape: (ny, nx)
flat index:    index = j * nx + i
loop range:    1 <= j < ny - 1, 1 <= i < nx - 1
```

Python 使用 C-contiguous NumPy 数组表达该布局。C++、Fortran 和 Rust 都用一维数组手动使用同一 flat index；Fortran 实现不使用列主序二维数组，以免改变访问语义。

`scalar_advection2d` 固定为 `row_major_2d_shape_ny_nx_with_periodic_ghost_cells`。CSV 中的 `array_size` 只记录内部场：

```text
logical interior shape: (ny, nx)
temporary ghost shape:  (ny + 2, nx + 2)
flat index if native:   index = j * nx + i
residual range:         0 <= j < ny, 0 <= i < nx
```

ghost cells 不属于独立物理数据，只是为了表达周期边界和迎风邻居访问。每次 residual 计算前应从内部场相对侧复制：

```text
left ghost column   <- right interior column
right ghost column  <- left interior column
top ghost row       <- bottom interior row
bottom ghost row    <- top interior row
```

`lbm_d2q9` 第一版固定为 `q_major_3d_shape_9_ny_nx_periodic_pull_streaming`。CSV 中的 `array_size` 只记录 lattice node 尺寸：

```text
logical distribution shape: (9, ny, nx)
flat index if native:       index = q * ny * nx + j * nx + i
streaming scheme:           pull
periodic neighbor:          source = (j - cy[q], i - cx[q]) with wrapping
```

这个布局相当于 SoA：每个 D2Q9 方向是一张连续的二维场。后续若比较 AoS 或 push streaming，应新增独立 implementation 或配置，并保持验证 reference 不变。每次只新增一个对比维度，避免性能结果难以解释。

`fwh_surface_integral` 第一版固定为 `row_major_surface_time_history_faces_by_time_observers_by_time_output`。
CSV 中的 `array_size` 记录 observer-face 尺寸：

```text
centers:        (num_faces, 3)
normals:        (num_faces, 3)
areas:          (num_faces,)
signal_history: (num_faces, num_source_times)
observers:      (num_observers, 3)
output:         (num_observers, num_time_samples)
array_size:     num_observers x num_faces
num_steps:      num_time_samples * repeated_full_integrations
```

`signal_history[f, :]` 连续存放单个 surface face 的合成源项时间历程，方便显式
循环在固定 face 上做 retarded-time 线性插值。输出按 observer-major 存放，
即同一个 observer 的整段观测信号连续。NumPy 实现只在 face 方向向量化，仍保留
observer/time 外层循环，便于和 pure Python、Numba 的三重循环定义对应。
