# fwh_surface_integral

`fwh_surface_integral` 是一个简化的气动声学后处理 benchmark。它不实现完整
FW-H 或 Farassat 1A 公式，而是固定一个小型、可验证的 surface integral 计算核，
用于测试：

- observer-time-face 三重循环；
- retarded time 查找；
- 合成源项时间历程上的线性插值；
- surface face 面积、方向性和传播距离权重累加。

## 数学定义

对每个 observer `m` 和观测时间样本 `n`，输出信号定义为：

```text
p[m, n] = sum_f area[f] * directivity[f, m]
        * source[f](t_obs[n] - r[f, m] / c0)
        / (4*pi*r[f, m])
```

其中：

```text
r[f, m] = |observer[m] - center[f]|
directivity[f, m] = dot(normal[f], observer[m] - center[f]) / r[f, m]
c0 = 340.0
```

`source[f](retarded_time)` 通过均匀时间采样的合成源项历史做线性插值得到；
当 retarded time 落在源项历史范围外时，该 face 对当前输出样本的贡献为 `0.0`。

`--steps` 只表示重复整段观测信号积分的次数，用于扩大计时工作量；它不表示声学
时间推进，也不会改变源项历史或 observer 时间。

## 数据布局

第一版固定为 row-major NumPy 布局：

```text
centers:        (num_faces, 3)
normals:        (num_faces, 3)
areas:          (num_faces,)
signal_history: (num_faces, num_source_times)
observers:      (num_observers, 3)
output:         (num_observers, num_time_samples)
```

CSV 中的 `array_size` 记录为 `num_observers x num_faces`，`num_steps` 记录为
`num_time_samples * steps`，吞吐量字段表示每秒百万 face-observer-time
contributions。

## 运行

```bash
.venv\Scripts\python.exe -m benchmarks.fwh_surface_integral validate --faces 32 --observers 3 --times 16 --steps 1
.venv\Scripts\python.exe -m benchmarks.fwh_surface_integral bench --faces 512 --observers 8 --times 128 --steps 3 --runs 5
```

默认 Python 实现包括 `pure_python_loop`、`numpy_vectorized` 和 `numba_jit`。
C++、Fortran 和 Rust 原生实现需要先按 `docs/native_build.md` 构建，再显式传入：

```bash
.venv\Scripts\python.exe -m benchmarks.fwh_surface_integral validate --faces 32 --observers 3 --times 16 --steps 1 --cpp-exe build\native\fwh_surface_integral\cpp\fwh_surface_integral.exe --fortran-exe build\native\fwh_surface_integral\fortran\fwh_surface_integral.exe --rust-exe build\native\fwh_surface_integral\rust\release\fwh_surface_integral.exe
```

原生可执行文件提供 `--mode compute` 和 `--mode bench`。`compute` 模式输出
observer-major 文本矩阵，第一行为：

```text
num_observers num_time_samples
```

后续逐行写出 `float64` 输出值，Python runner 读取后 reshape 成
`(num_observers, num_time_samples)` 并与 Python reference 比较。
默认结果写入 `results/fwh_surface_integral/benchmarks/latest.csv`，图表可通过
`common.results_display` 统一生成。
