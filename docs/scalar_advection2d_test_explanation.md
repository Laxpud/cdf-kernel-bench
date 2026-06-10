# `scalar_advection2d` 测试说明

`scalar_advection2d` 用来测试 CFD residual 计算中常见的三类工作：

- 周期边界 ghost cell 填充；
- 二维 cell-centered 标量场的一阶迎风差分；
- 将 x/y 方向通量散度组合成 residual。

它不是完整的对流方程求解器。第一版不推进时间步、不更新状态变量，也不处理 CFL、时间积分、限制器或真实物理边界。

## 数学形式

内部标量场记为 `phi[j, i]`，shape 为 `(ny, nx)`。计算前先填充一圈 periodic ghost cells。第一版固定正速度：

```text
u = 0.75
v = 0.25
dx = 1.0 / nx
dy = 1.0 / ny
```

每个 cell 的 residual 为：

```text
residual[j, i] = -(
    u * (phi[j, i] - phi[j, i - 1_periodic]) / dx
  + v * (phi[j, i] - phi[j - 1_periodic, i]) / dy
)
```

因为 `u` 和 `v` 都是正数，所以两个方向都使用后向迎风差分。边界 cell 不特殊处理，而是通过 periodic ghost cells 访问相对侧邻居。

## `steps` 的含义

命令行参数 `--steps` 表示重复 residual kernel 的次数，用于扩大计时工作量：

```text
for step in range(num_steps):
    fill periodic ghost cells
    compute residual from the same phi
```

这里没有时间推进，`phi` 不会被 `residual` 覆盖。这样可以把 benchmark 限定在 residual 计算本身，避免引入时间积分算法。

## 验证指标

runner 会把所有实现与 Python reference 比较，输出：

```text
max_abs_error
relative_l2_error
checksum
```

默认误差阈值为：

```text
max_abs_error <= 1e-12
relative_l2_error <= 1e-12
```

在周期边界和守恒差分下，整个 residual 的 checksum 可能接近 `0.0`。checksum 只用于快速发现输出整体是否跑偏，正式判断仍以误差指标为准。

## 运行示例

```bash
.venv\Scripts\python.exe -m benchmarks.scalar_advection2d validate --nx 64 --ny 48 --steps 3
.venv\Scripts\python.exe -m benchmarks.scalar_advection2d bench --nx 512 --ny 512 --steps 20 --runs 5
```

默认 runner 会验证并计时：

- `pure_python_loop`
- `numpy_vectorized`
- `numba_jit`

默认 CSV 输出路径为：

```text
results/scalar_advection2d/benchmarks/latest.csv
```
