# `laplacian2d` Python 实现

本目录保存 `laplacian2d` 的 Python 相关实现，核心代码位于 `implementations.py`。

已实现的 implementation type：

- `reference`：确定性、易读、用于验证其他实现的基准版本，不参与正式计时对比；
- `pure_python_loop`：基于 Python list 的显式双重循环版本；
- `numpy_vectorized`：基于 NumPy 切片表达式的向量化版本；
- `numba_jit`：基于 Numba JIT 的显式双重循环版本。

所有实现复用同一套输入生成和验证逻辑。Numba 首次 JIT 编译由 runner 预热，不能计入 kernel timing。

统一入口：

```bash
.venv\Scripts\python.exe -m benchmarks.laplacian2d validate --nx 64 --ny 48 --steps 3
.venv\Scripts\python.exe -m benchmarks.laplacian2d bench --nx 512 --ny 512 --steps 20 --runs 5
```

默认结果写入 `results/laplacian2d/benchmarks/latest.csv`。需要保留多个场景时，用 `--output` 指向 `results/laplacian2d/smoke/` 或 `results/laplacian2d/benchmarks/` 下的具名 CSV。
