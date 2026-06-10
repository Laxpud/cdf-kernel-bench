# `scalar_advection2d` Python 实现

本目录保存 `scalar_advection2d` 的 Python reference、pure Python loop、NumPy vectorized 和 Numba JIT 实现。

当前实现文件：

```text
implementations.py
```

三个实现都使用同一份确定性输入和同一套周期 ghost cell 规则：

- `reference_scalar_advection2d`：清晰嵌套循环，用作验证基准；
- `pure_python_loop`：使用 `list[list[float]]` 和显式循环，暴露解释器循环开销；
- `numpy_vectorized`：使用 NumPy 切片表达 ghost 填充和 residual 计算；
- `numba_jit`：保留显式循环结构，由 Numba 编译后执行。

`num_steps` 表示重复 residual 计算次数，不表示物理时间推进。runner 会在计时前预热 Numba，避免首次 JIT 编译时间混入 kernel timing。
