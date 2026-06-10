# `laplacian2d` Python 实现

本目录将保存 `laplacian2d` 的 Python 相关实现：

- `reference`：确定性、易读、用于验证其他实现的基准版本；
- `pure_python_loop`：显式 Python 循环版本；
- `numpy_vectorized`：NumPy 向量化版本；
- `numba_jit`：Numba JIT 版本；
- `python_native_binding`：未来调用原生库的 Python 绑定入口。

Numba 首次 JIT 编译不能计入 kernel timing。所有实现应复用同一套输入生成和验证逻辑。
