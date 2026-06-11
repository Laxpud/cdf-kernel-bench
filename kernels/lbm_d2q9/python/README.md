# `lbm_d2q9` Python 实现

本目录保存 `lbm_d2q9` 的 Python reference、pure Python loop、NumPy vectorized 和 Numba JIT 实现。

主要入口在 `implementations.py`：

- `generate_input(nx, ny)`：生成确定性 q-major 初始分布函数；
- `reference_lbm_d2q9(distribution, num_steps)`：用清晰嵌套循环生成验证基准；
- `pure_python_loop(...)`：使用 Python list 和显式循环；
- `numpy_vectorized(...)`：使用 NumPy 矩运算和 `np.roll`；
- `numba_jit(...)`：使用 Numba JIT 后的显式循环；
- `warm_up_numba(...)`：提前触发 JIT 编译，避免首次编译时间进入 kernel timing。

数组布局固定为 `(9, ny, nx)`，CSV 中的 `array_size` 只记录 lattice 尺寸 `nyxnx`。
