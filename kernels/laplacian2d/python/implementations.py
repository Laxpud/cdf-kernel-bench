"""`laplacian2d` 的 Python 定义、输入生成和三类实现。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import NDArray

try:
    from numba import njit
except ImportError:  # pragma: no cover - pyproject.toml 已声明 numba 依赖
    njit = None  # type: ignore[assignment]


DEFAULT_NX = 512
DEFAULT_NY = 512
DEFAULT_NUM_STEPS = 20
MAX_ABS_TOL = 1.0e-12
RELATIVE_L2_TOL = 1.0e-12
PRECISION = "float64"
DATA_LAYOUT = "row_major_2d_shape_ny_nx"
KERNEL_NAME = "laplacian2d"


@dataclass(frozen=True)
class LaplacianConfig:
    """保存一次 `laplacian2d` 运行所需的最小配置。"""

    nx: int = DEFAULT_NX
    ny: int = DEFAULT_NY
    num_steps: int = DEFAULT_NUM_STEPS

    @property
    def array_size(self) -> str:
        """返回 CSV 中使用的数组尺寸字符串。"""

        return f"{self.ny}x{self.nx}"

    @property
    def active_cells(self) -> int:
        """返回每步实际计算 Laplacian 的内部网格点数量。"""

        return (self.nx - 2) * (self.ny - 2)


def validate_config(nx: int, ny: int, num_steps: int) -> LaplacianConfig:
    """检查网格尺寸和迭代步数，并返回规范化配置。"""

    if nx < 3 or ny < 3:
        raise ValueError("nx and ny must both be at least 3")
    if num_steps < 1:
        raise ValueError("num_steps must be at least 1")
    return LaplacianConfig(nx=nx, ny=ny, num_steps=num_steps)


def deterministic_value(i: int, j: int, nx: int, ny: int) -> float:
    """返回第 ``j`` 行、第 ``i`` 列的确定性输入值。

    公式只使用基础浮点运算和整数取模，便于 Fortran、C++ 和 Rust 复现。
    ``i`` 与 ``j`` 都按零基索引解释。
    """

    x = float(i) / float(nx - 1)
    y = float(j) / float(ny - 1)
    return (
        1.0
        + 0.25 * x
        - 0.5 * y
        + 0.125 * x * y
        + 0.01 * float((i % 17) - 8)
        - 0.02 * float((j % 19) - 9)
    )


def generate_input(nx: int, ny: int) -> NDArray[np.float64]:
    """生成 shape 为 ``(ny, nx)`` 的确定性 ``float64`` 输入数组。"""

    validate_config(nx, ny, 1)
    field = np.empty((ny, nx), dtype=np.float64)
    for j in range(ny):
        for i in range(nx):
            field[j, i] = deterministic_value(i, j, nx, ny)
    return field


def _as_float64_grid(field: NDArray[np.float64]) -> NDArray[np.float64]:
    """返回 C-contiguous 的 ``float64`` 二维数组视图或副本。"""

    array = np.asarray(field, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError("field must be a 2D array")
    ny, nx = array.shape
    validate_config(nx, ny, 1)
    return np.ascontiguousarray(array)


def reference_laplacian2d(
    field: NDArray[np.float64],
    num_steps: int,
) -> NDArray[np.float64]:
    """使用清晰嵌套循环计算 reference 输出。

    每一步只更新内部点 ``1 <= j < ny - 1`` 与 ``1 <= i < nx - 1``。
    边界点在每一步输出中固定为 ``0.0``。
    """

    current = _as_float64_grid(field).copy()
    ny, nx = current.shape
    validate_config(nx, ny, num_steps)
    scratch = np.empty_like(current)

    for _ in range(num_steps):
        scratch.fill(0.0)
        for j in range(1, ny - 1):
            for i in range(1, nx - 1):
                scratch[j, i] = (
                    current[j, i - 1]
                    + current[j, i + 1]
                    + current[j - 1, i]
                    + current[j + 1, i]
                    - 4.0 * current[j, i]
                )
        current, scratch = scratch, current

    return current.copy()


def run_pure_python_loop_prepared(
    current: list[list[float]],
    scratch: list[list[float]],
    num_steps: int,
) -> list[list[float]]:
    """在预分配 Python list 上运行显式循环实现。"""

    ny = len(current)
    nx = len(current[0]) if ny else 0
    validate_config(nx, ny, num_steps)

    for _ in range(num_steps):
        # 当前实现每轮显式重置整张输出网格，保证边界恒为 0.0。
        for row in scratch:
            for i in range(nx):
                row[i] = 0.0

        for j in range(1, ny - 1):
            current_row = current[j]
            upper_row = current[j - 1]
            lower_row = current[j + 1]
            scratch_row = scratch[j]
            for i in range(1, nx - 1):
                scratch_row[i] = (
                    current_row[i - 1]
                    + current_row[i + 1]
                    + upper_row[i]
                    + lower_row[i]
                    - 4.0 * current_row[i]
                )
        current, scratch = scratch, current

    return current


def pure_python_loop(
    field: NDArray[np.float64],
    num_steps: int,
) -> NDArray[np.float64]:
    """使用 Python list 和显式双重循环计算 `laplacian2d`。"""

    array = _as_float64_grid(field)
    ny, nx = array.shape
    validate_config(nx, ny, num_steps)
    current = array.tolist()
    scratch = [[0.0 for _ in range(nx)] for _ in range(ny)]
    result = run_pure_python_loop_prepared(current, scratch, num_steps)
    return np.asarray(result, dtype=np.float64)


def run_numpy_vectorized_prepared(
    current: NDArray[np.float64],
    scratch: NDArray[np.float64],
    num_steps: int,
) -> NDArray[np.float64]:
    """在预分配 NumPy 数组上运行向量化 stencil。"""

    ny, nx = current.shape
    validate_config(nx, ny, num_steps)

    for _ in range(num_steps):
        scratch.fill(0.0)
        scratch[1:-1, 1:-1] = (
            current[1:-1, :-2]
            + current[1:-1, 2:]
            + current[:-2, 1:-1]
            + current[2:, 1:-1]
            - 4.0 * current[1:-1, 1:-1]
        )
        current, scratch = scratch, current

    return current


def numpy_vectorized(
    field: NDArray[np.float64],
    num_steps: int,
) -> NDArray[np.float64]:
    """使用 NumPy 切片表达式计算 `laplacian2d`。"""

    current = _as_float64_grid(field).copy()
    scratch = np.empty_like(current)
    return run_numpy_vectorized_prepared(current, scratch, num_steps).copy()


if njit is not None:

    @njit
    def _run_numba_jit_prepared(
        current: NDArray[np.float64],
        scratch: NDArray[np.float64],
        num_steps: int,
    ) -> NDArray[np.float64]:
        ny = current.shape[0]
        nx = current.shape[1]

        for _ in range(num_steps):
            for j in range(ny):
                for i in range(nx):
                    scratch[j, i] = 0.0

            for j in range(1, ny - 1):
                for i in range(1, nx - 1):
                    scratch[j, i] = (
                        current[j, i - 1]
                        + current[j, i + 1]
                        + current[j - 1, i]
                        + current[j + 1, i]
                        - 4.0 * current[j, i]
                    )
            current, scratch = scratch, current

        return current

else:
    _run_numba_jit_prepared = None


def run_numba_jit_prepared(
    current: NDArray[np.float64],
    scratch: NDArray[np.float64],
    num_steps: int,
) -> NDArray[np.float64]:
    """在预分配 NumPy 数组上运行 Numba JIT 显式循环实现。"""

    if _run_numba_jit_prepared is None:
        raise RuntimeError("numba is not available")
    validate_config(current.shape[1], current.shape[0], num_steps)
    return _run_numba_jit_prepared(current, scratch, num_steps)


def numba_jit(
    field: NDArray[np.float64],
    num_steps: int,
) -> NDArray[np.float64]:
    """使用 Numba JIT 后的显式双重循环计算 `laplacian2d`。"""

    current = _as_float64_grid(field).copy()
    scratch = np.empty_like(current)
    return run_numba_jit_prepared(current, scratch, num_steps).copy()


PYTHON_IMPLEMENTATIONS: dict[str, Callable[[NDArray[np.float64], int], NDArray[np.float64]]] = {
    "pure_python_loop": pure_python_loop,
    "numpy_vectorized": numpy_vectorized,
    "numba_jit": numba_jit,
}


def compute_python_implementation(
    name: str,
    field: NDArray[np.float64],
    num_steps: int,
) -> NDArray[np.float64]:
    """按 implementation 名称运行一个 Python 版本。"""

    try:
        implementation = PYTHON_IMPLEMENTATIONS[name]
    except KeyError as exc:
        known = ", ".join(sorted(PYTHON_IMPLEMENTATIONS))
        raise ValueError(f"unknown Python implementation {name!r}; known: {known}") from exc
    return implementation(field, num_steps)


def warm_up_numba(field: NDArray[np.float64], num_steps: int) -> None:
    """提前触发 Numba 编译，避免首次 JIT 时间混入 kernel timing。"""

    current = _as_float64_grid(field).copy()
    scratch = np.empty_like(current)
    run_numba_jit_prepared(current, scratch, num_steps)
