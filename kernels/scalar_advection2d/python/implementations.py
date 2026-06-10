"""`scalar_advection2d` 的 Python 定义、输入生成和三类实现。

本文件固定第一版二维标量对流 residual benchmark 的数学定义。
输入是 cell-centered 标量场，计算时临时填充一圈 periodic ghost cells，
然后用常速度一阶迎风格式计算 residual；这里只计算 residual，不推进时间步。
benchmark runner 会用这里的 reference 输出验证 pure Python、NumPy 和 Numba。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import NDArray

try:
    from numba import njit
except ImportError:  # pragma: no cover - pyproject.toml 已声明 numba 依赖
    njit = None  # type: ignore[assignment]


# 这些常量定义 scalar_advection2d 的第一版实验；修改时必须同步文档和测试。
DEFAULT_NX = 512
DEFAULT_NY = 512
DEFAULT_NUM_STEPS = 20
MAX_ABS_TOL = 1.0e-12
RELATIVE_L2_TOL = 1.0e-12
PRECISION = "float64"
DATA_LAYOUT = "row_major_2d_shape_ny_nx_with_periodic_ghost_cells"
KERNEL_NAME = "scalar_advection2d"
ADVECTION_VELOCITY_X = 0.75
ADVECTION_VELOCITY_Y = 0.25


@dataclass(frozen=True)
class ScalarAdvectionConfig:
    """保存一次 `scalar_advection2d` 运行所需的最小配置。"""

    nx: int = DEFAULT_NX
    ny: int = DEFAULT_NY
    num_steps: int = DEFAULT_NUM_STEPS

    @property
    def array_size(self) -> str:
        """返回 CSV 中使用的内部标量场尺寸字符串。"""

        return f"{self.ny}x{self.nx}"

    @property
    def active_cells(self) -> int:
        """返回每次 residual 计算覆盖的 cell 数。"""

        return self.nx * self.ny

    @property
    def dx(self) -> float:
        """返回单位周期区域在 x 方向的 cell 宽度。"""

        return 1.0 / float(self.nx)

    @property
    def dy(self) -> float:
        """返回单位周期区域在 y 方向的 cell 高度。"""

        return 1.0 / float(self.ny)


def validate_config(nx: int, ny: int, num_steps: int) -> ScalarAdvectionConfig:
    """检查网格尺寸和 residual 重复次数，并返回规范化配置。"""

    # 周期迎风差分至少需要每个方向两个 cell，避免退化成自邻居。
    if nx < 2 or ny < 2:
        raise ValueError("nx and ny must both be at least 2")
    # steps 表示重复 residual 计算次数，用于扩大计时工作量，不表示时间推进。
    if num_steps < 1:
        raise ValueError("num_steps must be at least 1")
    return ScalarAdvectionConfig(nx=nx, ny=ny, num_steps=num_steps)


def deterministic_value(i: int, j: int, nx: int, ny: int) -> float:
    """返回第 ``j`` 行、第 ``i`` 列的确定性 cell-centered 标量值。

    公式只使用基础浮点运算和整数取模，便于后续 C++、Fortran 和 Rust 复现。
    ``i`` 与 ``j`` 都按零基内部 cell 索引解释。
    """

    # 平滑项提供大尺度变化，取模扰动让 residual 不会退化成过于规则的常数。
    x = (float(i) + 0.5) / float(nx)
    y = (float(j) + 0.5) / float(ny)
    return (
        1.0
        + 0.20 * x
        - 0.15 * y
        + 0.07 * x * y
        + 0.01 * float(((3 * i + 5 * j) % 23) - 11)
    )


def generate_input(nx: int, ny: int) -> NDArray[np.float64]:
    """生成 shape 为 ``(ny, nx)`` 的确定性 ``float64`` 标量场。"""

    validate_config(nx, ny, 1)
    field = np.empty((ny, nx), dtype=np.float64)
    # 内部场不存 ghost cells；周期边界在每次 residual 计算前显式填充。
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
    # C-contiguous 保证 Python、NumPy、Numba 和后续原生实现的 row-major 语义一致。
    return np.ascontiguousarray(array)


def _fill_periodic_ghost_numpy(
    current: NDArray[np.float64],
    ghost: NDArray[np.float64],
) -> None:
    """将内部场复制到带一圈 ghost cells 的数组中。"""

    # ghost[1:-1, 1:-1] 是内部 cell；四条边和四个角从相对侧周期复制。
    ghost[1:-1, 1:-1] = current
    ghost[1:-1, 0] = current[:, -1]
    ghost[1:-1, -1] = current[:, 0]
    ghost[0, 1:-1] = current[-1, :]
    ghost[-1, 1:-1] = current[0, :]
    ghost[0, 0] = current[-1, -1]
    ghost[0, -1] = current[-1, 0]
    ghost[-1, 0] = current[0, -1]
    ghost[-1, -1] = current[0, 0]


def fill_periodic_ghost_cells(
    field: NDArray[np.float64],
    ghost: NDArray[np.float64],
) -> None:
    """把内部标量场填入调用方提供的 periodic ghost cell 数组。"""

    array = _as_float64_grid(field)
    expected_shape = (array.shape[0] + 2, array.shape[1] + 2)
    if ghost.shape != expected_shape:
        raise ValueError(f"ghost shape must be {expected_shape}, got {ghost.shape}")
    if ghost.dtype != np.float64:
        raise ValueError("ghost must use float64 dtype")
    _fill_periodic_ghost_numpy(array, ghost)


def reference_scalar_advection2d(
    field: NDArray[np.float64],
    num_steps: int,
) -> NDArray[np.float64]:
    """使用清晰嵌套循环计算一阶迎风 scalar advection residual。

    每次 residual 计算先填充 periodic ghost cells，再计算
    ``residual = -(u * dphi_dx + v * dphi_dy)``。第一版速度常量均为正，
    因此 x/y 两个方向都使用后向迎风差分。
    """

    current = _as_float64_grid(field)
    ny, nx = current.shape
    config = validate_config(nx, ny, num_steps)
    ghost = np.empty((ny + 2, nx + 2), dtype=np.float64)
    residual = np.empty_like(current)
    inv_dx = 1.0 / config.dx
    inv_dy = 1.0 / config.dy

    for _ in range(num_steps):
        # residual benchmark 不推进 current，只重复同一个 residual kernel 以扩大计时量。
        _fill_periodic_ghost_numpy(current, ghost)
        for j in range(ny):
            ghost_j = j + 1
            for i in range(nx):
                ghost_i = i + 1
                dphi_dx = (ghost[ghost_j, ghost_i] - ghost[ghost_j, ghost_i - 1]) * inv_dx
                dphi_dy = (ghost[ghost_j, ghost_i] - ghost[ghost_j - 1, ghost_i]) * inv_dy
                residual[j, i] = -(
                    ADVECTION_VELOCITY_X * dphi_dx
                    + ADVECTION_VELOCITY_Y * dphi_dy
                )

    return residual.copy()


def _fill_periodic_ghost_list(
    current: list[list[float]],
    ghost: list[list[float]],
) -> None:
    """为 pure Python list 实现填充 periodic ghost cells。"""

    ny = len(current)
    nx = len(current[0]) if ny else 0

    # 先填内部和左右 ghost columns，保持内部行数据访问连续。
    for j in range(ny):
        source_row = current[j]
        ghost_row = ghost[j + 1]
        for i in range(nx):
            ghost_row[i + 1] = source_row[i]
        ghost_row[0] = source_row[nx - 1]
        ghost_row[nx + 1] = source_row[0]

    # 再填上下 ghost rows 和四个角，对应二维周期边界。
    top_source = current[ny - 1]
    bottom_source = current[0]
    top_ghost = ghost[0]
    bottom_ghost = ghost[ny + 1]
    for i in range(nx):
        top_ghost[i + 1] = top_source[i]
        bottom_ghost[i + 1] = bottom_source[i]
    top_ghost[0] = top_source[nx - 1]
    top_ghost[nx + 1] = top_source[0]
    bottom_ghost[0] = bottom_source[nx - 1]
    bottom_ghost[nx + 1] = bottom_source[0]


def run_pure_python_loop_prepared(
    current: list[list[float]],
    ghost: list[list[float]],
    residual: list[list[float]],
    num_steps: int,
) -> list[list[float]]:
    """在预分配 Python list 上运行显式循环 residual 实现。"""

    ny = len(current)
    nx = len(current[0]) if ny else 0
    config = validate_config(nx, ny, num_steps)
    inv_dx = 1.0 / config.dx
    inv_dy = 1.0 / config.dy

    for _ in range(num_steps):
        # 周期边界处理属于本 kernel 的必要工作，计时中应包含这部分复制。
        _fill_periodic_ghost_list(current, ghost)
        for j in range(ny):
            ghost_j = j + 1
            ghost_row = ghost[ghost_j]
            ghost_prev_row = ghost[ghost_j - 1]
            residual_row = residual[j]
            for i in range(nx):
                ghost_i = i + 1
                dphi_dx = (ghost_row[ghost_i] - ghost_row[ghost_i - 1]) * inv_dx
                dphi_dy = (ghost_row[ghost_i] - ghost_prev_row[ghost_i]) * inv_dy
                residual_row[i] = -(
                    ADVECTION_VELOCITY_X * dphi_dx
                    + ADVECTION_VELOCITY_Y * dphi_dy
                )

    return residual


def pure_python_loop(
    field: NDArray[np.float64],
    num_steps: int,
) -> NDArray[np.float64]:
    """使用 Python list、ghost cells 和显式双重循环计算 residual。"""

    array = _as_float64_grid(field)
    ny, nx = array.shape
    validate_config(nx, ny, num_steps)
    # tolist() 故意进入 Python list 世界，用于衡量解释器循环与边界复制成本。
    current = array.tolist()
    ghost = [[0.0 for _ in range(nx + 2)] for _ in range(ny + 2)]
    residual = [[0.0 for _ in range(nx)] for _ in range(ny)]
    result = run_pure_python_loop_prepared(current, ghost, residual, num_steps)
    return np.asarray(result, dtype=np.float64)


def run_numpy_vectorized_prepared(
    current: NDArray[np.float64],
    ghost: NDArray[np.float64],
    residual: NDArray[np.float64],
    num_steps: int,
) -> NDArray[np.float64]:
    """在预分配 NumPy 数组上运行向量化 residual 计算。"""

    ny, nx = current.shape
    config = validate_config(nx, ny, num_steps)
    inv_dx = 1.0 / config.dx
    inv_dy = 1.0 / config.dy

    for _ in range(num_steps):
        _fill_periodic_ghost_numpy(current, ghost)
        # 两个切片差分分别对应 x/y 方向的一阶迎风通量散度。
        residual[:, :] = -(
            ADVECTION_VELOCITY_X
            * (ghost[1:-1, 1:-1] - ghost[1:-1, :-2])
            * inv_dx
            + ADVECTION_VELOCITY_Y
            * (ghost[1:-1, 1:-1] - ghost[:-2, 1:-1])
            * inv_dy
        )

    return residual


def numpy_vectorized(
    field: NDArray[np.float64],
    num_steps: int,
) -> NDArray[np.float64]:
    """使用 NumPy 切片表达式计算 `scalar_advection2d` residual。"""

    current = _as_float64_grid(field).copy()
    ny, nx = current.shape
    ghost = np.empty((ny + 2, nx + 2), dtype=np.float64)
    residual = np.empty_like(current)
    return run_numpy_vectorized_prepared(current, ghost, residual, num_steps).copy()


if njit is not None:

    @njit
    def _run_numba_jit_prepared(
        current: NDArray[np.float64],
        ghost: NDArray[np.float64],
        residual: NDArray[np.float64],
        num_steps: int,
    ) -> NDArray[np.float64]:
        ny = current.shape[0]
        nx = current.shape[1]
        inv_dx = float(nx)
        inv_dy = float(ny)

        for _ in range(num_steps):
            # 先把内部场和四周 periodic ghost cells 写入同一个 row-major 工作数组。
            for j in range(ny):
                for i in range(nx):
                    ghost[j + 1, i + 1] = current[j, i]
                ghost[j + 1, 0] = current[j, nx - 1]
                ghost[j + 1, nx + 1] = current[j, 0]

            for i in range(nx):
                ghost[0, i + 1] = current[ny - 1, i]
                ghost[ny + 1, i + 1] = current[0, i]
            ghost[0, 0] = current[ny - 1, nx - 1]
            ghost[0, nx + 1] = current[ny - 1, 0]
            ghost[ny + 1, 0] = current[0, nx - 1]
            ghost[ny + 1, nx + 1] = current[0, 0]

            # residual 计算只读 current/ghost，不更新 current，因此不是时间推进。
            for j in range(ny):
                ghost_j = j + 1
                for i in range(nx):
                    ghost_i = i + 1
                    dphi_dx = (ghost[ghost_j, ghost_i] - ghost[ghost_j, ghost_i - 1]) * inv_dx
                    dphi_dy = (ghost[ghost_j, ghost_i] - ghost[ghost_j - 1, ghost_i]) * inv_dy
                    residual[j, i] = -(
                        ADVECTION_VELOCITY_X * dphi_dx
                        + ADVECTION_VELOCITY_Y * dphi_dy
                    )

        return residual

else:
    _run_numba_jit_prepared = None


def run_numba_jit_prepared(
    current: NDArray[np.float64],
    ghost: NDArray[np.float64],
    residual: NDArray[np.float64],
    num_steps: int,
) -> NDArray[np.float64]:
    """在预分配 NumPy 数组上运行 Numba JIT 显式循环 residual。"""

    if _run_numba_jit_prepared is None:
        raise RuntimeError("numba is not available")
    validate_config(current.shape[1], current.shape[0], num_steps)
    return _run_numba_jit_prepared(current, ghost, residual, num_steps)


def numba_jit(
    field: NDArray[np.float64],
    num_steps: int,
) -> NDArray[np.float64]:
    """使用 Numba JIT 后的显式循环计算 `scalar_advection2d` residual。"""

    current = _as_float64_grid(field).copy()
    ny, nx = current.shape
    ghost = np.empty((ny + 2, nx + 2), dtype=np.float64)
    residual = np.empty_like(current)
    return run_numba_jit_prepared(current, ghost, residual, num_steps).copy()


# runner 通过这个表按名称选择实现，CSV 中的 implementation 字段也来自这些 key。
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
    ny, nx = current.shape
    ghost = np.empty((ny + 2, nx + 2), dtype=np.float64)
    residual = np.empty_like(current)
    run_numba_jit_prepared(current, ghost, residual, num_steps)
