"""`lbm_d2q9` 的 Python 定义、输入生成和三类实现。

本文件固定第一版 D2Q9 LBM benchmark 的数学定义。输入和输出都是
``float64`` 的 q-major 分布函数数组，shape 为 ``(9, ny, nx)``。
每一步执行宏观量计算、BGK collision 和 periodic pull streaming。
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


# 这些常量定义 lbm_d2q9 的第一版实验；修改时必须同步文档和测试。
DEFAULT_NX = 128
DEFAULT_NY = 128
DEFAULT_NUM_STEPS = 20
MAX_ABS_TOL = 1.0e-11
RELATIVE_L2_TOL = 1.0e-11
PRECISION = "float64"
DATA_LAYOUT = "q_major_3d_shape_9_ny_nx_periodic_pull_streaming"
KERNEL_NAME = "lbm_d2q9"
RELAXATION_OMEGA = 1.1
D2Q9_Q = 9
D2Q9_CX = (0, 1, 0, -1, 0, 1, -1, -1, 1)
D2Q9_CY = (0, 0, 1, 0, -1, 1, 1, -1, -1)
D2Q9_WEIGHTS = (
    4.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
)


@dataclass(frozen=True)
class LbmD2Q9Config:
    """保存一次 `lbm_d2q9` 运行所需的最小配置。"""

    nx: int = DEFAULT_NX
    ny: int = DEFAULT_NY
    num_steps: int = DEFAULT_NUM_STEPS

    @property
    def array_size(self) -> str:
        """返回 CSV 中使用的 lattice 尺寸字符串。"""

        return f"{self.ny}x{self.nx}"

    @property
    def active_cells(self) -> int:
        """返回每个 LBM step 更新的 lattice node 数。"""

        return self.nx * self.ny


def validate_config(nx: int, ny: int, num_steps: int) -> LbmD2Q9Config:
    """检查网格尺寸和 LBM step 数，并返回规范化配置。"""

    # 周期 streaming 至少需要每个方向两个节点，避免邻居全部退化成自己。
    if nx < 2 or ny < 2:
        raise ValueError("nx and ny must both be at least 2")
    if num_steps < 1:
        raise ValueError("num_steps must be at least 1")
    if not (0.0 < RELAXATION_OMEGA < 2.0):
        raise ValueError("RELAXATION_OMEGA must be between 0 and 2")
    return LbmD2Q9Config(nx=nx, ny=ny, num_steps=num_steps)


def equilibrium_population(q: int, rho: float, ux: float, uy: float) -> float:
    """返回 D2Q9 第 ``q`` 个方向的二阶平衡分布。"""

    cx = float(D2Q9_CX[q])
    cy = float(D2Q9_CY[q])
    cu = cx * ux + cy * uy
    u2 = ux * ux + uy * uy
    return D2Q9_WEIGHTS[q] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2)


def deterministic_macros(i: int, j: int, nx: int, ny: int) -> tuple[float, float, float]:
    """返回第 ``j`` 行、第 ``i`` 列的确定性 ``rho``、``ux`` 和 ``uy``。

    公式只使用基础浮点运算和整数取模，便于后续 C++、Fortran 和 Rust 复现。
    速度幅值保持较小，让第一版 BGK+periodic benchmark 不被稳定性问题干扰。
    """

    x = (float(i) + 0.5) / float(nx)
    y = (float(j) + 0.5) / float(ny)
    rho = 1.0 + 0.02 * (x - y) + 0.001 * float(((3 * i + 5 * j) % 17) - 8)
    ux = 0.04 * (x - 0.5) + 0.002 * float(((i + 2 * j) % 13) - 6)
    uy = -0.03 * (y - 0.5) + 0.002 * float(((2 * i + j) % 11) - 5)
    return rho, ux, uy


def deterministic_distribution(q: int, i: int, j: int, nx: int, ny: int) -> float:
    """返回一个确定性初始分布函数值。"""

    rho, ux, uy = deterministic_macros(i, j, nx, ny)
    perturbation = (
        1.0e-4
        * D2Q9_WEIGHTS[q]
        * rho
        * float((((q + 1) * (i + 1) + (q + 3) * (j + 2)) % 7) - 3)
    )
    return equilibrium_population(q, rho, ux, uy) + perturbation


def generate_input(nx: int, ny: int) -> NDArray[np.float64]:
    """生成 shape 为 ``(9, ny, nx)`` 的确定性 ``float64`` 分布函数数组。"""

    validate_config(nx, ny, 1)
    distribution = np.empty((D2Q9_Q, ny, nx), dtype=np.float64)
    # q-major 布局让每个方向是一张连续的二维场，NumPy roll 和原生一维映射都清晰。
    for q in range(D2Q9_Q):
        for j in range(ny):
            for i in range(nx):
                distribution[q, j, i] = deterministic_distribution(q, i, j, nx, ny)
    return distribution


def _as_float64_distribution(
    distribution: NDArray[np.float64],
) -> NDArray[np.float64]:
    """返回 C-contiguous 的 ``float64`` D2Q9 分布函数数组。"""

    array = np.asarray(distribution, dtype=np.float64)
    if array.ndim != 3 or array.shape[0] != D2Q9_Q:
        raise ValueError("distribution must have shape (9, ny, nx)")
    _, ny, nx = array.shape
    validate_config(nx, ny, 1)
    # C-contiguous 保证 Python、NumPy、Numba 和原生实现的 q-major 语义一致。
    return np.ascontiguousarray(array)


def _run_lbm_loop_prepared(
    current: NDArray[np.float64],
    post_collision: NDArray[np.float64],
    next_state: NDArray[np.float64],
    num_steps: int,
) -> NDArray[np.float64]:
    """在预分配 NumPy 数组上用清晰嵌套循环执行 D2Q9 LBM。"""

    _, ny, nx = current.shape
    validate_config(nx, ny, num_steps)

    for _ in range(num_steps):
        # collision 阶段先在每个 lattice node 上从 9 个方向累加宏观变量。
        for j in range(ny):
            for i in range(nx):
                f0 = current[0, j, i]
                f1 = current[1, j, i]
                f2 = current[2, j, i]
                f3 = current[3, j, i]
                f4 = current[4, j, i]
                f5 = current[5, j, i]
                f6 = current[6, j, i]
                f7 = current[7, j, i]
                f8 = current[8, j, i]
                rho = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8
                inv_rho = 1.0 / rho
                ux = (f1 + f5 + f8 - f3 - f6 - f7) * inv_rho
                uy = (f2 + f5 + f6 - f4 - f7 - f8) * inv_rho

                # BGK collision 只写 post_collision，streaming 再从这个临时场读取。
                for q in range(D2Q9_Q):
                    feq = equilibrium_population(q, rho, ux, uy)
                    post_collision[q, j, i] = (
                        current[q, j, i]
                        - RELAXATION_OMEGA * (current[q, j, i] - feq)
                    )

        # pull streaming：目标节点从反方向的周期邻居拉取上一阶段 post_collision。
        for q in range(D2Q9_Q):
            cx = D2Q9_CX[q]
            cy = D2Q9_CY[q]
            for j in range(ny):
                source_j = (j - cy) % ny
                for i in range(nx):
                    source_i = (i - cx) % nx
                    next_state[q, j, i] = post_collision[q, source_j, source_i]

        current, next_state = next_state, current

    return current


def reference_lbm_d2q9(
    distribution: NDArray[np.float64],
    num_steps: int,
) -> NDArray[np.float64]:
    """使用清晰嵌套循环执行 D2Q9 BGK collision 和 periodic pull streaming。"""

    current = _as_float64_distribution(distribution).copy()
    _, ny, nx = current.shape
    validate_config(nx, ny, num_steps)
    post_collision = np.empty_like(current)
    next_state = np.empty_like(current)
    return _run_lbm_loop_prepared(
        current,
        post_collision,
        next_state,
        num_steps,
    ).copy()


def _run_pure_python_loop_prepared(
    current: list[list[list[float]]],
    post_collision: list[list[list[float]]],
    next_state: list[list[list[float]]],
    num_steps: int,
) -> list[list[list[float]]]:
    """在预分配 Python list 上运行显式循环 D2Q9 LBM。"""

    ny = len(current[0])
    nx = len(current[0][0]) if ny else 0
    validate_config(nx, ny, num_steps)

    for _ in range(num_steps):
        # list 版本完整展开宏观量累加，便于看到 q-major 数据流如何进入 BGK 碰撞。
        for j in range(ny):
            for i in range(nx):
                f0 = current[0][j][i]
                f1 = current[1][j][i]
                f2 = current[2][j][i]
                f3 = current[3][j][i]
                f4 = current[4][j][i]
                f5 = current[5][j][i]
                f6 = current[6][j][i]
                f7 = current[7][j][i]
                f8 = current[8][j][i]
                rho = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8
                inv_rho = 1.0 / rho
                ux = (f1 + f5 + f8 - f3 - f6 - f7) * inv_rho
                uy = (f2 + f5 + f6 - f4 - f7 - f8) * inv_rho

                for q in range(D2Q9_Q):
                    feq = equilibrium_population(q, rho, ux, uy)
                    post_collision[q][j][i] = (
                        current[q][j][i]
                        - RELAXATION_OMEGA * (current[q][j][i] - feq)
                    )

        # pull streaming 保持 periodic boundary，不额外存 ghost cells。
        for q in range(D2Q9_Q):
            cx = D2Q9_CX[q]
            cy = D2Q9_CY[q]
            for j in range(ny):
                source_j = (j - cy) % ny
                for i in range(nx):
                    source_i = (i - cx) % nx
                    next_state[q][j][i] = post_collision[q][source_j][source_i]

        current, next_state = next_state, current

    return current


def run_pure_python_loop_prepared(
    current: list[list[list[float]]],
    post_collision: list[list[list[float]]],
    next_state: list[list[list[float]]],
    num_steps: int,
) -> list[list[list[float]]]:
    """在预分配 Python list 上运行显式循环 D2Q9 LBM。"""

    return _run_pure_python_loop_prepared(
        current,
        post_collision,
        next_state,
        num_steps,
    )


def pure_python_loop(
    distribution: NDArray[np.float64],
    num_steps: int,
) -> NDArray[np.float64]:
    """使用 Python list 和显式三重循环运行 `lbm_d2q9`。"""

    array = _as_float64_distribution(distribution)
    _, ny, nx = array.shape
    validate_config(nx, ny, num_steps)
    # tolist() 故意进入 Python list 世界，用于衡量解释器循环和三维索引成本。
    current = array.tolist()
    post_collision = [
        [[0.0 for _ in range(nx)] for _ in range(ny)]
        for _ in range(D2Q9_Q)
    ]
    next_state = [
        [[0.0 for _ in range(nx)] for _ in range(ny)]
        for _ in range(D2Q9_Q)
    ]
    result = run_pure_python_loop_prepared(
        current,
        post_collision,
        next_state,
        num_steps,
    )
    return np.asarray(result, dtype=np.float64)


def run_numpy_vectorized_prepared(
    current: NDArray[np.float64],
    post_collision: NDArray[np.float64],
    next_state: NDArray[np.float64],
    rho: NDArray[np.float64],
    ux: NDArray[np.float64],
    uy: NDArray[np.float64],
    num_steps: int,
) -> NDArray[np.float64]:
    """在预分配 NumPy 数组上运行向量化 D2Q9 LBM。"""

    _, ny, nx = current.shape
    validate_config(nx, ny, num_steps)

    for _ in range(num_steps):
        # 宏观量是 9 个方向分布函数的局部矩，axis=0 对应 q 方向累加。
        np.sum(current, axis=0, out=rho)
        ux[:, :] = (
            current[1]
            + current[5]
            + current[8]
            - current[3]
            - current[6]
            - current[7]
        )
        uy[:, :] = (
            current[2]
            + current[5]
            + current[6]
            - current[4]
            - current[7]
            - current[8]
        )
        ux[:, :] /= rho
        uy[:, :] /= rho
        u2 = ux * ux + uy * uy

        for q in range(D2Q9_Q):
            cu = D2Q9_CX[q] * ux + D2Q9_CY[q] * uy
            feq = D2Q9_WEIGHTS[q] * rho * (
                1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2
            )
            post_collision[q, :, :] = (
                current[q]
                - RELAXATION_OMEGA * (current[q] - feq)
            )

        for q in range(D2Q9_Q):
            # np.roll 的正 shift 正好表达 pull streaming 的 periodic 位移。
            next_state[q, :, :] = np.roll(
                post_collision[q],
                shift=(D2Q9_CY[q], D2Q9_CX[q]),
                axis=(0, 1),
            )

        current, next_state = next_state, current

    return current


def numpy_vectorized(
    distribution: NDArray[np.float64],
    num_steps: int,
) -> NDArray[np.float64]:
    """使用 NumPy 矩运算和 ``np.roll`` 运行 `lbm_d2q9`。"""

    current = _as_float64_distribution(distribution).copy()
    _, ny, nx = current.shape
    post_collision = np.empty_like(current)
    next_state = np.empty_like(current)
    rho = np.empty((ny, nx), dtype=np.float64)
    ux = np.empty((ny, nx), dtype=np.float64)
    uy = np.empty((ny, nx), dtype=np.float64)
    return run_numpy_vectorized_prepared(
        current,
        post_collision,
        next_state,
        rho,
        ux,
        uy,
        num_steps,
    ).copy()


if njit is not None:

    @njit
    def _equilibrium_population_numba(q: int, rho: float, ux: float, uy: float) -> float:
        cx = float(D2Q9_CX[q])
        cy = float(D2Q9_CY[q])
        cu = cx * ux + cy * uy
        u2 = ux * ux + uy * uy
        return D2Q9_WEIGHTS[q] * rho * (
            1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2
        )

    @njit
    def _run_numba_jit_prepared(
        current: NDArray[np.float64],
        post_collision: NDArray[np.float64],
        next_state: NDArray[np.float64],
        rho_field: NDArray[np.float64],
        ux_field: NDArray[np.float64],
        uy_field: NDArray[np.float64],
        num_steps: int,
    ) -> NDArray[np.float64]:
        ny = current.shape[1]
        nx = current.shape[2]

        for _ in range(num_steps):
            # Numba 版本保留显式循环，避免 NumPy roll 分配临时数组。
            for j in range(ny):
                for i in range(nx):
                    f0 = current[0, j, i]
                    f1 = current[1, j, i]
                    f2 = current[2, j, i]
                    f3 = current[3, j, i]
                    f4 = current[4, j, i]
                    f5 = current[5, j, i]
                    f6 = current[6, j, i]
                    f7 = current[7, j, i]
                    f8 = current[8, j, i]
                    rho = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8
                    inv_rho = 1.0 / rho
                    ux = (f1 + f5 + f8 - f3 - f6 - f7) * inv_rho
                    uy = (f2 + f5 + f6 - f4 - f7 - f8) * inv_rho
                    rho_field[j, i] = rho
                    ux_field[j, i] = ux
                    uy_field[j, i] = uy

                    for q in range(D2Q9_Q):
                        feq = _equilibrium_population_numba(q, rho, ux, uy)
                        post_collision[q, j, i] = (
                            current[q, j, i]
                            - RELAXATION_OMEGA * (current[q, j, i] - feq)
                        )

            for q in range(D2Q9_Q):
                cx = D2Q9_CX[q]
                cy = D2Q9_CY[q]
                for j in range(ny):
                    source_j = (j - cy) % ny
                    for i in range(nx):
                        source_i = (i - cx) % nx
                        next_state[q, j, i] = post_collision[q, source_j, source_i]

            current, next_state = next_state, current

        return current

else:
    _run_numba_jit_prepared = None


def run_numba_jit_prepared(
    current: NDArray[np.float64],
    post_collision: NDArray[np.float64],
    next_state: NDArray[np.float64],
    rho: NDArray[np.float64],
    ux: NDArray[np.float64],
    uy: NDArray[np.float64],
    num_steps: int,
) -> NDArray[np.float64]:
    """在预分配 NumPy 数组上运行 Numba JIT 显式循环 D2Q9 LBM。"""

    if _run_numba_jit_prepared is None:
        raise RuntimeError("numba is not available")
    validate_config(current.shape[2], current.shape[1], num_steps)
    return _run_numba_jit_prepared(
        current,
        post_collision,
        next_state,
        rho,
        ux,
        uy,
        num_steps,
    )


def numba_jit(
    distribution: NDArray[np.float64],
    num_steps: int,
) -> NDArray[np.float64]:
    """使用 Numba JIT 后的显式循环运行 `lbm_d2q9`。"""

    current = _as_float64_distribution(distribution).copy()
    _, ny, nx = current.shape
    post_collision = np.empty_like(current)
    next_state = np.empty_like(current)
    rho = np.empty((ny, nx), dtype=np.float64)
    ux = np.empty((ny, nx), dtype=np.float64)
    uy = np.empty((ny, nx), dtype=np.float64)
    return run_numba_jit_prepared(
        current,
        post_collision,
        next_state,
        rho,
        ux,
        uy,
        num_steps,
    ).copy()


# runner 通过这个表按名称选择实现，CSV 中的 implementation 字段也来自这些 key。
PYTHON_IMPLEMENTATIONS: dict[str, Callable[[NDArray[np.float64], int], NDArray[np.float64]]] = {
    "pure_python_loop": pure_python_loop,
    "numpy_vectorized": numpy_vectorized,
    "numba_jit": numba_jit,
}


def compute_python_implementation(
    name: str,
    distribution: NDArray[np.float64],
    num_steps: int,
) -> NDArray[np.float64]:
    """按 implementation 名称运行一个 Python 版本。"""

    try:
        implementation = PYTHON_IMPLEMENTATIONS[name]
    except KeyError as exc:
        known = ", ".join(sorted(PYTHON_IMPLEMENTATIONS))
        raise ValueError(f"unknown Python implementation {name!r}; known: {known}") from exc
    return implementation(distribution, num_steps)


def warm_up_numba(distribution: NDArray[np.float64], num_steps: int) -> None:
    """提前触发 Numba 编译，避免首次 JIT 时间混入 kernel timing。"""

    current = _as_float64_distribution(distribution).copy()
    _, ny, nx = current.shape
    post_collision = np.empty_like(current)
    next_state = np.empty_like(current)
    rho = np.empty((ny, nx), dtype=np.float64)
    ux = np.empty((ny, nx), dtype=np.float64)
    uy = np.empty((ny, nx), dtype=np.float64)
    run_numba_jit_prepared(
        current,
        post_collision,
        next_state,
        rho,
        ux,
        uy,
        num_steps,
    )
