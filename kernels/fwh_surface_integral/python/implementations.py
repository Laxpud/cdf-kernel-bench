"""`fwh_surface_integral` 的 Python 定义、输入生成和三类实现。

本文件固定第一版简化 FW-H surface integral benchmark 的数学定义。
输入是合成 surface face 几何、合成源项时间历程和远场 observer 位置；
输出是每个 observer 上的声压类时间信号。benchmark runner 会用这里的
reference 输出验证 pure Python、NumPy 和 Numba 实现。

这里不实现完整 Farassat 1A 或真实 FW-H 数据格式，只保留后处理计算中
常见且性能敏感的结构：retarded time 查找、线性插值和 surface face 积分。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import NDArray

try:
    from numba import njit
except ImportError:  # pragma: no cover - pyproject.toml 已声明 numba 依赖
    njit = None  # type: ignore[assignment]


# 这些常量定义 fwh_surface_integral 第一版实验；修改时必须同步文档和测试。
DEFAULT_NUM_FACES = 512
DEFAULT_NUM_OBSERVERS = 8
DEFAULT_NUM_TIME_SAMPLES = 128
DEFAULT_NUM_STEPS = 3
SOURCE_TIME_PADDING = 128
SOURCE_DT = 2.0e-4
SOUND_SPEED = 340.0
MAX_ABS_TOL = 1.0e-10
RELATIVE_L2_TOL = 1.0e-10
PRECISION = "float64"
DATA_LAYOUT = (
    "row_major_surface_time_history_faces_by_time_observers_by_time_output"
)
KERNEL_NAME = "fwh_surface_integral"
FOUR_PI = 4.0 * math.pi


@dataclass(frozen=True)
class FwhSurfaceIntegralConfig:
    """保存一次 `fwh_surface_integral` 运行所需的最小配置。"""

    num_faces: int = DEFAULT_NUM_FACES
    num_observers: int = DEFAULT_NUM_OBSERVERS
    num_time_samples: int = DEFAULT_NUM_TIME_SAMPLES
    num_steps: int = DEFAULT_NUM_STEPS

    @property
    def array_size(self) -> str:
        """返回 CSV 中使用的 observer-face 尺寸字符串。"""

        return f"{self.num_observers}x{self.num_faces}"

    @property
    def active_cells(self) -> int:
        """返回每个观测时间样本覆盖的 observer-face 组合数。"""

        return self.num_observers * self.num_faces

    @property
    def total_time_samples(self) -> int:
        """返回 repeated timing 中实际积分的观测时间样本总数。"""

        return self.num_time_samples * self.num_steps

    @property
    def source_time_samples(self) -> int:
        """返回合成源项时间历程的采样点数量。"""

        return self.num_time_samples + SOURCE_TIME_PADDING


@dataclass(frozen=True)
class FwhSurfaceIntegralInput:
    """保存简化 FW-H surface integral 所需的全部合成输入数组。"""

    centers: NDArray[np.float64]
    normals: NDArray[np.float64]
    areas: NDArray[np.float64]
    signal_history: NDArray[np.float64]
    observers: NDArray[np.float64]
    observer_times: NDArray[np.float64]
    source_dt: float = SOURCE_DT


def validate_config(
    num_faces: int,
    num_observers: int,
    num_time_samples: int,
    num_steps: int,
) -> FwhSurfaceIntegralConfig:
    """检查 surface、observer、时间采样和重复次数，并返回规范化配置。"""

    # 至少一个 face 和 observer 才能构成 surface-to-observer 积分。
    if num_faces < 1:
        raise ValueError("num_faces must be at least 1")
    if num_observers < 1:
        raise ValueError("num_observers must be at least 1")
    # 观测输出允许只有一个样本；线性插值所需的两个源项样本由源历史保证。
    if num_time_samples < 1:
        raise ValueError("num_time_samples must be at least 1")
    # steps 表示重复整段观测信号积分的次数，用于扩大计时工作量。
    if num_steps < 1:
        raise ValueError("num_steps must be at least 1")
    return FwhSurfaceIntegralConfig(
        num_faces=num_faces,
        num_observers=num_observers,
        num_time_samples=num_time_samples,
        num_steps=num_steps,
    )


def _normalize3(x: float, y: float, z: float) -> tuple[float, float, float]:
    """返回三维向量的单位方向。"""

    length = math.sqrt(x * x + y * y + z * z)
    if length == 0.0:
        raise ValueError("cannot normalize a zero vector")
    return x / length, y / length, z / length


def _source_value(face_index: int, time_value: float) -> float:
    """返回某个 face 在给定源时间上的确定性合成源项。"""

    phase = 0.17 * float(face_index % 19)
    frequency = 85.0 + 3.0 * float(face_index % 11)
    amplitude = 1.0 + 0.05 * float((face_index % 7) - 3)
    return amplitude * (
        math.sin(2.0 * math.pi * frequency * time_value + phase)
        + 0.25 * math.cos(math.pi * frequency * time_value + 0.5 * phase)
    )


def generate_input(
    num_faces: int,
    num_observers: int,
    num_time_samples: int,
) -> FwhSurfaceIntegralInput:
    """生成确定性的合成 surface 几何、源时间历程和 observer 采样。"""

    config = validate_config(num_faces, num_observers, num_time_samples, 1)
    centers = np.empty((config.num_faces, 3), dtype=np.float64)
    normals = np.empty((config.num_faces, 3), dtype=np.float64)
    areas = np.empty(config.num_faces, dtype=np.float64)
    observers = np.empty((config.num_observers, 3), dtype=np.float64)

    # surface face 分布在一个轻微起伏的椭圆柱面上，避免距离和方向性退化成常数。
    for face_index in range(config.num_faces):
        angle = 2.0 * math.pi * (float(face_index) + 0.5) / float(config.num_faces)
        z_fraction = (float((17 * face_index) % config.num_faces) + 0.5) / float(
            config.num_faces,
        )
        z = -0.45 + 0.90 * z_fraction
        radius = 1.0 + 0.08 * math.cos(3.0 * angle)
        centers[face_index, 0] = radius * math.cos(angle)
        centers[face_index, 1] = 0.75 * radius * math.sin(angle)
        centers[face_index, 2] = z
        nx, ny, nz = _normalize3(math.cos(angle), math.sin(angle), 0.20 * math.sin(z))
        normals[face_index, 0] = nx
        normals[face_index, 1] = ny
        normals[face_index, 2] = nz
        areas[face_index] = FOUR_PI / float(config.num_faces) * (
            1.0 + 0.02 * float((face_index % 5) - 2)
        )

    # observers 放在远场圆周上，z 方向轻微错开，让传播距离覆盖多个插值位置。
    for observer_index in range(config.num_observers):
        angle = 2.0 * math.pi * float(observer_index) / float(config.num_observers)
        observers[observer_index, 0] = 6.0 * math.cos(angle)
        observers[observer_index, 1] = 6.0 * math.sin(angle)
        observers[observer_index, 2] = 0.35 * float((observer_index % 3) - 1)

    # 观测时间从最大传播延迟之后开始，确保早期样本也能访问有效 retarded time。
    max_delay = 0.0
    for observer_index in range(config.num_observers):
        for face_index in range(config.num_faces):
            dx = observers[observer_index, 0] - centers[face_index, 0]
            dy = observers[observer_index, 1] - centers[face_index, 1]
            dz = observers[observer_index, 2] - centers[face_index, 2]
            max_delay = max(max_delay, math.sqrt(dx * dx + dy * dy + dz * dz) / SOUND_SPEED)
    observer_start = max_delay + 2.0 * SOURCE_DT
    observer_times = observer_start + SOURCE_DT * np.arange(
        config.num_time_samples,
        dtype=np.float64,
    )

    signal_history = np.empty(
        (config.num_faces, config.source_time_samples),
        dtype=np.float64,
    )
    # 源项时间历程是 row-major 的 (face, time)，每个 face 的时间序列连续。
    for face_index in range(config.num_faces):
        for time_index in range(config.source_time_samples):
            signal_history[face_index, time_index] = _source_value(
                face_index,
                float(time_index) * SOURCE_DT,
            )

    return FwhSurfaceIntegralInput(
        centers=centers,
        normals=normals,
        areas=areas,
        signal_history=signal_history,
        observers=observers,
        observer_times=observer_times,
        source_dt=SOURCE_DT,
    )


def _as_valid_input(data: FwhSurfaceIntegralInput) -> FwhSurfaceIntegralInput:
    """返回 C-contiguous 的 ``float64`` 输入数组视图或副本。"""

    centers = np.ascontiguousarray(data.centers, dtype=np.float64)
    normals = np.ascontiguousarray(data.normals, dtype=np.float64)
    areas = np.ascontiguousarray(data.areas, dtype=np.float64)
    signal_history = np.ascontiguousarray(data.signal_history, dtype=np.float64)
    observers = np.ascontiguousarray(data.observers, dtype=np.float64)
    observer_times = np.ascontiguousarray(data.observer_times, dtype=np.float64)

    num_faces = centers.shape[0]
    num_observers = observers.shape[0]
    num_time_samples = observer_times.shape[0]
    validate_config(num_faces, num_observers, num_time_samples, 1)
    if centers.shape != (num_faces, 3):
        raise ValueError("centers must have shape (num_faces, 3)")
    if normals.shape != (num_faces, 3):
        raise ValueError("normals must have shape (num_faces, 3)")
    if areas.shape != (num_faces,):
        raise ValueError("areas must have shape (num_faces,)")
    if signal_history.ndim != 2 or signal_history.shape[0] != num_faces:
        raise ValueError("signal_history must have shape (num_faces, num_source_times)")
    if signal_history.shape[1] < 2:
        raise ValueError("signal_history must contain at least two time samples")
    if observers.shape != (num_observers, 3):
        raise ValueError("observers must have shape (num_observers, 3)")
    if data.source_dt <= 0.0:
        raise ValueError("source_dt must be positive")

    return FwhSurfaceIntegralInput(
        centers=centers,
        normals=normals,
        areas=areas,
        signal_history=signal_history,
        observers=observers,
        observer_times=observer_times,
        source_dt=float(data.source_dt),
    )


def linear_interpolate_history(
    samples: NDArray[np.float64],
    retarded_time: float,
    source_dt: float,
) -> float:
    """在一条均匀采样源时间历程上按 retarded time 做线性插值。"""

    if source_dt <= 0.0:
        raise ValueError("source_dt must be positive")
    values = np.asarray(samples, dtype=np.float64)
    if values.ndim != 1 or values.shape[0] < 2:
        raise ValueError("samples must be a 1D array with at least two values")
    scaled = retarded_time / source_dt
    lower = math.floor(scaled)
    if lower < 0 or lower >= values.shape[0] - 1:
        return 0.0
    fraction = scaled - float(lower)
    return float((1.0 - fraction) * values[lower] + fraction * values[lower + 1])


def _interpolate_sample_list(
    samples: list[float],
    retarded_time: float,
    source_dt: float,
) -> float:
    """为 pure Python list 实现执行单点线性插值。"""

    scaled = retarded_time / source_dt
    lower = math.floor(scaled)
    if lower < 0 or lower >= len(samples) - 1:
        return 0.0
    fraction = scaled - float(lower)
    return (1.0 - fraction) * samples[lower] + fraction * samples[lower + 1]


def reference_fwh_surface_integral(
    data: FwhSurfaceIntegralInput,
    num_steps: int,
) -> NDArray[np.float64]:
    """使用清晰三重循环计算简化 retarded-time surface integral。

    输出 shape 为 ``(num_observers, num_time_samples)``。每个输出点遍历所有
    surface faces，计算传播距离、retarded time、源项线性插值和面积加权贡献。
    """

    prepared = _as_valid_input(data)
    config = validate_config(
        prepared.centers.shape[0],
        prepared.observers.shape[0],
        prepared.observer_times.shape[0],
        num_steps,
    )
    output = np.empty(
        (config.num_observers, config.num_time_samples),
        dtype=np.float64,
    )

    for _ in range(config.num_steps):
        # steps 只重复同一段积分以扩大计时量，不推进源项或 observer 时间。
        for observer_index in range(config.num_observers):
            observer = prepared.observers[observer_index]
            for time_index in range(config.num_time_samples):
                observer_time = prepared.observer_times[time_index]
                accumulator = 0.0
                for face_index in range(config.num_faces):
                    dx = observer[0] - prepared.centers[face_index, 0]
                    dy = observer[1] - prepared.centers[face_index, 1]
                    dz = observer[2] - prepared.centers[face_index, 2]
                    radius = math.sqrt(dx * dx + dy * dy + dz * dz)
                    directivity = (
                        prepared.normals[face_index, 0] * dx
                        + prepared.normals[face_index, 1] * dy
                        + prepared.normals[face_index, 2] * dz
                    ) / radius
                    retarded_time = observer_time - radius / SOUND_SPEED
                    source_value = linear_interpolate_history(
                        prepared.signal_history[face_index],
                        retarded_time,
                        prepared.source_dt,
                    )
                    accumulator += (
                        prepared.areas[face_index]
                        * directivity
                        * source_value
                        / (FOUR_PI * radius)
                    )
                output[observer_index, time_index] = accumulator

    return output.copy()


def run_pure_python_loop_prepared(
    centers: list[list[float]],
    normals: list[list[float]],
    areas: list[float],
    signal_history: list[list[float]],
    observers: list[list[float]],
    observer_times: list[float],
    source_dt: float,
    output: list[list[float]],
    num_steps: int,
) -> list[list[float]]:
    """在预分配 Python list 上运行显式三重循环 surface integral。"""

    config = validate_config(len(centers), len(observers), len(observer_times), num_steps)

    for _ in range(config.num_steps):
        # 三重循环顺序固定为 observer -> time -> face，便于读者定位积分边界。
        for observer_index in range(config.num_observers):
            observer = observers[observer_index]
            output_row = output[observer_index]
            for time_index in range(config.num_time_samples):
                observer_time = observer_times[time_index]
                accumulator = 0.0
                for face_index in range(config.num_faces):
                    center = centers[face_index]
                    normal = normals[face_index]
                    dx = observer[0] - center[0]
                    dy = observer[1] - center[1]
                    dz = observer[2] - center[2]
                    radius = math.sqrt(dx * dx + dy * dy + dz * dz)
                    directivity = (
                        normal[0] * dx + normal[1] * dy + normal[2] * dz
                    ) / radius
                    retarded_time = observer_time - radius / SOUND_SPEED
                    source_value = _interpolate_sample_list(
                        signal_history[face_index],
                        retarded_time,
                        source_dt,
                    )
                    accumulator += (
                        areas[face_index]
                        * directivity
                        * source_value
                        / (FOUR_PI * radius)
                    )
                output_row[time_index] = accumulator

    return output


def pure_python_loop(
    data: FwhSurfaceIntegralInput,
    num_steps: int,
) -> NDArray[np.float64]:
    """使用 Python list 和显式三重循环计算简化 FW-H surface integral。"""

    prepared = _as_valid_input(data)
    validate_config(
        prepared.centers.shape[0],
        prepared.observers.shape[0],
        prepared.observer_times.shape[0],
        num_steps,
    )
    # tolist() 故意进入 Python list 世界，用于衡量解释器循环和插值开销。
    centers = prepared.centers.tolist()
    normals = prepared.normals.tolist()
    areas = prepared.areas.tolist()
    signal_history = prepared.signal_history.tolist()
    observers = prepared.observers.tolist()
    observer_times = prepared.observer_times.tolist()
    output = [
        [0.0 for _ in range(len(observer_times))]
        for _ in range(len(observers))
    ]
    result = run_pure_python_loop_prepared(
        centers,
        normals,
        areas,
        signal_history,
        observers,
        observer_times,
        prepared.source_dt,
        output,
        num_steps,
    )
    return np.asarray(result, dtype=np.float64)


def _interpolate_faces_numpy(
    signal_history: NDArray[np.float64],
    retarded_times: NDArray[np.float64],
    source_dt: float,
) -> NDArray[np.float64]:
    """对所有 face 的 retarded time 同时做线性插值。"""

    scaled = retarded_times / source_dt
    lower = np.floor(scaled).astype(np.int64)
    valid = (lower >= 0) & (lower < signal_history.shape[1] - 1)
    lower_clipped = np.clip(lower, 0, signal_history.shape[1] - 2)
    fraction = scaled - lower.astype(np.float64)
    face_indices = np.arange(signal_history.shape[0])
    left = signal_history[face_indices, lower_clipped]
    right = signal_history[face_indices, lower_clipped + 1]
    samples = (1.0 - fraction) * left + fraction * right
    return np.where(valid, samples, 0.0)


def run_numpy_vectorized_prepared(
    data: FwhSurfaceIntegralInput,
    output: NDArray[np.float64],
    num_steps: int,
) -> NDArray[np.float64]:
    """在预分配 NumPy 数组上运行 face 方向向量化的 surface integral。"""

    prepared = _as_valid_input(data)
    config = validate_config(
        prepared.centers.shape[0],
        prepared.observers.shape[0],
        prepared.observer_times.shape[0],
        num_steps,
    )
    if output.shape != (config.num_observers, config.num_time_samples):
        raise ValueError("output has an unexpected shape")

    for _ in range(config.num_steps):
        # NumPy 版本保留 observer/time 外层循环，在 face 方向使用向量化插值和求和。
        for observer_index in range(config.num_observers):
            displacement = prepared.observers[observer_index] - prepared.centers
            radius = np.sqrt(np.sum(displacement * displacement, axis=1))
            directivity = np.sum(prepared.normals * displacement, axis=1) / radius
            weights = prepared.areas * directivity / (FOUR_PI * radius)
            delays = radius / SOUND_SPEED
            for time_index in range(config.num_time_samples):
                retarded_times = prepared.observer_times[time_index] - delays
                source_values = _interpolate_faces_numpy(
                    prepared.signal_history,
                    retarded_times,
                    prepared.source_dt,
                )
                output[observer_index, time_index] = float(np.sum(weights * source_values))

    return output


def numpy_vectorized(
    data: FwhSurfaceIntegralInput,
    num_steps: int,
) -> NDArray[np.float64]:
    """使用 NumPy 向量化 face 求和计算简化 FW-H surface integral。"""

    prepared = _as_valid_input(data)
    output = np.empty(
        (prepared.observers.shape[0], prepared.observer_times.shape[0]),
        dtype=np.float64,
    )
    return run_numpy_vectorized_prepared(prepared, output, num_steps).copy()


if njit is not None:

    @njit
    def _run_numba_jit_prepared(
        centers: NDArray[np.float64],
        normals: NDArray[np.float64],
        areas: NDArray[np.float64],
        signal_history: NDArray[np.float64],
        observers: NDArray[np.float64],
        observer_times: NDArray[np.float64],
        source_dt: float,
        output: NDArray[np.float64],
        num_steps: int,
    ) -> NDArray[np.float64]:
        num_faces = centers.shape[0]
        num_observers = observers.shape[0]
        num_time_samples = observer_times.shape[0]
        num_source_times = signal_history.shape[1]

        for _ in range(num_steps):
            # JIT 版本保留显式三重循环，减少 Python 解释器开销但保持数学定义相同。
            for observer_index in range(num_observers):
                ox = observers[observer_index, 0]
                oy = observers[observer_index, 1]
                oz = observers[observer_index, 2]
                for time_index in range(num_time_samples):
                    observer_time = observer_times[time_index]
                    accumulator = 0.0
                    for face_index in range(num_faces):
                        dx = ox - centers[face_index, 0]
                        dy = oy - centers[face_index, 1]
                        dz = oz - centers[face_index, 2]
                        radius = math.sqrt(dx * dx + dy * dy + dz * dz)
                        directivity = (
                            normals[face_index, 0] * dx
                            + normals[face_index, 1] * dy
                            + normals[face_index, 2] * dz
                        ) / radius
                        retarded_time = observer_time - radius / SOUND_SPEED
                        scaled = retarded_time / source_dt
                        lower = math.floor(scaled)
                        source_value = 0.0
                        if lower >= 0 and lower < num_source_times - 1:
                            fraction = scaled - float(lower)
                            source_value = (
                                (1.0 - fraction) * signal_history[face_index, lower]
                                + fraction * signal_history[face_index, lower + 1]
                            )
                        accumulator += (
                            areas[face_index]
                            * directivity
                            * source_value
                            / (FOUR_PI * radius)
                        )
                    output[observer_index, time_index] = accumulator

        return output

else:
    _run_numba_jit_prepared = None


def run_numba_jit_prepared(
    data: FwhSurfaceIntegralInput,
    output: NDArray[np.float64],
    num_steps: int,
) -> NDArray[np.float64]:
    """在预分配 NumPy 数组上运行 Numba JIT 显式循环实现。"""

    if _run_numba_jit_prepared is None:
        raise RuntimeError("numba is not available")
    prepared = _as_valid_input(data)
    validate_config(
        prepared.centers.shape[0],
        prepared.observers.shape[0],
        prepared.observer_times.shape[0],
        num_steps,
    )
    return _run_numba_jit_prepared(
        prepared.centers,
        prepared.normals,
        prepared.areas,
        prepared.signal_history,
        prepared.observers,
        prepared.observer_times,
        prepared.source_dt,
        output,
        num_steps,
    )


def numba_jit(
    data: FwhSurfaceIntegralInput,
    num_steps: int,
) -> NDArray[np.float64]:
    """使用 Numba JIT 后的显式循环计算简化 FW-H surface integral。"""

    prepared = _as_valid_input(data)
    output = np.empty(
        (prepared.observers.shape[0], prepared.observer_times.shape[0]),
        dtype=np.float64,
    )
    return run_numba_jit_prepared(prepared, output, num_steps).copy()


# runner 通过这个表按名称选择实现，CSV 中的 implementation 字段也来自这些 key。
PYTHON_IMPLEMENTATIONS: dict[
    str,
    Callable[[FwhSurfaceIntegralInput, int], NDArray[np.float64]],
] = {
    "pure_python_loop": pure_python_loop,
    "numpy_vectorized": numpy_vectorized,
    "numba_jit": numba_jit,
}


def compute_python_implementation(
    name: str,
    data: FwhSurfaceIntegralInput,
    num_steps: int,
) -> NDArray[np.float64]:
    """按 implementation 名称运行一个 Python 版本。"""

    try:
        implementation = PYTHON_IMPLEMENTATIONS[name]
    except KeyError as exc:
        known = ", ".join(sorted(PYTHON_IMPLEMENTATIONS))
        raise ValueError(f"unknown Python implementation {name!r}; known: {known}") from exc
    return implementation(data, num_steps)


def warm_up_numba(data: FwhSurfaceIntegralInput, num_steps: int) -> None:
    """提前触发 Numba 编译，避免首次 JIT 时间混入 kernel timing。"""

    prepared = _as_valid_input(data)
    output = np.empty(
        (prepared.observers.shape[0], prepared.observer_times.shape[0]),
        dtype=np.float64,
    )
    run_numba_jit_prepared(prepared, output, num_steps)
