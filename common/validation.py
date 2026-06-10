"""数值验证指标的通用计算工具。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class ValidationMetrics:
    """保存一次实现输出相对 reference 输出的核心误差指标。"""

    max_abs_error: float
    relative_l2_error: float
    checksum: float

    def passed(self, max_abs_tol: float, relative_l2_tol: float) -> bool:
        """判断误差是否同时满足绝对误差和相对 L2 误差阈值。"""

        return (
            self.max_abs_error <= max_abs_tol
            and self.relative_l2_error <= relative_l2_tol
        )

    def as_dict(self) -> dict[str, float]:
        """返回适合 JSON 或 CSV 行组装的普通字典。"""

        return {
            "max_abs_error": self.max_abs_error,
            "relative_l2_error": self.relative_l2_error,
            "checksum": self.checksum,
        }


def array_checksum(values: ArrayLike) -> float:
    """用 ``float64`` 累加数组，提供轻量级输出指纹。"""

    # checksum 不是严格验证指标，只用于快速发现输出整体是否明显跑偏。
    array = np.asarray(values, dtype=np.float64)
    return float(np.sum(array, dtype=np.float64))


def validation_metrics(actual: ArrayLike, expected: ArrayLike) -> ValidationMetrics:
    """计算 ``actual`` 相对 ``expected`` 的误差和输出 checksum。

    两个数组必须具有相同 shape。相对 L2 误差使用 reference 的 L2 范数
    作为分母；当 reference 全零时，分母退化为 ``1.0``，避免除零。
    """

    actual_array = np.asarray(actual, dtype=np.float64)
    expected_array = np.asarray(expected, dtype=np.float64)
    # shape 不一致通常表示数组布局或输出读取有问题，应立即失败。
    if actual_array.shape != expected_array.shape:
        message = (
            "actual and expected must have the same shape: "
            f"{actual_array.shape} != {expected_array.shape}"
        )
        raise ValueError(message)

    difference = actual_array - expected_array
    # max_abs_error 能定位最坏点误差，relative_l2_error 反映整体场误差。
    max_abs_error = float(np.max(np.abs(difference)))
    expected_l2 = float(np.linalg.norm(expected_array.ravel()))
    denominator = expected_l2 if expected_l2 > 0.0 else 1.0
    relative_l2_error = float(np.linalg.norm(difference.ravel()) / denominator)

    return ValidationMetrics(
        max_abs_error=max_abs_error,
        relative_l2_error=relative_l2_error,
        checksum=array_checksum(actual_array),
    )
