"""`scalar_advection2d` 的统一验证和 benchmark runner。

本文件负责组织二维标量对流 residual benchmark 的完整 Python 侧闭环：
生成输入、构造 reference、验证 pure Python/NumPy/Numba 输出、重复计时并写出 CSV。
具体数学公式和实现细节放在 ``kernels/scalar_advection2d/`` 中。
"""

from __future__ import annotations

import argparse
import csv
import platform
import statistics
import sys
import time
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
from numpy.typing import NDArray

from common.validation import ValidationMetrics, validation_metrics
from kernels.scalar_advection2d.python import (
    DATA_LAYOUT,
    DEFAULT_NUM_STEPS,
    DEFAULT_NX,
    DEFAULT_NY,
    KERNEL_NAME,
    MAX_ABS_TOL,
    PRECISION,
    PYTHON_IMPLEMENTATIONS,
    RELATIVE_L2_TOL,
    generate_input,
    reference_scalar_advection2d,
    run_numba_jit_prepared,
    run_numpy_vectorized_prepared,
    run_pure_python_loop_prepared,
    validate_config,
    warm_up_numba,
)


# CSV schema 复用 laplacian2d 的字段，便于后续跨 kernel 汇总。
CSV_FIELDS = [
    "kernel_name",
    "language",
    "implementation",
    "compiler_or_runtime",
    "compiler_flags",
    "precision",
    "data_layout",
    "array_size",
    "num_steps",
    "max_abs_error",
    "relative_l2_error",
    "checksum",
    "runs",
    "wall_time_seconds",
    "time_per_step_seconds",
    "throughput_mcells_per_second",
    "validation_passed",
]

DEFAULT_IMPLEMENTATIONS = tuple(PYTHON_IMPLEMENTATIONS)
DEFAULT_OUTPUT_PATH = Path("results") / KERNEL_NAME / "benchmarks" / "latest.csv"


@dataclass(frozen=True)
class TimingSummary:
    """保存 repeated timing 的统计结果。"""

    samples: tuple[float, ...]
    wall_time_seconds: float
    time_per_step_seconds: float
    throughput_mcells_per_second: float


def _format_float(value: float | None) -> str:
    """以稳定科学计数法格式化浮点数，缺失值返回空字符串。"""

    if value is None:
        return ""
    return f"{value:.17e}"


def python_runtime_label(implementation: str) -> str:
    """返回 Python 实现对应的运行时标签。"""

    # NumPy、Numba 和 CPython 循环的性能含义不同，CSV 中必须分开记录。
    if implementation == "numpy_vectorized":
        return f"NumPy {np.__version__}"
    if implementation == "numba_jit":
        try:
            return f"Numba {metadata.version('numba')}"
        except metadata.PackageNotFoundError:
            return "Numba unavailable"
    return f"CPython {platform.python_version()}"


def build_result_row(
    *,
    config: Any,
    language: str,
    implementation: str,
    compiler_or_runtime: str,
    compiler_flags: str,
    metrics: ValidationMetrics,
    runs: int,
    timing: TimingSummary | None,
    validation_passed: bool,
) -> dict[str, str]:
    """组装一行 CSV 结果；验证失败时不填入正式计时字段。"""

    # 验证失败仍保留误差和 checksum，正式 timing 字段留空以避免被误用。
    return {
        "kernel_name": KERNEL_NAME,
        "language": language,
        "implementation": implementation,
        "compiler_or_runtime": compiler_or_runtime,
        "compiler_flags": compiler_flags,
        "precision": PRECISION,
        "data_layout": DATA_LAYOUT,
        "array_size": config.array_size,
        "num_steps": str(config.num_steps),
        "max_abs_error": _format_float(metrics.max_abs_error),
        "relative_l2_error": _format_float(metrics.relative_l2_error),
        "checksum": _format_float(metrics.checksum),
        "runs": str(runs),
        "wall_time_seconds": _format_float(
            timing.wall_time_seconds if validation_passed and timing else None,
        ),
        "time_per_step_seconds": _format_float(
            timing.time_per_step_seconds if validation_passed and timing else None,
        ),
        "throughput_mcells_per_second": _format_float(
            timing.throughput_mcells_per_second
            if validation_passed and timing
            else None,
        ),
        "validation_passed": str(validation_passed).lower(),
    }


def parse_implementations(raw_value: str) -> list[str]:
    """解析逗号分隔的 Python implementation 列表。"""

    selected = [part.strip() for part in raw_value.split(",") if part.strip()]
    if not selected:
        raise ValueError("at least one implementation must be selected")

    unknown = sorted(set(selected) - set(PYTHON_IMPLEMENTATIONS))
    if unknown:
        known = ", ".join(sorted(PYTHON_IMPLEMENTATIONS))
        raise ValueError(f"unknown implementation(s): {unknown}; known: {known}")
    return selected


def _time_repeated(
    *,
    setup: Callable[[], Any],
    run: Callable[[Any], Any],
    warmups: int,
    runs: int,
    active_cells: int,
    num_steps: int,
) -> TimingSummary:
    """执行 warm-up 与 repeated timing，计时区间只包住核心 residual kernel。"""

    if warmups < 0:
        raise ValueError("warmups must be non-negative")
    if runs < 1:
        raise ValueError("runs must be at least 1")

    # warm-up 不进入统计样本，用于稳定缓存、分支预测和 JIT 后执行状态。
    for _ in range(warmups):
        run(setup())

    samples: list[float] = []
    for _ in range(runs):
        # 每个样本都从同一份内部场开始，避免前一次 residual 输出影响下一次计时。
        state = setup()
        started_at = time.perf_counter()
        run(state)
        samples.append(time.perf_counter() - started_at)

    wall_time_seconds = statistics.median(samples)
    time_per_step_seconds = wall_time_seconds / float(num_steps)
    throughput = active_cells * num_steps / wall_time_seconds / 1.0e6
    return TimingSummary(
        samples=tuple(samples),
        wall_time_seconds=wall_time_seconds,
        time_per_step_seconds=time_per_step_seconds,
        throughput_mcells_per_second=throughput,
    )


def time_python_implementation(
    implementation: str,
    input_field: NDArray[np.float64],
    *,
    num_steps: int,
    warmups: int,
    runs: int,
) -> TimingSummary:
    """按 implementation 类型计时一个 Python residual kernel。"""

    config = validate_config(input_field.shape[1], input_field.shape[0], num_steps)
    ny, nx = input_field.shape

    if implementation == "pure_python_loop":
        # pure Python 使用 list[list[float]]，计时包含 ghost 填充和 residual 双重循环。
        base_rows = input_field.tolist()

        def setup() -> tuple[list[list[float]], list[list[float]], list[list[float]]]:
            current = [row[:] for row in base_rows]
            ghost = [[0.0 for _ in range(nx + 2)] for _ in range(ny + 2)]
            residual = [[0.0 for _ in range(nx)] for _ in range(ny)]
            return current, ghost, residual

        def run(
            state: tuple[list[list[float]], list[list[float]], list[list[float]]],
        ) -> Any:
            return run_pure_python_loop_prepared(
                state[0],
                state[1],
                state[2],
                num_steps,
            )

    elif implementation == "numpy_vectorized":
        # NumPy 版本复用工作数组，计时只覆盖 ghost 填充和切片 residual 表达式。
        current = np.empty_like(input_field)
        ghost = np.empty((ny + 2, nx + 2), dtype=np.float64)
        residual = np.empty_like(input_field)

        def setup() -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
            np.copyto(current, input_field)
            return current, ghost, residual

        def run(
            state: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
        ) -> Any:
            return run_numpy_vectorized_prepared(
                state[0],
                state[1],
                state[2],
                num_steps,
            )

    elif implementation == "numba_jit":
        # 首次 JIT 编译不属于 kernel timing，因此进入 repeated timing 前先预热。
        warm_up_numba(input_field, num_steps)
        current = np.empty_like(input_field)
        ghost = np.empty((ny + 2, nx + 2), dtype=np.float64)
        residual = np.empty_like(input_field)

        def setup() -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
            np.copyto(current, input_field)
            return current, ghost, residual

        def run(
            state: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
        ) -> Any:
            return run_numba_jit_prepared(
                state[0],
                state[1],
                state[2],
                num_steps,
            )

    else:
        raise ValueError(f"unknown implementation: {implementation}")

    return _time_repeated(
        setup=setup,
        run=run,
        warmups=warmups,
        runs=runs,
        active_cells=config.active_cells,
        num_steps=num_steps,
    )


def validate_python_implementations(
    implementations: Iterable[str],
    input_field: NDArray[np.float64],
    reference: NDArray[np.float64],
    *,
    num_steps: int,
    max_abs_tol: float,
    relative_l2_tol: float,
) -> dict[str, tuple[ValidationMetrics, bool]]:
    """验证一组 Python implementation 与 reference 的一致性。"""

    results: dict[str, tuple[ValidationMetrics, bool]] = {}
    for implementation in implementations:
        # 每个实现都与 reference 比较，而不是彼此互相充当基准。
        actual = PYTHON_IMPLEMENTATIONS[implementation](input_field, num_steps)
        metrics = validation_metrics(actual, reference)
        results[implementation] = (
            metrics,
            metrics.passed(max_abs_tol, relative_l2_tol),
        )
    return results


def print_validation_result(
    implementation: str,
    metrics: ValidationMetrics,
    validation_passed: bool,
) -> None:
    """输出单个实现的验证结果，便于命令行 smoke test 检查。"""

    print(
        f"{implementation}: "
        f"max_abs_error={metrics.max_abs_error:.17e} "
        f"relative_l2_error={metrics.relative_l2_error:.17e} "
        f"checksum={metrics.checksum:.17e} "
        f"validation_passed={str(validation_passed).lower()}",
    )


def write_csv(rows: list[dict[str, str]], output_path: Path) -> None:
    """将 benchmark 结果写入 CSV，必要时创建父目录。"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    """为 validate 和 bench 子命令添加共享参数。"""

    # validate 和 bench 使用同一组数学定义参数，确保验证对象就是计时对象。
    parser.add_argument("--nx", type=int, default=DEFAULT_NX, help="grid width")
    parser.add_argument("--ny", type=int, default=DEFAULT_NY, help="grid height")
    parser.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_NUM_STEPS,
        help="number of repeated residual evaluations",
    )
    parser.add_argument(
        "--implementations",
        default=",".join(DEFAULT_IMPLEMENTATIONS),
        help="comma-separated Python implementations to run",
    )
    parser.add_argument(
        "--max-abs-tol",
        type=float,
        default=MAX_ABS_TOL,
        help="maximum absolute error tolerance",
    )
    parser.add_argument(
        "--relative-l2-tol",
        type=float,
        default=RELATIVE_L2_TOL,
        help="relative L2 error tolerance",
    )


def build_parser() -> argparse.ArgumentParser:
    """构造 `scalar_advection2d` runner 的命令行解析器。"""

    parser = argparse.ArgumentParser(
        description="Validate and benchmark the scalar_advection2d kernel.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_parser = subparsers.add_parser("validate", help="validate outputs")
    add_common_arguments(validate_parser)
    validate_parser.set_defaults(func=run_validate_command)

    bench_parser = subparsers.add_parser("bench", help="run repeated timings")
    add_common_arguments(bench_parser)
    bench_parser.add_argument("--warmups", type=int, default=1, help="warm-up runs")
    bench_parser.add_argument("--runs", type=int, default=5, help="timed runs")
    bench_parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="CSV output path",
    )
    bench_parser.set_defaults(func=run_bench_command)

    return parser


def _build_input_and_reference(
    args: argparse.Namespace,
) -> tuple[Any, NDArray[np.float64], NDArray[np.float64], list[str]]:
    """根据 CLI 参数生成输入、reference 输出和 implementation 列表。"""

    config = validate_config(args.nx, args.ny, args.steps)
    implementations = parse_implementations(args.implementations)
    # 输入和 reference 在计时前生成；这些工作不属于 kernel timing。
    input_field = generate_input(config.nx, config.ny)
    reference = reference_scalar_advection2d(input_field, config.num_steps)
    return config, input_field, reference, implementations


def run_validate_command(args: argparse.Namespace) -> int:
    """执行 validate 子命令。"""

    config, input_field, reference, implementations = _build_input_and_reference(args)

    python_results = validate_python_implementations(
        implementations,
        input_field,
        reference,
        num_steps=config.num_steps,
        max_abs_tol=args.max_abs_tol,
        relative_l2_tol=args.relative_l2_tol,
    )
    failed = False
    for implementation in implementations:
        metrics, validation_passed = python_results[implementation]
        print_validation_result(implementation, metrics, validation_passed)
        failed = failed or not validation_passed

    return 1 if failed else 0


def run_bench_command(args: argparse.Namespace) -> int:
    """执行 bench 子命令并写出 CSV。"""

    config, input_field, reference, implementations = _build_input_and_reference(args)

    rows: list[dict[str, str]] = []
    # bench 也先验证；只有 validation_passed=true 的实现才会进入 timing。
    python_results = validate_python_implementations(
        implementations,
        input_field,
        reference,
        num_steps=config.num_steps,
        max_abs_tol=args.max_abs_tol,
        relative_l2_tol=args.relative_l2_tol,
    )
    for implementation in implementations:
        metrics, validation_passed = python_results[implementation]
        timing = None
        if validation_passed:
            timing = time_python_implementation(
                implementation,
                input_field,
                num_steps=config.num_steps,
                warmups=args.warmups,
                runs=args.runs,
            )
        rows.append(
            build_result_row(
                config=config,
                language="python",
                implementation=implementation,
                compiler_or_runtime=python_runtime_label(implementation),
                compiler_flags="not_applicable",
                metrics=metrics,
                runs=args.runs,
                timing=timing,
                validation_passed=validation_passed,
            ),
        )
        print_validation_result(implementation, metrics, validation_passed)

    write_csv(rows, args.output)
    print(f"wrote {args.output}")
    return 0 if all(row["validation_passed"] == "true" for row in rows) else 1


def main(argv: list[str] | None = None) -> int:
    """命令行入口。"""

    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
