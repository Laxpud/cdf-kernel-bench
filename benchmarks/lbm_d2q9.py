"""`lbm_d2q9` 的统一验证和 benchmark runner。

本文件负责组织 D2Q9 LBM benchmark 的完整 Python 侧闭环：生成输入、
构造 reference、验证 pure Python/NumPy/Numba/native 输出、重复计时并写出 CSV。
具体 BGK collision、periodic pull streaming 和数据布局放在 ``kernels/lbm_d2q9/`` 中。
"""

from __future__ import annotations

import argparse
import csv
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
from numpy.typing import NDArray

from common.validation import ValidationMetrics, validation_metrics
from kernels.lbm_d2q9.python import (
    DATA_LAYOUT,
    D2Q9_Q,
    DEFAULT_NUM_STEPS,
    DEFAULT_NX,
    DEFAULT_NY,
    KERNEL_NAME,
    MAX_ABS_TOL,
    PRECISION,
    PYTHON_IMPLEMENTATIONS,
    RELATIVE_L2_TOL,
    generate_input,
    reference_lbm_d2q9,
    run_numba_jit_prepared,
    run_numpy_vectorized_prepared,
    run_pure_python_loop_prepared,
    validate_config,
    warm_up_numba,
)


# CSV schema 复用现有 runner 的字段；throughput 字段对本 kernel 表示 MLUPS。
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


@dataclass(frozen=True)
class NativeImplementation:
    """保存一个可选原生可执行文件的 runner 配置。"""

    language: str
    implementation: str
    executable: Path
    compiler_flags: str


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
    """执行 warm-up 与 repeated timing，计时区间只包住核心 LBM kernel。"""

    if warmups < 0:
        raise ValueError("warmups must be non-negative")
    if runs < 1:
        raise ValueError("runs must be at least 1")

    # warm-up 不进入统计样本，用于稳定缓存、分支预测和 JIT 后执行状态。
    for _ in range(warmups):
        run(setup())

    samples: list[float] = []
    for _ in range(runs):
        # 每个样本都从同一份分布函数开始，避免前一次 streaming 状态影响下一次计时。
        state = setup()
        started_at = time.perf_counter()
        run(state)
        samples.append(time.perf_counter() - started_at)

    wall_time_seconds = statistics.median(samples)
    time_per_step_seconds = wall_time_seconds / float(num_steps)
    # 对 LBM 来说，MCells/s 等价于常见的 MLUPS：每秒百万 lattice updates。
    throughput = active_cells * num_steps / wall_time_seconds / 1.0e6
    return TimingSummary(
        samples=tuple(samples),
        wall_time_seconds=wall_time_seconds,
        time_per_step_seconds=time_per_step_seconds,
        throughput_mcells_per_second=throughput,
    )


def time_python_implementation(
    implementation: str,
    input_distribution: NDArray[np.float64],
    *,
    num_steps: int,
    warmups: int,
    runs: int,
) -> TimingSummary:
    """按 implementation 类型计时一个 Python D2Q9 LBM kernel。"""

    config = validate_config(
        input_distribution.shape[2],
        input_distribution.shape[1],
        num_steps,
    )
    _, ny, nx = input_distribution.shape

    if implementation == "pure_python_loop":
        # pure Python 使用 list[q][j][i]，计时包含 collision 和 pull streaming。
        base_distribution = input_distribution.tolist()

        def setup() -> tuple[
            list[list[list[float]]],
            list[list[list[float]]],
            list[list[list[float]]],
        ]:
            current = [[row[:] for row in plane] for plane in base_distribution]
            post_collision = [
                [[0.0 for _ in range(nx)] for _ in range(ny)]
                for _ in range(D2Q9_Q)
            ]
            next_state = [
                [[0.0 for _ in range(nx)] for _ in range(ny)]
                for _ in range(D2Q9_Q)
            ]
            return current, post_collision, next_state

        def run(
            state: tuple[
                list[list[list[float]]],
                list[list[list[float]]],
                list[list[list[float]]],
            ],
        ) -> Any:
            return run_pure_python_loop_prepared(
                state[0],
                state[1],
                state[2],
                num_steps,
            )

    elif implementation == "numpy_vectorized":
        # NumPy 版本复用工作数组，计时只覆盖宏观量、BGK 和 np.roll streaming。
        current = np.empty_like(input_distribution)
        post_collision = np.empty_like(input_distribution)
        next_state = np.empty_like(input_distribution)
        rho = np.empty((ny, nx), dtype=np.float64)
        ux = np.empty((ny, nx), dtype=np.float64)
        uy = np.empty((ny, nx), dtype=np.float64)

        def setup() -> tuple[
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
        ]:
            np.copyto(current, input_distribution)
            return current, post_collision, next_state, rho, ux, uy

        def run(
            state: tuple[
                NDArray[np.float64],
                NDArray[np.float64],
                NDArray[np.float64],
                NDArray[np.float64],
                NDArray[np.float64],
                NDArray[np.float64],
            ],
        ) -> Any:
            return run_numpy_vectorized_prepared(
                state[0],
                state[1],
                state[2],
                state[3],
                state[4],
                state[5],
                num_steps,
            )

    elif implementation == "numba_jit":
        # 首次 JIT 编译不属于 kernel timing，因此进入 repeated timing 前先预热。
        warm_up_numba(input_distribution, num_steps)
        current = np.empty_like(input_distribution)
        post_collision = np.empty_like(input_distribution)
        next_state = np.empty_like(input_distribution)
        rho = np.empty((ny, nx), dtype=np.float64)
        ux = np.empty((ny, nx), dtype=np.float64)
        uy = np.empty((ny, nx), dtype=np.float64)

        def setup() -> tuple[
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
        ]:
            np.copyto(current, input_distribution)
            return current, post_collision, next_state, rho, ux, uy

        def run(
            state: tuple[
                NDArray[np.float64],
                NDArray[np.float64],
                NDArray[np.float64],
                NDArray[np.float64],
                NDArray[np.float64],
                NDArray[np.float64],
            ],
        ) -> Any:
            return run_numba_jit_prepared(
                state[0],
                state[1],
                state[2],
                state[3],
                state[4],
                state[5],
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
    input_distribution: NDArray[np.float64],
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
        actual = PYTHON_IMPLEMENTATIONS[implementation](input_distribution, num_steps)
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


def native_implementations_from_args(args: argparse.Namespace) -> list[NativeImplementation]:
    """从显式 CLI 参数中收集可用原生实现。"""

    # 原生实现不自动探测，避免把本机偶然存在的可执行文件混入结果。
    native_specs = [
        ("cpp", "cpp_native", getattr(args, "cpp_exe", None), args.cpp_flags),
        (
            "fortran",
            "fortran_native",
            getattr(args, "fortran_exe", None),
            args.fortran_flags,
        ),
        ("rust", "rust_native", getattr(args, "rust_exe", None), args.rust_flags),
    ]
    implementations: list[NativeImplementation] = []
    for language, implementation, executable, flags in native_specs:
        if executable is None:
            continue
        implementations.append(
            NativeImplementation(
                language=language,
                implementation=implementation,
                executable=Path(executable),
                compiler_flags=flags,
            ),
        )
    return implementations


def print_native_availability(args: argparse.Namespace) -> None:
    """提示未通过显式参数启用的原生实现。"""

    missing = []
    if getattr(args, "cpp_exe", None) is None:
        missing.append("cpp_native (--cpp-exe)")
    if getattr(args, "fortran_exe", None) is None:
        missing.append("fortran_native (--fortran-exe)")
    if getattr(args, "rust_exe", None) is None:
        missing.append("rust_native (--rust-exe)")
    if missing:
        print(
            "native unavailable unless explicitly enabled: " + ", ".join(missing),
            file=sys.stderr,
        )


def load_native_distribution(path: Path) -> NDArray[np.float64]:
    """读取 native compute 模式写出的 q-major D2Q9 分布函数。"""

    with path.open("r", encoding="utf-8") as file_obj:
        # 第一行写 q ny nx，后续按 q-major/row-major 顺序每行一个 float64 值。
        header = file_obj.readline().strip().split()
        if len(header) != 3:
            raise ValueError(f"invalid native output header in {path}")
        q_count, ny, nx = (int(header[0]), int(header[1]), int(header[2]))
        if q_count != D2Q9_Q:
            raise ValueError(f"invalid D2Q9 q count in {path}: {q_count}")
        values = np.loadtxt(file_obj, dtype=np.float64)
    return np.asarray(values, dtype=np.float64).reshape((q_count, ny, nx))


def run_native_compute(
    native: NativeImplementation,
    *,
    nx: int,
    ny: int,
    num_steps: int,
) -> NDArray[np.float64]:
    """调用 native compute 模式并读取输出分布函数。"""

    # compute 模式只用于验证：原生程序写出完整数组，Python runner 读取后算误差。
    with tempfile.TemporaryDirectory(prefix="lbm_d2q9_") as directory:
        output_path = Path(directory) / f"{native.implementation}.txt"
        command = [
            str(native.executable),
            "--mode",
            "compute",
            "--nx",
            str(nx),
            "--ny",
            str(ny),
            "--steps",
            str(num_steps),
            "--output",
            str(output_path),
        ]
        subprocess.run(command, capture_output=True, check=True, text=True)
        return load_native_distribution(output_path)


def parse_key_value_output(text: str) -> dict[str, str]:
    """解析 native bench 模式输出的 ``key=value`` 行。"""

    parsed: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        # 忽略空行和非 key=value 行，允许原生程序未来输出少量附加提示。
        if not line or "=" not in line:
            continue
        key, value = line.split("=", 1)
        parsed[key.strip()] = value.strip()
    return parsed


def time_native_implementation(
    native: NativeImplementation,
    *,
    nx: int,
    ny: int,
    num_steps: int,
    warmups: int,
    runs: int,
) -> TimingSummary:
    """调用 native bench 模式并转换为统一 timing 结构。"""

    # bench 模式让原生程序自己计时，避免 Python subprocess 开销混入 kernel timing。
    command = [
        str(native.executable),
        "--mode",
        "bench",
        "--nx",
        str(nx),
        "--ny",
        str(ny),
        "--steps",
        str(num_steps),
        "--warmups",
        str(warmups),
        "--runs",
        str(runs),
    ]
    completed = subprocess.run(command, capture_output=True, check=True, text=True)
    parsed = parse_key_value_output(completed.stdout)
    return TimingSummary(
        samples=(),
        wall_time_seconds=float(parsed["wall_time_seconds"]),
        time_per_step_seconds=float(parsed["time_per_step_seconds"]),
        throughput_mcells_per_second=float(parsed["throughput_mcells_per_second"]),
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
        help="number of LBM time steps",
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
    parser.add_argument("--cpp-exe", type=Path, help="optional C++ executable")
    parser.add_argument("--fortran-exe", type=Path, help="optional Fortran executable")
    parser.add_argument("--rust-exe", type=Path, help="optional Rust executable")
    parser.add_argument("--cpp-flags", default="unknown", help="recorded C++ flags")
    parser.add_argument(
        "--fortran-flags",
        default="unknown",
        help="recorded Fortran flags",
    )
    parser.add_argument("--rust-flags", default="unknown", help="recorded Rust flags")


def build_parser() -> argparse.ArgumentParser:
    """构造 `lbm_d2q9` runner 的命令行解析器。"""

    parser = argparse.ArgumentParser(
        description="Validate and benchmark the lbm_d2q9 kernel.",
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
    input_distribution = generate_input(config.nx, config.ny)
    reference = reference_lbm_d2q9(input_distribution, config.num_steps)
    return config, input_distribution, reference, implementations


def run_validate_command(args: argparse.Namespace) -> int:
    """执行 validate 子命令。"""

    config, input_distribution, reference, implementations = _build_input_and_reference(args)
    print_native_availability(args)

    # 先验证 Python 实现，再按用户显式传入的路径验证原生实现。
    python_results = validate_python_implementations(
        implementations,
        input_distribution,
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

    for native in native_implementations_from_args(args):
        actual = run_native_compute(
            native,
            nx=config.nx,
            ny=config.ny,
            num_steps=config.num_steps,
        )
        metrics = validation_metrics(actual, reference)
        validation_passed = metrics.passed(args.max_abs_tol, args.relative_l2_tol)
        print_validation_result(native.implementation, metrics, validation_passed)
        failed = failed or not validation_passed

    return 1 if failed else 0


def run_bench_command(args: argparse.Namespace) -> int:
    """执行 bench 子命令并写出 CSV。"""

    config, input_distribution, reference, implementations = _build_input_and_reference(args)
    print_native_availability(args)

    rows: list[dict[str, str]] = []
    # bench 也先验证；只有 validation_passed=true 的实现才会进入 timing。
    python_results = validate_python_implementations(
        implementations,
        input_distribution,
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
                input_distribution,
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

    for native in native_implementations_from_args(args):
        # 原生实现先跑 compute 模式输出分布函数，验证通过后才跑 bench 模式取时间。
        actual = run_native_compute(
            native,
            nx=config.nx,
            ny=config.ny,
            num_steps=config.num_steps,
        )
        metrics = validation_metrics(actual, reference)
        validation_passed = metrics.passed(args.max_abs_tol, args.relative_l2_tol)
        timing = None
        if validation_passed:
            timing = time_native_implementation(
                native,
                nx=config.nx,
                ny=config.ny,
                num_steps=config.num_steps,
                warmups=args.warmups,
                runs=args.runs,
            )
        rows.append(
            build_result_row(
                config=config,
                language=native.language,
                implementation=native.implementation,
                compiler_or_runtime=str(native.executable),
                compiler_flags=native.compiler_flags,
                metrics=metrics,
                runs=args.runs,
                timing=timing,
                validation_passed=validation_passed,
            ),
        )
        print_validation_result(native.implementation, metrics, validation_passed)

    write_csv(rows, args.output)
    print(f"wrote {args.output}")
    return 0 if all(row["validation_passed"] == "true" for row in rows) else 1


def main(argv: list[str] | None = None) -> int:
    """命令行入口。"""

    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
