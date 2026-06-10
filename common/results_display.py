"""从 benchmark CSV 生成 Markdown 汇总表和轻量 SVG 图表。

本模块只处理已有结果文件，不运行任何 kernel，也不改变验证或计时规则。
输入是各 runner 写出的统一 CSV，输出是便于人工查看的 Markdown 表格、
wall time 图、相对加速比图和规模变化趋势图。
"""

from __future__ import annotations

import argparse
import csv
import glob
import html
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


REQUIRED_FIELDS = (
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
)

DEFAULT_RESULTS_ROOT = Path("results")
DEFAULT_SUMMARY_PATH = DEFAULT_RESULTS_ROOT / "summaries" / "latest.md"
DEFAULT_BASELINE_IMPLEMENTATION = "pure_python_loop"

BAR_COLORS = (
    "#2563eb",
    "#16a34a",
    "#dc2626",
    "#9333ea",
    "#ea580c",
    "#0891b2",
)
LINE_COLORS = (
    "#1d4ed8",
    "#15803d",
    "#b91c1c",
    "#7e22ce",
    "#c2410c",
    "#0e7490",
)


@dataclass(frozen=True)
class BenchmarkRecord:
    """保存一行 CSV benchmark 结果及其来源路径。"""

    kernel_name: str
    language: str
    implementation: str
    compiler_or_runtime: str
    compiler_flags: str
    precision: str
    data_layout: str
    array_size: str
    num_steps: int
    max_abs_error: float | None
    relative_l2_error: float | None
    checksum: float | None
    runs: int
    wall_time_seconds: float | None
    time_per_step_seconds: float | None
    throughput_mcells_per_second: float | None
    validation_passed: bool
    source_path: Path

    @property
    def label(self) -> str:
        """返回图例中使用的实现标签。"""

        return f"{self.language}/{self.implementation}"

    @property
    def size_cells(self) -> int | None:
        """把 ``nyxnx`` 尺寸字符串转换为 cell 数。"""

        return parse_array_size_cells(self.array_size)

    @property
    def has_timing(self) -> bool:
        """判断该行是否可用于性能展示。"""

        return self.validation_passed and self.wall_time_seconds is not None


def parse_optional_float(value: str | None) -> float | None:
    """解析 CSV 中的可空浮点数字段。"""

    if value is None or value.strip() == "":
        return None
    return float(value)


def parse_bool(value: str | None) -> bool:
    """解析 runner 写出的 ``true`` / ``false`` 字符串。"""

    return (value or "").strip().lower() == "true"


def parse_array_size_cells(array_size: str) -> int | None:
    """解析 ``nyxnx`` 或 ``nyXnx`` 数组尺寸，失败时返回 ``None``。"""

    parts = array_size.lower().split("x")
    if len(parts) != 2:
        return None
    try:
        ny = int(parts[0])
        nx = int(parts[1])
    except ValueError:
        return None
    if nx <= 0 or ny <= 0:
        return None
    return nx * ny


def implementation_sort_key(record: BenchmarkRecord) -> tuple[int, str, str]:
    """给常见实现一个稳定排序，让表格和图表更易读。"""

    order = {
        "pure_python_loop": 0,
        "numpy_vectorized": 1,
        "numba_jit": 2,
        "cpp_native": 3,
        "fortran_native": 4,
        "rust_native": 5,
    }
    return (
        order.get(record.implementation, 100),
        record.language,
        record.implementation,
    )


def record_sort_key(record: BenchmarkRecord) -> tuple[str, int, int, tuple[int, str, str]]:
    """按 kernel、规模、步数和实现顺序排序。"""

    return (
        record.kernel_name,
        record.size_cells or -1,
        record.num_steps,
        implementation_sort_key(record),
    )


def expand_input_paths(patterns: Iterable[str]) -> list[Path]:
    """展开 CLI 传入的路径或 glob pattern。"""

    paths: list[Path] = []
    for pattern in patterns:
        if any(char in pattern for char in "*?[]"):
            paths.extend(Path(match) for match in glob.glob(pattern))
        else:
            paths.append(Path(pattern))
    return sorted({path for path in paths if path.exists() and path.is_file()})


def discover_result_csvs(results_root: Path, run_type: str) -> list[Path]:
    """按结果目录约定查找 ``results/<kernel>/<run_type>/*.csv``。"""

    pattern = str(results_root / "*" / run_type / "*.csv")
    return expand_input_paths([pattern])


def load_records(paths: Iterable[Path]) -> list[BenchmarkRecord]:
    """读取一个或多个 CSV 文件，转换为 ``BenchmarkRecord`` 列表。"""

    records: list[BenchmarkRecord] = []
    for path in paths:
        with path.open("r", encoding="utf-8", newline="") as file_obj:
            reader = csv.DictReader(file_obj)
            missing = sorted(set(REQUIRED_FIELDS) - set(reader.fieldnames or ()))
            if missing:
                raise ValueError(f"{path} is missing required fields: {missing}")

            for row in reader:
                # CSV 字段保持字符串契约；展示层在这里集中转换为强类型值。
                records.append(
                    BenchmarkRecord(
                        kernel_name=row["kernel_name"],
                        language=row["language"],
                        implementation=row["implementation"],
                        compiler_or_runtime=row["compiler_or_runtime"],
                        compiler_flags=row["compiler_flags"],
                        precision=row["precision"],
                        data_layout=row["data_layout"],
                        array_size=row["array_size"],
                        num_steps=int(row["num_steps"]),
                        max_abs_error=parse_optional_float(row["max_abs_error"]),
                        relative_l2_error=parse_optional_float(
                            row["relative_l2_error"],
                        ),
                        checksum=parse_optional_float(row["checksum"]),
                        runs=int(row["runs"]),
                        wall_time_seconds=parse_optional_float(
                            row["wall_time_seconds"],
                        ),
                        time_per_step_seconds=parse_optional_float(
                            row["time_per_step_seconds"],
                        ),
                        throughput_mcells_per_second=parse_optional_float(
                            row["throughput_mcells_per_second"],
                        ),
                        validation_passed=parse_bool(row["validation_passed"]),
                        source_path=path,
                    ),
                )
    return sorted(records, key=record_sort_key)


def speedup_lookup(
    records: Iterable[BenchmarkRecord],
    baseline_implementation: str,
) -> dict[BenchmarkRecord, float | None]:
    """按同 kernel、同规模、同步数计算相对 baseline 的加速比。"""

    groups: dict[tuple[str, str, int], list[BenchmarkRecord]] = defaultdict(list)
    for record in records:
        groups[(record.kernel_name, record.array_size, record.num_steps)].append(record)

    speedups: dict[BenchmarkRecord, float | None] = {}
    for group_records in groups.values():
        baseline = next(
            (
                item
                for item in group_records
                if item.implementation == baseline_implementation and item.has_timing
            ),
            None,
        )
        baseline_time = baseline.wall_time_seconds if baseline else None
        for record in group_records:
            if (
                baseline_time is None
                or record.wall_time_seconds is None
                or record.wall_time_seconds <= 0.0
            ):
                speedups[record] = None
            else:
                speedups[record] = baseline_time / record.wall_time_seconds
    return speedups


def _format_seconds_ms(value: float | None) -> str:
    """把秒转换为 Markdown 表格中更易读的毫秒。"""

    if value is None:
        return ""
    return f"{value * 1000.0:.3f}"


def _format_float(value: float | None, precision: int = 3) -> str:
    """格式化普通浮点数，缺失值返回空字符串。"""

    if value is None:
        return ""
    return f"{value:.{precision}f}"


def _format_error(value: float | None) -> str:
    """格式化验证误差字段。"""

    if value is None:
        return ""
    return f"{value:.3e}"


def markdown_table(
    records: Iterable[BenchmarkRecord],
    baseline_implementation: str = DEFAULT_BASELINE_IMPLEMENTATION,
) -> str:
    """生成可按 kernel、语言、实现和规模阅读的 Markdown 表格。"""

    sorted_records = sorted(records, key=record_sort_key)
    speedups = speedup_lookup(sorted_records, baseline_implementation)
    header_columns = [
        "Kernel",
        "Language",
        "Implementation",
        "Size",
        "Steps",
        "Runs",
        "Wall time (ms)",
        "Time/step (ms)",
        "Throughput (MCells/s)",
        "Speedup vs pure Python",
        "Validation",
        "Max abs error",
        "Relative L2",
    ]
    lines = [
        "| " + " | ".join(header_columns) + " |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    for record in sorted_records:
        validation = "pass" if record.validation_passed else "fail"
        lines.append(
            "| "
            + " | ".join(
                [
                    record.kernel_name,
                    record.language,
                    record.implementation,
                    record.array_size,
                    str(record.num_steps),
                    str(record.runs),
                    _format_seconds_ms(record.wall_time_seconds),
                    _format_seconds_ms(record.time_per_step_seconds),
                    _format_float(record.throughput_mcells_per_second),
                    _format_float(speedups[record], precision=2),
                    validation,
                    _format_error(record.max_abs_error),
                    _format_error(record.relative_l2_error),
                ],
            )
            + " |",
        )
    return "\n".join(lines)


def markdown_summary(
    records: Iterable[BenchmarkRecord],
    *,
    source_paths: Iterable[Path],
    baseline_implementation: str = DEFAULT_BASELINE_IMPLEMENTATION,
) -> str:
    """生成完整 Markdown 汇总文档。"""

    sorted_records = sorted(records, key=record_sort_key)
    sources = sorted({str(path) for path in source_paths})
    kernels = sorted({record.kernel_name for record in sorted_records})
    source_lines = "\n".join(f"- `{source}`" for source in sources)
    kernel_lines = "\n".join(f"- `{kernel}`" for kernel in kernels)
    table = markdown_table(sorted_records, baseline_implementation)
    return (
        "# Benchmark result summary\n\n"
        "This file is generated from benchmark CSV files. "
        "Speedup is computed within the same kernel, array size, and step count, "
        f"using `{baseline_implementation}` as the baseline when it is available.\n\n"
        "Validation-failed rows are kept in the table, but missing timing fields are "
        "not used for speedup or plots.\n\n"
        "## Kernels\n\n"
        f"{kernel_lines or '- none'}\n\n"
        "## Source CSV files\n\n"
        f"{source_lines or '- none'}\n\n"
        "## Results\n\n"
        f"{table}\n"
    )


def write_markdown_summary(
    records: Iterable[BenchmarkRecord],
    *,
    source_paths: Iterable[Path],
    output_path: Path,
    baseline_implementation: str = DEFAULT_BASELINE_IMPLEMENTATION,
) -> Path:
    """写出 Markdown 汇总文件并创建父目录。"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        markdown_summary(
            records,
            source_paths=source_paths,
            baseline_implementation=baseline_implementation,
        ),
        encoding="utf-8",
    )
    return output_path


def _axis_bounds(values: Iterable[float]) -> tuple[float, float]:
    """为图表轴计算包含零点的稳健上下界。"""

    finite_values = [value for value in values if math.isfinite(value)]
    if not finite_values:
        return 0.0, 1.0
    upper = max(finite_values)
    if upper <= 0.0:
        return 0.0, 1.0
    return 0.0, upper * 1.1


def _svg_header(width: int, height: int, title: str) -> list[str]:
    """生成 SVG 开头和标题。"""

    escaped_title = html.escape(title)
    return [
        (
            '<svg xmlns="http://www.w3.org/2000/svg" '
            f'width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
            f'role="img" aria-label="{escaped_title}">'
        ),
        (
            "<style>"
            "text{font-family:Arial,sans-serif;font-size:12px;fill:#111827}"
            ".axis{stroke:#374151;stroke-width:1}"
            ".grid{stroke:#e5e7eb;stroke-width:1}"
            ".label{font-size:11px;fill:#374151}"
            ".title{font-size:16px;font-weight:700}"
            "</style>"
        ),
        f'<text class="title" x="24" y="28">{escaped_title}</text>',
    ]


def _svg_line(
    class_name: str,
    *,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> str:
    """生成一条 SVG 直线。"""

    return (
        f'<line class="{class_name}" '
        f'x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}"/>'
    )


def _svg_text(
    text: str,
    *,
    x: float,
    y: float,
    class_name: str = "label",
    text_anchor: str | None = None,
) -> str:
    """生成一段 SVG 文本并转义显示内容。"""

    anchor = f' text-anchor="{text_anchor}"' if text_anchor else ""
    return (
        f'<text class="{class_name}" x="{x:.1f}" y="{y:.1f}"{anchor}>'
        f"{html.escape(text)}</text>"
    )


def _svg_rect(
    *,
    x: float,
    y: float,
    width: float,
    height: float,
    fill: str,
    radius: float = 0.0,
) -> str:
    """生成 SVG 矩形。"""

    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" '
        f'height="{height:.1f}" rx="{radius:.1f}" fill="{fill}"/>'
    )


def _bar_chart_svg(
    rows: list[tuple[str, float]],
    *,
    title: str,
    y_label: str,
) -> str:
    """生成单系列横向柱状 SVG 图。"""

    width = 960
    row_height = 30
    top = 56
    left = 230
    right = 32
    bottom = 48
    height = max(180, top + bottom + row_height * max(1, len(rows)))
    plot_width = width - left - right
    _, upper = _axis_bounds(value for _, value in rows)
    lines = _svg_header(width, height, title)
    lines.append(_svg_text(y_label, x=left, y=48))
    lines.append(_svg_line("axis", x1=left, y1=top, x2=left, y2=height - bottom))
    lines.append(
        _svg_line(
            "axis",
            x1=left,
            y1=height - bottom,
            x2=width - right,
            y2=height - bottom,
        ),
    )

    # 简单网格帮助读数，避免图表只有色块而缺少尺度。
    for tick in range(5):
        ratio = tick / 4.0
        x = left + ratio * plot_width
        value = upper * ratio
        lines.append(_svg_line("grid", x1=x, y1=top, x2=x, y2=height - bottom))
        lines.append(_svg_text(f"{value:.3g}", x=x, y=height - 18, text_anchor="middle"))

    if not rows:
        lines.append(_svg_text("no validated timing rows", x=left, y=top + 32))
    for index, (label, value) in enumerate(rows):
        y = top + index * row_height + 7
        bar_width = 0.0 if upper <= 0.0 else value / upper * plot_width
        color = BAR_COLORS[index % len(BAR_COLORS)]
        lines.append(
            _svg_text(label, x=left - 8, y=y + 13, text_anchor="end"),
        )
        lines.append(_svg_rect(x=left, y=y, width=bar_width, height=18, fill=color, radius=2))
        lines.append(
            _svg_text(f"{value:.4g}", x=left + bar_width + 6, y=y + 13),
        )

    lines.append("</svg>")
    return "\n".join(lines)


def _line_chart_svg(
    series: dict[str, list[tuple[int, float]]],
    *,
    title: str,
    y_label: str,
) -> str:
    """生成按规模变化的折线 SVG 图。"""

    width = 960
    height = 420
    left = 86
    right = 190
    top = 56
    bottom = 70
    plot_width = width - left - right
    plot_height = height - top - bottom
    x_values = [float(x) for points in series.values() for x, _ in points]
    y_values = [y for points in series.values() for _, y in points]
    x_min = min(x_values) if x_values else 0.0
    x_max = max(x_values) if x_values else 1.0
    y_min, y_max = _axis_bounds(y_values)
    if x_min == x_max:
        x_min = 0.0
        x_max = x_max * 1.1 if x_max > 0.0 else 1.0

    def point_x(value: float) -> float:
        return left + (value - x_min) / (x_max - x_min) * plot_width

    def point_y(value: float) -> float:
        return top + (y_max - value) / (y_max - y_min) * plot_height

    lines = _svg_header(width, height, title)
    lines.append(_svg_text(y_label, x=left, y=48))
    lines.append(_svg_line("axis", x1=left, y1=top, x2=left, y2=height - bottom))
    lines.append(
        _svg_line(
            "axis",
            x1=left,
            y1=height - bottom,
            x2=width - right,
            y2=height - bottom,
        ),
    )

    for tick in range(5):
        ratio = tick / 4.0
        y = top + ratio * plot_height
        value = y_max - ratio * (y_max - y_min)
        lines.append(_svg_line("grid", x1=left, y1=y, x2=width - right, y2=y))
        lines.append(_svg_text(f"{value:.3g}", x=left - 8, y=y + 4, text_anchor="end"))

    for tick in range(5):
        ratio = tick / 4.0
        x = left + ratio * plot_width
        value = x_min + ratio * (x_max - x_min)
        lines.append(_svg_line("grid", x1=x, y1=top, x2=x, y2=height - bottom))
        lines.append(
            _svg_text(
                f"{value / 1_000_000.0:.2g}M",
                x=x,
                y=height - 42,
                text_anchor="middle",
            ),
        )
    lines.append(
        _svg_text(
            "array cells",
            x=left + plot_width / 2,
            y=height - 14,
            text_anchor="middle",
        ),
    )

    if not series:
        lines.append(_svg_text("no validated timing rows", x=left, y=top + 32))
    for index, (label, points) in enumerate(sorted(series.items())):
        color = LINE_COLORS[index % len(LINE_COLORS)]
        sorted_points = sorted(points)
        svg_points = " ".join(
            f"{point_x(float(x)):.1f},{point_y(y):.1f}" for x, y in sorted_points
        )
        if len(sorted_points) > 1:
            lines.append(
                (
                    f'<polyline points="{svg_points}" fill="none" '
                    f'stroke="{color}" stroke-width="2"/>'
                ),
            )
        for x, y in sorted_points:
            lines.append(
                (
                    f'<circle cx="{point_x(float(x)):.1f}" '
                    f'cy="{point_y(y):.1f}" r="3.5" fill="{color}"/>'
                ),
            )
        legend_y = top + 20 + index * 22
        lines.append(
            _svg_rect(
                x=width - right + 28,
                y=legend_y - 10,
                width=12,
                height=12,
                fill=color,
            ),
        )
        lines.append(
            _svg_text(label, x=width - right + 48, y=legend_y),
        )

    lines.append("</svg>")
    return "\n".join(lines)


def records_by_kernel(records: Iterable[BenchmarkRecord]) -> dict[str, list[BenchmarkRecord]]:
    """按 kernel 拆分结果行。"""

    grouped: dict[str, list[BenchmarkRecord]] = defaultdict(list)
    for record in records:
        grouped[record.kernel_name].append(record)
    return {key: sorted(value, key=record_sort_key) for key, value in grouped.items()}


def write_plots(
    records: Iterable[BenchmarkRecord],
    *,
    results_root: Path,
    baseline_implementation: str = DEFAULT_BASELINE_IMPLEMENTATION,
) -> list[Path]:
    """为每个 kernel 写出 wall time、相对加速比和规模趋势 SVG。"""

    record_list = list(records)
    written: list[Path] = []
    grouped = records_by_kernel(record_list)
    speedups = speedup_lookup(record_list, baseline_implementation)

    for kernel_name, kernel_records in grouped.items():
        plot_dir = results_root / kernel_name / "plots"
        plot_dir.mkdir(parents=True, exist_ok=True)
        timed_records = [record for record in kernel_records if record.has_timing]

        # wall time 和 speedup 图按规模分组后展开，能直接比较同一规模下的实现差异。
        wall_rows = [
            (
                f"{record.array_size} s{record.num_steps} {record.label}",
                record.wall_time_seconds or 0.0,
            )
            for record in sorted(timed_records, key=record_sort_key)
        ]
        wall_path = plot_dir / "wall_time.svg"
        wall_path.write_text(
            _bar_chart_svg(
                wall_rows,
                title=f"{kernel_name} wall time",
                y_label="seconds",
            ),
            encoding="utf-8",
        )
        written.append(wall_path)

        speedup_rows = [
            (
                f"{record.array_size} s{record.num_steps} {record.label}",
                speedups.get(record) or 0.0,
            )
            for record in sorted(timed_records, key=record_sort_key)
        ]
        speedup_path = plot_dir / "relative_speedup.svg"
        speedup_path.write_text(
            _bar_chart_svg(
                speedup_rows,
                title=f"{kernel_name} relative speedup",
                y_label=f"x faster than {baseline_implementation}",
            ),
            encoding="utf-8",
        )
        written.append(speedup_path)

        series: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for record in timed_records:
            cells = record.size_cells
            if cells is None or record.wall_time_seconds is None:
                continue
            series[record.label].append((cells, record.wall_time_seconds))
        trend_path = plot_dir / "scale_trend.svg"
        trend_path.write_text(
            _line_chart_svg(
                dict(series),
                title=f"{kernel_name} scale trend",
                y_label="wall time (seconds)",
            ),
            encoding="utf-8",
        )
        written.append(trend_path)

    return written


def build_parser() -> argparse.ArgumentParser:
    """构造结果展示 CLI 的参数解析器。"""

    parser = argparse.ArgumentParser(
        description="Generate Markdown tables and SVG plots from benchmark CSV files.",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=DEFAULT_RESULTS_ROOT,
        help="root directory that contains per-kernel result folders",
    )
    parser.add_argument(
        "--run-type",
        default="benchmarks",
        help="result subdirectory to discover when --input is not given",
    )
    parser.add_argument(
        "--input",
        action="append",
        default=[],
        help="CSV path or glob pattern; can be repeated",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=DEFAULT_SUMMARY_PATH,
        help="Markdown summary output path",
    )
    parser.add_argument(
        "--baseline-implementation",
        default=DEFAULT_BASELINE_IMPLEMENTATION,
        help="implementation used as the relative speedup baseline",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="only write the Markdown summary",
    )
    return parser


def run_generate_command(args: argparse.Namespace) -> int:
    """读取 CSV 并写出 Markdown/SVG 展示产物。"""

    # 显式 --input 优先；未传入时按 results/<kernel>/<run_type>/*.csv 自动发现。
    csv_paths = (
        expand_input_paths(args.input)
        if args.input
        else discover_result_csvs(args.results_root, args.run_type)
    )
    if not csv_paths:
        print("error: no benchmark CSV files found")
        return 2

    records = load_records(csv_paths)
    summary_path = write_markdown_summary(
        records,
        source_paths=csv_paths,
        output_path=args.summary_output,
        baseline_implementation=args.baseline_implementation,
    )
    print(f"wrote {summary_path}")

    if not args.no_plots:
        for path in write_plots(
            records,
            results_root=args.results_root,
            baseline_implementation=args.baseline_implementation,
        ):
            print(f"wrote {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """命令行入口。"""

    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run_generate_command(args)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
