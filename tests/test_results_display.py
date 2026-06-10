"""测试 benchmark CSV 到 Markdown/SVG 展示产物的转换。"""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from common import results_display


def write_sample_csv(path: Path, rows: list[dict[str, str]]) -> None:
    """写出测试用的最小 benchmark CSV。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=results_display.REQUIRED_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def sample_row(
    *,
    kernel_name: str = "laplacian2d",
    language: str = "python",
    implementation: str,
    array_size: str,
    wall_time_seconds: float,
) -> dict[str, str]:
    """构造一行通过验证且带 timing 的结果。"""

    return {
        "kernel_name": kernel_name,
        "language": language,
        "implementation": implementation,
        "compiler_or_runtime": "test runtime",
        "compiler_flags": "not_applicable",
        "precision": "float64",
        "data_layout": "row_major_2d_shape_ny_nx",
        "array_size": array_size,
        "num_steps": "5",
        "max_abs_error": "0.0",
        "relative_l2_error": "0.0",
        "checksum": "1.0",
        "runs": "3",
        "wall_time_seconds": f"{wall_time_seconds:.17e}",
        "time_per_step_seconds": f"{wall_time_seconds / 5.0:.17e}",
        "throughput_mcells_per_second": "10.0",
        "validation_passed": "true",
    }


class ResultsDisplayTests(unittest.TestCase):
    """覆盖结果展示工具的核心行为。"""

    def test_load_records_and_markdown_speedup(self) -> None:
        """Markdown 表格应保留规模字段并计算相对 pure Python 加速比。"""

        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "results" / "laplacian2d" / "benchmarks" / "run.csv"
            write_sample_csv(
                csv_path,
                [
                    sample_row(
                        implementation="pure_python_loop",
                        array_size="16x16",
                        wall_time_seconds=1.0,
                    ),
                    sample_row(
                        implementation="numpy_vectorized",
                        array_size="16x16",
                        wall_time_seconds=0.2,
                    ),
                ],
            )

            records = results_display.load_records([csv_path])
            markdown = results_display.markdown_table(records)

        self.assertEqual(len(records), 2)
        self.assertEqual(records[0].size_cells, 256)
        self.assertIn("laplacian2d", markdown)
        self.assertIn("16x16", markdown)
        self.assertIn("5.00", markdown)

    def test_write_summary_and_plots(self) -> None:
        """展示工具应写出 Markdown 汇总和三类 SVG 图表。"""

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "results"
            csv_path = root / "laplacian2d" / "benchmarks" / "run.csv"
            write_sample_csv(
                csv_path,
                [
                    sample_row(
                        implementation="pure_python_loop",
                        array_size="16x16",
                        wall_time_seconds=1.0,
                    ),
                    sample_row(
                        implementation="numpy_vectorized",
                        array_size="16x16",
                        wall_time_seconds=0.25,
                    ),
                    sample_row(
                        implementation="pure_python_loop",
                        array_size="32x32",
                        wall_time_seconds=4.0,
                    ),
                    sample_row(
                        implementation="numpy_vectorized",
                        array_size="32x32",
                        wall_time_seconds=0.8,
                    ),
                ],
            )
            summary_path = root / "summaries" / "latest.md"

            exit_code = results_display.main(
                [
                    "--results-root",
                    str(root),
                    "--summary-output",
                    str(summary_path),
                ],
            )

            self.assertEqual(exit_code, 0)
            self.assertTrue(summary_path.exists())
            self.assertIn("Benchmark result summary", summary_path.read_text(encoding="utf-8"))
            for name in ("wall_time.svg", "relative_speedup.svg", "scale_trend.svg"):
                plot_path = root / "laplacian2d" / "plots" / name
                self.assertTrue(plot_path.exists())
                self.assertIn("<svg", plot_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
