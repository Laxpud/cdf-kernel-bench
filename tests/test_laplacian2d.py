"""测试 `laplacian2d` 最小闭环的 Python 侧行为。"""

from __future__ import annotations

import contextlib
import csv
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmarks import laplacian2d as runner
from common.validation import ValidationMetrics, array_checksum, validation_metrics
from kernels.laplacian2d.python import (
    MAX_ABS_TOL,
    PYTHON_IMPLEMENTATIONS,
    RELATIVE_L2_TOL,
    compute_python_implementation,
    deterministic_value,
    generate_input,
    reference_laplacian2d,
    validate_config,
)


class Laplacian2DInputTests(unittest.TestCase):
    """覆盖确定性输入和 reference 输出的基础性质。"""

    def test_generate_input_is_deterministic(self) -> None:
        """相同尺寸应生成完全相同的 float64 输入数组。"""

        first = generate_input(8, 6)
        second = generate_input(8, 6)

        self.assertEqual(first.shape, (6, 8))
        self.assertEqual(first.dtype, np.float64)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first[2, 3], deterministic_value(3, 2, 8, 6))

    def test_reference_has_shape_zero_boundary_and_checksum(self) -> None:
        """reference 输出应保持 shape，边界为零，并可计算 checksum。"""

        field = generate_input(8, 6)
        reference = reference_laplacian2d(field, 2)

        self.assertEqual(reference.shape, field.shape)
        np.testing.assert_array_equal(reference[0, :], np.zeros(8))
        np.testing.assert_array_equal(reference[-1, :], np.zeros(8))
        np.testing.assert_array_equal(reference[:, 0], np.zeros(6))
        np.testing.assert_array_equal(reference[:, -1], np.zeros(6))
        self.assertEqual(array_checksum(reference), float(np.sum(reference)))


class Laplacian2DValidationTests(unittest.TestCase):
    """验证三类 Python 实现与 reference 的一致性。"""

    def test_python_implementations_match_reference(self) -> None:
        """pure Python、NumPy 与 Numba 应通过同一误差阈值。"""

        field = generate_input(12, 10)
        reference = reference_laplacian2d(field, 3)

        for implementation in PYTHON_IMPLEMENTATIONS:
            with self.subTest(implementation=implementation):
                actual = compute_python_implementation(implementation, field, 3)
                metrics = validation_metrics(actual, reference)
                self.assertLessEqual(metrics.max_abs_error, MAX_ABS_TOL)
                self.assertLessEqual(metrics.relative_l2_error, RELATIVE_L2_TOL)

    def test_failed_validation_row_has_no_timing_fields(self) -> None:
        """验证失败的结果行不能携带正式 timing 数值。"""

        config = validate_config(8, 6, 2)
        metrics = ValidationMetrics(
            max_abs_error=1.0,
            relative_l2_error=1.0,
            checksum=0.0,
        )
        timing = runner.TimingSummary(
            samples=(0.1,),
            wall_time_seconds=0.1,
            time_per_step_seconds=0.05,
            throughput_mcells_per_second=1.0,
        )

        row = runner.build_result_row(
            config=config,
            language="python",
            implementation="broken",
            compiler_or_runtime="test",
            compiler_flags="not_applicable",
            metrics=metrics,
            runs=1,
            timing=timing,
            validation_passed=False,
        )

        self.assertEqual(row["validation_passed"], "false")
        self.assertEqual(row["wall_time_seconds"], "")
        self.assertEqual(row["time_per_step_seconds"], "")
        self.assertEqual(row["throughput_mcells_per_second"], "")


class Laplacian2DCommandTests(unittest.TestCase):
    """覆盖 validate 和 bench CLI 的 smoke behavior。"""

    def test_default_bench_output_path_is_grouped_by_kernel(self) -> None:
        """默认 bench 输出路径应按 kernel 和运行类型分组。"""

        parser = runner.build_parser()
        args = parser.parse_args(["bench"])

        self.assertEqual(
            args.output,
            Path("results") / "laplacian2d" / "benchmarks" / "latest.csv",
        )

    def test_validate_command_prints_required_metrics(self) -> None:
        """validate 子命令应输出三项核心验证指标。"""

        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            exit_code = runner.main(
                ["validate", "--nx", "8", "--ny", "6", "--steps", "2"],
            )

        self.assertEqual(exit_code, 0)
        output = stdout.getvalue()
        self.assertIn("max_abs_error=", output)
        self.assertIn("relative_l2_error=", output)
        self.assertIn("checksum=", output)
        self.assertIn("validation_passed=true", output)

    def test_bench_command_writes_csv(self) -> None:
        """bench 子命令应写出包含统一字段的 CSV 结果。"""

        with tempfile.TemporaryDirectory() as directory:
            output_path = (
                Path(directory)
                / "results"
                / "laplacian2d"
                / "smoke"
                / "python_only.csv"
            )
            stdout = io.StringIO()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                exit_code = runner.main(
                    [
                        "bench",
                        "--nx",
                        "8",
                        "--ny",
                        "6",
                        "--steps",
                        "2",
                        "--runs",
                        "2",
                        "--output",
                        str(output_path),
                    ],
                )

            self.assertEqual(exit_code, 0)
            self.assertTrue(output_path.exists())
            with output_path.open("r", encoding="utf-8", newline="") as file_obj:
                rows = list(csv.DictReader(file_obj))

        self.assertEqual(len(rows), len(PYTHON_IMPLEMENTATIONS))
        self.assertEqual(set(rows[0]), set(runner.CSV_FIELDS))
        for row in rows:
            self.assertEqual(row["kernel_name"], "laplacian2d")
            self.assertEqual(row["language"], "python")
            self.assertEqual(row["validation_passed"], "true")
            self.assertNotEqual(row["wall_time_seconds"], "")
            self.assertNotEqual(row["throughput_mcells_per_second"], "")


if __name__ == "__main__":
    unittest.main()
