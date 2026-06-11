"""测试 `fwh_surface_integral` Python 侧 retarded-time 积分闭环。"""

from __future__ import annotations

import contextlib
import csv
import io
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmarks import fwh_surface_integral as runner
from common.validation import ValidationMetrics, validation_metrics
from kernels.fwh_surface_integral.python import (
    FwhSurfaceIntegralInput,
    MAX_ABS_TOL,
    PYTHON_IMPLEMENTATIONS,
    RELATIVE_L2_TOL,
    SOUND_SPEED,
    compute_python_implementation,
    generate_input,
    linear_interpolate_history,
    reference_fwh_surface_integral,
    validate_config,
)


class FwhSurfaceIntegralInputTests(unittest.TestCase):
    """覆盖确定性输入、线性插值和 reference 积分的基础性质。"""

    def test_generate_input_is_deterministic(self) -> None:
        """相同配置应生成完全相同的合成几何和源项历史。"""

        first = generate_input(6, 3, 8)
        second = generate_input(6, 3, 8)

        self.assertEqual(first.centers.shape, (6, 3))
        self.assertEqual(first.signal_history.dtype, np.float64)
        np.testing.assert_array_equal(first.centers, second.centers)
        np.testing.assert_array_equal(first.signal_history, second.signal_history)
        np.testing.assert_array_equal(first.observer_times, second.observer_times)

    def test_linear_interpolation_handles_fractional_and_outside_times(self) -> None:
        """线性插值应返回相邻样本加权值，越界 retarded time 返回零。"""

        samples = np.array([1.0, 3.0, 7.0], dtype=np.float64)

        self.assertEqual(linear_interpolate_history(samples, 0.5, 1.0), 2.0)
        self.assertEqual(linear_interpolate_history(samples, -0.1, 1.0), 0.0)
        self.assertEqual(linear_interpolate_history(samples, 2.0, 1.0), 0.0)

    def test_reference_matches_manual_single_face_integral(self) -> None:
        """单 face、单 observer 时 reference 应等于手算的面积加权贡献。"""

        retarded_time = 0.5
        radius = 2.0
        data = FwhSurfaceIntegralInput(
            centers=np.array([[0.0, 0.0, 0.0]], dtype=np.float64),
            normals=np.array([[1.0, 0.0, 0.0]], dtype=np.float64),
            areas=np.array([2.0], dtype=np.float64),
            signal_history=np.array([[1.0, 3.0]], dtype=np.float64),
            observers=np.array([[radius, 0.0, 0.0]], dtype=np.float64),
            observer_times=np.array(
                [radius / SOUND_SPEED + retarded_time],
                dtype=np.float64,
            ),
            source_dt=1.0,
        )

        actual = reference_fwh_surface_integral(data, 1)
        expected = 2.0 * 2.0 / (4.0 * math.pi * radius)

        self.assertEqual(actual.shape, (1, 1))
        self.assertAlmostEqual(actual[0, 0], expected)


class FwhSurfaceIntegralValidationTests(unittest.TestCase):
    """验证三类 Python 实现与 reference 的一致性。"""

    def test_python_implementations_match_reference(self) -> None:
        """pure Python、NumPy 与 Numba 应通过同一误差阈值。"""

        data = generate_input(8, 3, 9)
        reference = reference_fwh_surface_integral(data, 2)

        for implementation in PYTHON_IMPLEMENTATIONS:
            with self.subTest(implementation=implementation):
                actual = compute_python_implementation(implementation, data, 2)
                metrics = validation_metrics(actual, reference)
                self.assertLessEqual(metrics.max_abs_error, MAX_ABS_TOL)
                self.assertLessEqual(metrics.relative_l2_error, RELATIVE_L2_TOL)

    def test_failed_validation_row_has_no_timing_fields(self) -> None:
        """验证失败的结果行不能携带正式 timing 数值。"""

        config = validate_config(4, 2, 5, 1)
        metrics = ValidationMetrics(
            max_abs_error=1.0,
            relative_l2_error=1.0,
            checksum=0.0,
        )
        timing = runner.TimingSummary(
            samples=(0.1,),
            wall_time_seconds=0.1,
            time_per_step_seconds=0.02,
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


class FwhSurfaceIntegralCommandTests(unittest.TestCase):
    """覆盖 validate 和 bench CLI 的 smoke behavior。"""

    def test_default_bench_output_path_is_grouped_by_kernel(self) -> None:
        """默认 bench 输出路径应按 kernel 和运行类型分组。"""

        parser = runner.build_parser()
        args = parser.parse_args(["bench"])

        self.assertEqual(
            args.output,
            Path("results") / "fwh_surface_integral" / "benchmarks" / "latest.csv",
        )

    def test_validate_command_prints_required_metrics(self) -> None:
        """validate 子命令应输出三项核心验证指标。"""

        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            exit_code = runner.main(
                [
                    "validate",
                    "--faces",
                    "5",
                    "--observers",
                    "2",
                    "--times",
                    "6",
                    "--steps",
                    "1",
                ],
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
                / "fwh_surface_integral"
                / "smoke"
                / "python_only.csv"
            )
            stdout = io.StringIO()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                exit_code = runner.main(
                    [
                        "bench",
                        "--faces",
                        "5",
                        "--observers",
                        "2",
                        "--times",
                        "6",
                        "--steps",
                        "1",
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
            self.assertEqual(row["kernel_name"], "fwh_surface_integral")
            self.assertEqual(row["language"], "python")
            self.assertEqual(row["array_size"], "2x5")
            self.assertEqual(row["num_steps"], "6")
            self.assertEqual(row["validation_passed"], "true")
            self.assertNotEqual(row["wall_time_seconds"], "")
            self.assertNotEqual(row["throughput_mcells_per_second"], "")


if __name__ == "__main__":
    unittest.main()
