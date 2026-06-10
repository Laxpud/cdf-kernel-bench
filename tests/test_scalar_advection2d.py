"""测试 `scalar_advection2d` Python 侧 residual 闭环。"""

from __future__ import annotations

import contextlib
import csv
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmarks import scalar_advection2d as runner
from common.validation import ValidationMetrics, array_checksum, validation_metrics
from kernels.scalar_advection2d.python import (
    ADVECTION_VELOCITY_X,
    ADVECTION_VELOCITY_Y,
    MAX_ABS_TOL,
    PYTHON_IMPLEMENTATIONS,
    RELATIVE_L2_TOL,
    compute_python_implementation,
    deterministic_value,
    fill_periodic_ghost_cells,
    generate_input,
    reference_scalar_advection2d,
    validate_config,
)


class ScalarAdvection2DInputTests(unittest.TestCase):
    """覆盖确定性输入、ghost cells 和 reference residual 的基础性质。"""

    def test_generate_input_is_deterministic(self) -> None:
        """相同尺寸应生成完全相同的 float64 输入数组。"""

        first = generate_input(8, 6)
        second = generate_input(8, 6)

        self.assertEqual(first.shape, (6, 8))
        self.assertEqual(first.dtype, np.float64)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first[2, 3], deterministic_value(3, 2, 8, 6))

    def test_periodic_ghost_cells_wrap_opposite_edges(self) -> None:
        """ghost cell 应从相对边复制，表达二维周期边界。"""

        field = np.arange(6, dtype=np.float64).reshape((2, 3))
        ghost = np.empty((4, 5), dtype=np.float64)

        fill_periodic_ghost_cells(field, ghost)

        np.testing.assert_array_equal(ghost[1:-1, 1:-1], field)
        np.testing.assert_array_equal(ghost[1:-1, 0], field[:, -1])
        np.testing.assert_array_equal(ghost[1:-1, -1], field[:, 0])
        np.testing.assert_array_equal(ghost[0, 1:-1], field[-1, :])
        np.testing.assert_array_equal(ghost[-1, 1:-1], field[0, :])
        self.assertEqual(ghost[0, 0], field[-1, -1])
        self.assertEqual(ghost[-1, -1], field[0, 0])

    def test_reference_matches_manual_periodic_residual_at_corner(self) -> None:
        """左上角 residual 应使用右侧和下侧周期邻居。"""

        field = np.array(
            [
                [1.0, 2.0, 3.0],
                [4.0, 5.0, 6.0],
            ],
            dtype=np.float64,
        )
        reference = reference_scalar_advection2d(field, 2)
        inv_dx = float(field.shape[1])
        inv_dy = float(field.shape[0])
        expected_corner = -(
            ADVECTION_VELOCITY_X * (field[0, 0] - field[0, -1]) * inv_dx
            + ADVECTION_VELOCITY_Y * (field[0, 0] - field[-1, 0]) * inv_dy
        )

        self.assertEqual(reference.shape, field.shape)
        self.assertEqual(reference[0, 0], expected_corner)
        self.assertEqual(array_checksum(reference), float(np.sum(reference)))


class ScalarAdvection2DValidationTests(unittest.TestCase):
    """验证三类 Python 实现与 reference 的一致性。"""

    def test_python_implementations_match_reference(self) -> None:
        """pure Python、NumPy 与 Numba 应通过同一误差阈值。"""

        field = generate_input(12, 10)
        reference = reference_scalar_advection2d(field, 3)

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


class ScalarAdvection2DCommandTests(unittest.TestCase):
    """覆盖 validate 和 bench CLI 的 smoke behavior。"""

    def test_default_bench_output_path_is_grouped_by_kernel(self) -> None:
        """默认 bench 输出路径应按 kernel 和运行类型分组。"""

        parser = runner.build_parser()
        args = parser.parse_args(["bench"])

        self.assertEqual(
            args.output,
            Path("results") / "scalar_advection2d" / "benchmarks" / "latest.csv",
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
                / "scalar_advection2d"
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
            self.assertEqual(row["kernel_name"], "scalar_advection2d")
            self.assertEqual(row["language"], "python")
            self.assertEqual(row["validation_passed"], "true")
            self.assertNotEqual(row["wall_time_seconds"], "")
            self.assertNotEqual(row["throughput_mcells_per_second"], "")


class ScalarAdvection2DNativeProtocolTests(unittest.TestCase):
    """覆盖 Python runner 与原生可执行文件之间的文本协议。"""

    def test_native_implementations_are_explicitly_selected(self) -> None:
        """原生实现只应在 CLI 显式传入 exe 路径时启用。"""

        parser = runner.build_parser()
        args = parser.parse_args(
            [
                "validate",
                "--cpp-exe",
                "build/native/scalar_advection2d/cpp/scalar_advection2d.exe",
                "--rust-exe",
                "build/native/scalar_advection2d/rust/release/scalar_advection2d.exe",
            ],
        )

        native = runner.native_implementations_from_args(args)

        self.assertEqual(
            [item.implementation for item in native],
            ["cpp_native", "rust_native"],
        )

    def test_load_native_field_reads_row_major_matrix(self) -> None:
        """native compute 输出应按 row-major 顺序 reshape 成 `(ny, nx)`。"""

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "native.txt"
            output_path.write_text(
                "2 3\n"
                "1.0\n"
                "2.0\n"
                "3.0\n"
                "4.0\n"
                "5.0\n"
                "6.0\n",
                encoding="utf-8",
            )

            field = runner.load_native_field(output_path)

        expected = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64)
        np.testing.assert_array_equal(field, expected)

    def test_parse_key_value_output_ignores_extra_lines(self) -> None:
        """native bench 输出允许包含少量非 key=value 提示行。"""

        parsed = runner.parse_key_value_output(
            "note: warm cache\n"
            "wall_time_seconds=1.25e-3\n"
            "time_per_step_seconds=6.25e-4\n"
            "throughput_mcells_per_second=10.0\n",
        )

        self.assertEqual(parsed["wall_time_seconds"], "1.25e-3")
        self.assertEqual(parsed["throughput_mcells_per_second"], "10.0")


if __name__ == "__main__":
    unittest.main()
