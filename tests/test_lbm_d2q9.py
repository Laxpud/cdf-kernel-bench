"""测试 `lbm_d2q9` Python 侧 LBM 闭环。"""

from __future__ import annotations

import contextlib
import csv
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmarks import lbm_d2q9 as runner
from common.validation import ValidationMetrics, array_checksum, validation_metrics
from kernels.lbm_d2q9.python import (
    D2Q9_Q,
    MAX_ABS_TOL,
    PYTHON_IMPLEMENTATIONS,
    RELATIVE_L2_TOL,
    compute_python_implementation,
    deterministic_distribution,
    generate_input,
    reference_lbm_d2q9,
    validate_config,
)


class LbmD2Q9InputTests(unittest.TestCase):
    """覆盖确定性输入和 reference LBM 的基础性质。"""

    def test_generate_input_is_deterministic(self) -> None:
        """相同尺寸应生成完全相同的 q-major float64 输入数组。"""

        first = generate_input(8, 6)
        second = generate_input(8, 6)

        self.assertEqual(first.shape, (D2Q9_Q, 6, 8))
        self.assertEqual(first.dtype, np.float64)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first[3, 2, 4], deterministic_distribution(3, 4, 2, 8, 6))

    def test_reference_conserves_total_mass_with_periodic_streaming(self) -> None:
        """BGK collision 和 periodic streaming 应保持全域质量守恒。"""

        distribution = generate_input(7, 5)
        reference = reference_lbm_d2q9(distribution, 4)

        self.assertEqual(reference.shape, distribution.shape)
        self.assertAlmostEqual(
            float(np.sum(reference)),
            float(np.sum(distribution)),
            places=12,
        )
        self.assertEqual(array_checksum(reference), float(np.sum(reference)))


class LbmD2Q9ValidationTests(unittest.TestCase):
    """验证三类 Python 实现与 reference 的一致性。"""

    def test_python_implementations_match_reference(self) -> None:
        """pure Python、NumPy 与 Numba 应通过同一误差阈值。"""

        distribution = generate_input(10, 8)
        reference = reference_lbm_d2q9(distribution, 3)

        for implementation in PYTHON_IMPLEMENTATIONS:
            with self.subTest(implementation=implementation):
                actual = compute_python_implementation(implementation, distribution, 3)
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


class LbmD2Q9CommandTests(unittest.TestCase):
    """覆盖 validate 和 bench CLI 的 smoke behavior。"""

    def test_default_bench_output_path_is_grouped_by_kernel(self) -> None:
        """默认 bench 输出路径应按 kernel 和运行类型分组。"""

        parser = runner.build_parser()
        args = parser.parse_args(["bench"])

        self.assertEqual(
            args.output,
            Path("results") / "lbm_d2q9" / "benchmarks" / "latest.csv",
        )

    def test_validate_command_prints_required_metrics(self) -> None:
        """validate 子命令应输出三项核心验证指标。"""

        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            exit_code = runner.main(
                ["validate", "--nx", "6", "--ny", "5", "--steps", "2"],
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
                / "lbm_d2q9"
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
                        "6",
                        "--ny",
                        "5",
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
            self.assertEqual(row["kernel_name"], "lbm_d2q9")
            self.assertEqual(row["language"], "python")
            self.assertEqual(row["validation_passed"], "true")
            self.assertNotEqual(row["wall_time_seconds"], "")
            self.assertNotEqual(row["throughput_mcells_per_second"], "")


class LbmD2Q9NativeProtocolTests(unittest.TestCase):
    """覆盖 Python runner 与原生可执行文件之间的文本协议。"""

    def test_native_implementations_are_explicitly_selected(self) -> None:
        """原生实现只应在 CLI 显式传入 exe 路径时启用。"""

        parser = runner.build_parser()
        args = parser.parse_args(
            [
                "validate",
                "--cpp-exe",
                "build/native/lbm_d2q9/cpp/lbm_d2q9.exe",
                "--rust-exe",
                "build/native/lbm_d2q9/rust/release/lbm_d2q9.exe",
            ],
        )

        native = runner.native_implementations_from_args(args)

        self.assertEqual(
            [item.implementation for item in native],
            ["cpp_native", "rust_native"],
        )

    def test_load_native_distribution_reads_q_major_array(self) -> None:
        """native compute 输出应按 q-major 顺序 reshape 成 `(9, ny, nx)`。"""

        values = "\n".join(str(float(value)) for value in range(18))
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "native.txt"
            output_path.write_text(f"9 1 2\n{values}\n", encoding="utf-8")

            distribution = runner.load_native_distribution(output_path)

        expected = np.arange(18, dtype=np.float64).reshape((9, 1, 2))
        np.testing.assert_array_equal(distribution, expected)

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
