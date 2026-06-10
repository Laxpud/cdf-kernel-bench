"""测试环境元数据采集工具的稳定输出结构。"""

from __future__ import annotations

import json
import unittest

from common.environment import (
    NATIVE_TOOLCHAINS,
    collect_environment,
    command_version,
    dependency_versions,
)


class EnvironmentTests(unittest.TestCase):
    """覆盖不依赖外部编译器的基础行为。"""

    def test_collect_environment_has_required_sections(self) -> None:
        """环境记录应包含后续 benchmark 结果需要引用的主要分组。"""

        environment = collect_environment()

        self.assertEqual(environment["schema_version"], 1)
        self.assertIn("system", environment)
        self.assertIn("cpu", environment)
        self.assertIn("python", environment)
        self.assertIn("python_dependencies", environment)
        self.assertIn("native_toolchains", environment)

    def test_collect_environment_is_json_serializable(self) -> None:
        """环境记录应能直接保存为 JSON。"""

        json.dumps(collect_environment(), ensure_ascii=False)

    def test_dependency_versions_marks_missing_packages(self) -> None:
        """缺失依赖应记录为 None，而不是让采集流程失败。"""

        versions = dependency_versions(("definitely_missing_package_for_bench",))

        self.assertIsNone(versions["definitely_missing_package_for_bench"])

    def test_command_version_marks_missing_command(self) -> None:
        """缺失命令应保留 command 字段，并将 path 与 version 置空。"""

        info = command_version("definitely_missing_command_for_bench")

        self.assertEqual(info["command"], "definitely_missing_command_for_bench")
        self.assertIsNone(info["path"])
        self.assertIsNone(info["version"])

    def test_fortran_toolchains_include_intel_compilers(self) -> None:
        """Fortran 工具链检测应覆盖 GNU 和 Intel 编译器入口。"""

        self.assertIn("gfortran", NATIVE_TOOLCHAINS["fortran"])
        self.assertIn("ifx", NATIVE_TOOLCHAINS["fortran"])
        self.assertIn("ifort", NATIVE_TOOLCHAINS["fortran"])

    def test_cpp_toolchains_include_windows_compilers(self) -> None:
        """C++ 工具链检测应覆盖 GNU、LLVM、MSVC 和 Intel 入口。"""

        self.assertIn("g++", NATIVE_TOOLCHAINS["cpp"])
        self.assertIn("clang++", NATIVE_TOOLCHAINS["cpp"])
        self.assertIn("cl", NATIVE_TOOLCHAINS["cpp"])
        self.assertIn("icx", NATIVE_TOOLCHAINS["cpp"])
        self.assertIn("icpx", NATIVE_TOOLCHAINS["cpp"])

    def test_rust_toolchains_include_rustup(self) -> None:
        """Rust 工具链检测应同时记录编译、构建和工具链管理入口。"""

        self.assertIn("rustc", NATIVE_TOOLCHAINS["rust"])
        self.assertIn("cargo", NATIVE_TOOLCHAINS["rust"])
        self.assertIn("rustup", NATIVE_TOOLCHAINS["rust"])


if __name__ == "__main__":
    unittest.main()
