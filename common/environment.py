"""收集 benchmark 运行环境的轻量级工具。

该模块只依赖 Python 标准库，目的是在任何 benchmark 正式运行前，
先记录 CPU、操作系统、Python 运行时、依赖版本和可见的原生工具链。
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from importlib import metadata
from typing import Any


PYTHON_DEPENDENCIES = ("numpy", "numba")
NATIVE_TOOLCHAINS = {
    "fortran": ("gfortran",),
    "cpp": ("g++", "clang++", "cl"),
    "rust": ("rustc", "cargo"),
}


def dependency_versions(
    packages: tuple[str, ...] = PYTHON_DEPENDENCIES,
) -> dict[str, str | None]:
    """返回 Python 依赖版本，缺失依赖用 ``None`` 标记。"""

    versions: dict[str, str | None] = {}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def command_version(command: str) -> dict[str, str | None]:
    """返回命令路径和第一行版本信息。

    找不到命令时不抛出异常，而是返回 ``path=None``，方便 benchmark
    结果明确记录某个编译器或运行时当前不可用。
    """

    path = shutil.which(command)
    command_info = {
        "command": command,
        "path": path,
        "version": None,
    }
    if path is None:
        return command_info

    # MSVC 的 cl.exe 不支持 --version，其他常见编译器和运行时优先使用该选项。
    version_args = ["/?"] if command.lower() == "cl" else ["--version"]
    try:
        completed = subprocess.run(
            [path, *version_args],
            capture_output=True,
            check=False,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return command_info

    output = (completed.stdout or completed.stderr).strip()
    if output:
        command_info["version"] = output.splitlines()[0]
    return command_info


def native_toolchain_versions() -> dict[str, list[dict[str, str | None]]]:
    """检测 Fortran、C++ 和 Rust 相关命令的可见版本。"""

    return {
        language: [command_version(command) for command in commands]
        for language, commands in NATIVE_TOOLCHAINS.items()
    }


def cpu_info() -> dict[str, str | int | None]:
    """返回足够复现实验环境的基础 CPU 信息。"""

    return {
        "machine": platform.machine(),
        "processor": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER"),
        "cpu_count": os.cpu_count(),
    }


def collect_environment() -> dict[str, Any]:
    """收集一次 benchmark 运行应随结果保存的环境元数据。"""

    return {
        "schema_version": 1,
        "system": {
            "platform": platform.platform(),
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
        },
        "cpu": cpu_info(),
        "python": {
            "implementation": platform.python_implementation(),
            "version": platform.python_version(),
            "executable": sys.executable,
        },
        "python_dependencies": dependency_versions(),
        "native_toolchains": native_toolchain_versions(),
    }


def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。"""

    parser = argparse.ArgumentParser(
        description="Print benchmark environment metadata as JSON.",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="print indented JSON",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """命令行入口：输出当前环境元数据 JSON。"""

    args = build_parser().parse_args(argv)
    indent = 2 if args.pretty else None
    print(json.dumps(collect_environment(), ensure_ascii=False, indent=indent))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
