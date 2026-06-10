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
    "fortran": ("gfortran", "ifx", "ifort"),
    "cpp": ("g++", "clang++", "cl", "icx", "icpx", "icx-cl", "dpcpp"),
    "rust": ("rustc", "cargo", "rustup"),
}
VERSION_ARGUMENTS = {
    "cl": (("/?",),),
    "icx-cl": (("--version",), ("/?",)),
    "ifort": (("/QV",), ("--version",)),
    "ifx": (("--version",), ("/QV",)),
}


def dependency_versions(
    packages: tuple[str, ...] = PYTHON_DEPENDENCIES,
) -> dict[str, str | None]:
    """返回 Python 依赖版本，缺失依赖用 ``None`` 标记。"""

    versions: dict[str, str | None] = {}
    for package in packages:
        # 环境记录应尽量不中断 benchmark；缺失依赖用 None 进入结果元数据。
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

    # shutil.which 只检查当前 PATH，因此这里记录的是本次运行真正可见的工具链。
    path = shutil.which(command)
    command_info = {
        "command": command,
        "path": path,
        "version": None,
    }
    if path is None:
        return command_info

    # 不同 Windows 编译器的版本参数不完全一致，逐个尝试可以减少环境差异影响。
    argument_candidates = VERSION_ARGUMENTS.get(command.lower(), (("--version",),))
    for version_args in argument_candidates:
        try:
            completed = subprocess.run(
                [path, *version_args],
                capture_output=True,
                check=False,
                text=True,
                errors="replace",
                timeout=5,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue

        output = (completed.stdout or completed.stderr).strip()
        if output:
            command_info["version"] = output.splitlines()[0]
            break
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

    # schema_version 方便未来扩展字段时，让旧结果仍然可以被脚本识别。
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
