# cfd-kernel-bench

[中文](docs/README.cn.md) | English

`cfd-kernel-bench` is a small benchmark project for CFD-related scientific computing kernels.
It focuses on representative kernels from CFD, LBM, and aeroacoustic post-processing rather than complete solvers.

The goal is to compare performance, implementation complexity, and maintainability across Fortran, C++, Rust, pure Python, and Python-based accelerated implementations under the same mathematical definitions and validation rules.

## Planned Benchmarks

- `laplacian2d`: 2D stencil computation for basic array access and memory-bandwidth behavior.
- `scalar_advection2d`: 2D scalar advection residual calculation for CFD-style stencil and flux patterns.
- `lbm_d2q9`: D2Q9 BGK LBM collision-streaming kernel for regular-grid update performance.
- `fwh_surface_integral`: simplified retarded-time surface integral for aeroacoustic post-processing.

The current workflow includes `laplacian2d`, `scalar_advection2d`, `lbm_d2q9`, and `fwh_surface_integral`.

## What This Project Is For

Use this repository when you want to:

- compare small scientific-computing kernels across multiple languages;
- study the gap between pure Python loops, NumPy, Numba, and native implementations;
- keep benchmark definitions small enough to validate and reproduce;
- record performance results together with compiler, runtime, precision, size, and data-layout metadata.

This project is not intended to be a full CFD, LBM, or FW-H solver.

## First-Time Setup

The final toolchain will depend on which implementations are enabled. The planned baseline is:

- Python 3.12 through `uv` for the local virtual environment; the package metadata allows Python 3.11 or newer;
- NumPy and Numba for Python implementations;
- a Fortran compiler such as `gfortran` or Intel `ifx`;
- a C++20 compiler such as `g++`, `clang++`, MSVC `cl`, or Intel `icx`;
- Rust stable toolchain with `cargo`;
- VS Code or another editor that can open a normal project folder.

For the Python-side skeleton, use `uv` to create a local virtual environment.
The repository includes `.python-version` so `uv` should select Python 3.12 when it is available:

```bash
uv venv
uv pip install -e ".[dev]"
```

You can record the current benchmark environment with:

```bash
.venv\Scripts\python.exe -m common.environment --pretty
```

## Get the Project

You can clone the repository:

```bash
git clone <repository-url>
cd cfd-kernel-bench
```

Or download the GitHub ZIP archive, extract it, and open the extracted folder.

## Open in VS Code

Open VS Code, choose `File > Open Folder`, and select the `cfd-kernel-bench` directory.

When language-specific code is added, install the extensions you need for Python, Fortran, C++, Rust, and Markdown.

## Where New Contributors Should Start

Start with:

- `README.md` for the project overview;
- `docs/README.cn.md` for the Chinese README;
- `TODO.md` for current milestones and acceptance criteria;
- `pyproject.toml` for the Python project configuration;
- `benchmarks/` for future benchmark runners and timing entry points;
- `common/` for shared validation, timing, result, and environment utilities;
- `kernels/laplacian2d/` for the first complete benchmark;
- `kernels/scalar_advection2d/` for the scalar advection residual benchmark.
- `kernels/lbm_d2q9/` for the D2Q9 LBM collision-streaming benchmark;
- `kernels/fwh_surface_integral/` for the simplified retarded-time surface integral benchmark.

New contributors should not edit compiler flags, benchmark timing rules, or mathematical definitions casually. Those details should be changed only when the related documentation and validation rules are updated together.

## Running Benchmarks

You can record the current benchmark environment with:

```bash
.venv\Scripts\python.exe -m common.environment --pretty
```

The runnable milestones provide deterministic input generation, validation, repeated timing, and CSV output:

```bash
.venv\Scripts\python.exe -m benchmarks.laplacian2d validate --nx 64 --ny 48 --steps 3
.venv\Scripts\python.exe -m benchmarks.laplacian2d bench --nx 512 --ny 512 --steps 20 --runs 5
.venv\Scripts\python.exe -m benchmarks.scalar_advection2d validate --nx 64 --ny 48 --steps 3
.venv\Scripts\python.exe -m benchmarks.scalar_advection2d bench --nx 512 --ny 512 --steps 20 --runs 5
.venv\Scripts\python.exe -m benchmarks.lbm_d2q9 validate --nx 32 --ny 24 --steps 3
.venv\Scripts\python.exe -m benchmarks.lbm_d2q9 bench --nx 128 --ny 128 --steps 20 --runs 5
.venv\Scripts\python.exe -m benchmarks.fwh_surface_integral validate --faces 32 --observers 3 --times 16 --steps 1
.venv\Scripts\python.exe -m benchmarks.fwh_surface_integral bench --faces 512 --observers 8 --times 128 --steps 3 --runs 5
```

By default, each runner validates and times `pure_python_loop`, `numpy_vectorized`, and `numba_jit`.
Native C++, Fortran, and Rust executables are enabled only when their paths are passed explicitly, for example with `--cpp-exe`, `--fortran-exe`, or `--rust-exe`.
Default CSV output is grouped by kernel, for example `results/laplacian2d/benchmarks/latest.csv`, `results/scalar_advection2d/benchmarks/latest.csv`, `results/lbm_d2q9/benchmarks/latest.csv`, or `results/fwh_surface_integral/benchmarks/latest.csv`; use `--output` only when you want to keep a named run.

Initialization, compilation, file I/O, and the first Numba JIT compilation should not be mixed into kernel timing unless a benchmark explicitly says so.

After one or more CSV files have been generated, create Markdown tables and SVG plots with:

```bash
.venv\Scripts\python.exe -m common.results_display --results-root results
```

The display tool reads existing CSV files, writes `results/summaries/latest.md`, and creates per-kernel wall time, relative speedup, and scale trend plots under `results/<kernel_name>/plots/`.

## Documents and Reports

Technical documentation lives in `docs/`. Start with:

- `docs/project_structure.md` for directory responsibilities;
- `docs/native_build.md` for C++, Fortran, and Rust build conventions;
- `docs/environment.md` for environment metadata recording;
- `kernels/lbm_d2q9/README.md` for the D2Q9 LBM definition and MLUPS field;
- `kernels/fwh_surface_integral/README.md` for the simplified retarded-time surface integral definition;
- `docs/scalar_advection2d_test_explanation.md` for the scalar advection residual definition;
- `docs/benchmark_design.md`, `docs/data_layout.md`, and `docs/results_notes.md` for benchmark rules.

If future scripts support PDF or Word export, the commands will be documented in `docs/README.cn.md`.

## Contributing

Keep changes small and focused. Preserve the mathematical definition of each benchmark, validate numerical results before comparing timing, and avoid claiming that one language is universally faster based on a single test.
