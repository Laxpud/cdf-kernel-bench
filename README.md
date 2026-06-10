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

The first milestone should focus on a complete `laplacian2d` workflow before expanding to the other kernels.

## What This Project Is For

Use this repository when you want to:

- compare small scientific-computing kernels across multiple languages;
- study the gap between pure Python loops, NumPy, Numba, and native implementations;
- keep benchmark definitions small enough to validate and reproduce;
- record performance results together with compiler, runtime, precision, size, and data-layout metadata.

This project is not intended to be a full CFD, LBM, or FW-H solver.

## First-Time Setup

The final toolchain will depend on which implementations are enabled. The planned baseline is:

- Python 3.11 or newer;
- NumPy and Numba for Python implementations;
- a Fortran compiler such as `gfortran`;
- a C++20 compiler such as `g++` or `clang++`;
- Rust stable toolchain with `cargo`;
- VS Code or another editor that can open a normal project folder.

Build scripts and exact commands will be added after the first benchmark skeleton is implemented.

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
- `PROJECT_PLAN.md` for the original planning notes;
- the future `kernels/laplacian2d/` directory once the first benchmark is implemented.

New contributors should not edit compiler flags, benchmark timing rules, or mathematical definitions casually. Those details should be changed only when the related documentation and validation rules are updated together.

## Running Benchmarks

Benchmark commands are not available yet. The first runnable milestone will provide:

- input generation;
- a reference implementation;
- numerical validation;
- repeated timing;
- CSV result output.

Initialization, compilation, and file I/O should not be mixed into kernel timing unless a benchmark explicitly says so.

## Documents and Reports

Technical documentation lives in `docs/`. If future scripts support PDF or Word export, the commands will be documented in `docs/README.cn.md`.

## Contributing

Keep changes small and focused. Preserve the mathematical definition of each benchmark, validate numerical results before comparing timing, and avoid claiming that one language is universally faster based on a single test.
