use std::env;
use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

// Rust 原生实现提供 compute 和 bench 两种模式：
// compute 输出完整 residual 给 Python runner 验证，bench 只计核心 kernel 时间。
const DEFAULT_NX: usize = 512;
const DEFAULT_NY: usize = 512;
const DEFAULT_STEPS: usize = 20;
const VELOCITY_X: f64 = 0.75;
const VELOCITY_Y: f64 = 0.25;

#[derive(Debug)]
struct Config {
    mode: String,
    nx: usize,
    ny: usize,
    steps: usize,
    warmups: usize,
    runs: usize,
    output: Option<String>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            mode: "compute".to_string(),
            nx: DEFAULT_NX,
            ny: DEFAULT_NY,
            steps: DEFAULT_STEPS,
            warmups: 1,
            runs: 5,
            output: None,
        }
    }
}

// 内部场使用 row-major 一维数组：第 j 行第 i 列映射到 j * nx + i。
fn flat_index(i: usize, j: usize, nx: usize) -> usize {
    j * nx + i
}

// ghost 数组同样使用 row-major，但宽度是 nx + 2。
fn ghost_index(i: usize, j: usize, ghost_nx: usize) -> usize {
    j * ghost_nx + i
}

fn deterministic_value(i: usize, j: usize, nx: usize, ny: usize) -> f64 {
    // 输入公式必须与 Python reference 完全一致，否则验证会比较到输入差异。
    let x = (i as f64 + 0.5) / nx as f64;
    let y = (j as f64 + 0.5) / ny as f64;
    1.0 + 0.20 * x - 0.15 * y + 0.07 * x * y + 0.01 * (((3 * i + 5 * j) % 23) as f64 - 11.0)
}

fn parse_args() -> Result<Config, Box<dyn Error>> {
    let mut config = Config::default();
    let mut args = env::args().skip(1);
    // 手写轻量级 CLI 解析，保持 native 可执行文件没有外部 crate 依赖。
    while let Some(arg) = args.next() {
        let mut value = || -> Result<String, Box<dyn Error>> {
            args.next()
                .ok_or_else(|| format!("missing value after {arg}").into())
        };
        match arg.as_str() {
            "--mode" => config.mode = value()?,
            "--nx" => config.nx = value()?.parse()?,
            "--ny" => config.ny = value()?.parse()?,
            "--steps" => config.steps = value()?.parse()?,
            "--warmups" => config.warmups = value()?.parse()?,
            "--runs" => config.runs = value()?.parse()?,
            "--output" => config.output = Some(value()?),
            _ => return Err(format!("unknown argument: {arg}").into()),
        }
    }
    validate_config(&config)?;
    Ok(config)
}

fn validate_config(config: &Config) -> Result<(), Box<dyn Error>> {
    // 周期迎风差分至少需要每个方向两个 cell，避免周期邻居退化成自己。
    if config.nx < 2 || config.ny < 2 {
        return Err("nx and ny must both be at least 2".into());
    }
    if config.steps < 1 {
        return Err("steps must be at least 1".into());
    }
    if config.runs < 1 {
        return Err("runs must be at least 1".into());
    }
    Ok(())
}

fn generate_input(nx: usize, ny: usize) -> Vec<f64> {
    let mut field = vec![0.0; nx * ny];
    // 生成顺序和存储顺序都按 row-major，便于和 Python 读回结果逐点对齐。
    for j in 0..ny {
        for i in 0..nx {
            field[flat_index(i, j, nx)] = deterministic_value(i, j, nx, ny);
        }
    }
    field
}

fn fill_periodic_ghost_cells(current: &[f64], ghost: &mut [f64], nx: usize, ny: usize) {
    let ghost_nx = nx + 2;

    // 先填内部场和左右 ghost columns，表达 x 方向周期边界。
    for j in 0..ny {
        for i in 0..nx {
            ghost[ghost_index(i + 1, j + 1, ghost_nx)] = current[flat_index(i, j, nx)];
        }
        ghost[ghost_index(0, j + 1, ghost_nx)] = current[flat_index(nx - 1, j, nx)];
        ghost[ghost_index(nx + 1, j + 1, ghost_nx)] = current[flat_index(0, j, nx)];
    }

    // 再填上下 ghost rows 和四个角，对应 y 方向周期边界。
    for i in 0..nx {
        ghost[ghost_index(i + 1, 0, ghost_nx)] = current[flat_index(i, ny - 1, nx)];
        ghost[ghost_index(i + 1, ny + 1, ghost_nx)] = current[flat_index(i, 0, nx)];
    }
    ghost[ghost_index(0, 0, ghost_nx)] = current[flat_index(nx - 1, ny - 1, nx)];
    ghost[ghost_index(nx + 1, 0, ghost_nx)] = current[flat_index(0, ny - 1, nx)];
    ghost[ghost_index(0, ny + 1, ghost_nx)] = current[flat_index(nx - 1, 0, nx)];
    ghost[ghost_index(nx + 1, ny + 1, ghost_nx)] = current[flat_index(0, 0, nx)];
}

fn run_kernel(
    current: &[f64],
    ghost: &mut [f64],
    residual: &mut [f64],
    nx: usize,
    ny: usize,
    steps: usize,
) {
    let ghost_nx = nx + 2;
    let inv_dx = nx as f64;
    let inv_dy = ny as f64;

    for _ in 0..steps {
        // 本 benchmark 不推进 current，只重复同一个 residual kernel 以扩大计时量。
        fill_periodic_ghost_cells(current, ghost, nx, ny);
        for j in 0..ny {
            let ghost_j = j + 1;
            for i in 0..nx {
                let ghost_i = i + 1;
                let dphi_dx = (ghost[ghost_index(ghost_i, ghost_j, ghost_nx)]
                    - ghost[ghost_index(ghost_i - 1, ghost_j, ghost_nx)])
                    * inv_dx;
                let dphi_dy = (ghost[ghost_index(ghost_i, ghost_j, ghost_nx)]
                    - ghost[ghost_index(ghost_i, ghost_j - 1, ghost_nx)])
                    * inv_dy;
                residual[flat_index(i, j, nx)] = -(VELOCITY_X * dphi_dx + VELOCITY_Y * dphi_dy);
            }
        }
    }
}

fn checksum(values: &[f64]) -> f64 {
    values.iter().sum()
}

fn write_field(values: &[f64], config: &Config) -> Result<(), Box<dyn Error>> {
    let output = config
        .output
        .as_ref()
        .ok_or("--output is required in compute mode")?;
    let file = File::create(output)?;
    let mut writer = BufWriter::new(file);
    writeln!(writer, "{} {}", config.ny, config.nx)?;
    // Python runner 按同样的一维顺序读回，再 reshape 成 (ny, nx)。
    for value in values {
        writeln!(writer, "{value:.17e}")?;
    }
    Ok(())
}

fn run_compute(config: &Config) -> Result<(), Box<dyn Error>> {
    // compute 模式只生成 residual，用于统一验证，不记录 timing。
    let current = generate_input(config.nx, config.ny);
    let mut ghost = vec![0.0; (config.nx + 2) * (config.ny + 2)];
    let mut residual = vec![0.0; current.len()];
    run_kernel(
        &current,
        &mut ghost,
        &mut residual,
        config.nx,
        config.ny,
        config.steps,
    );
    write_field(&residual, config)
}

fn timed_run_seconds(
    base_input: &[f64],
    current: &mut [f64],
    ghost: &mut [f64],
    residual: &mut [f64],
    config: &Config,
) -> f64 {
    // current 理论上不被修改，仍重置一次以保持每个样本从同一状态开始。
    current.copy_from_slice(base_input);
    let started_at = Instant::now();
    run_kernel(current, ghost, residual, config.nx, config.ny, config.steps);
    started_at.elapsed().as_secs_f64()
}

fn run_bench(config: &Config) {
    // 输入生成和数组分配在计时区间外完成，只让 Instant 包住核心 kernel。
    let base_input = generate_input(config.nx, config.ny);
    let mut current = vec![0.0; base_input.len()];
    let mut ghost = vec![0.0; (config.nx + 2) * (config.ny + 2)];
    let mut residual = vec![0.0; base_input.len()];

    for _ in 0..config.warmups {
        let _ = timed_run_seconds(&base_input, &mut current, &mut ghost, &mut residual, config);
    }

    let mut samples = Vec::with_capacity(config.runs);
    for _ in 0..config.runs {
        samples.push(timed_run_seconds(
            &base_input,
            &mut current,
            &mut ghost,
            &mut residual,
            config,
        ));
    }
    // 与 laplacian2d 原生实现一致，报告排序后的中位样本。
    samples.sort_by(|left, right| left.partial_cmp(right).unwrap());

    let median = samples[samples.len() / 2];
    let time_per_step = median / config.steps as f64;
    let active_cells = (config.nx * config.ny) as f64;
    let throughput = active_cells * config.steps as f64 / median / 1.0e6;

    println!("kernel_name=scalar_advection2d");
    println!("language=rust");
    println!("implementation=rust_native");
    println!("compiler_or_runtime=rust");
    println!("compiler_flags=unknown");
    println!("precision=float64");
    println!("data_layout=row_major_2d_shape_ny_nx_with_periodic_ghost_cells");
    println!("array_size={}x{}", config.ny, config.nx);
    println!("num_steps={}", config.steps);
    println!("runs={}", config.runs);
    println!("wall_time_seconds={median:.17e}");
    println!("time_per_step_seconds={time_per_step:.17e}");
    println!("throughput_mcells_per_second={throughput:.17e}");
    println!("checksum={:.17e}", checksum(&residual));
}

fn main() -> Result<(), Box<dyn Error>> {
    let config = parse_args()?;
    match config.mode.as_str() {
        "compute" => run_compute(&config)?,
        "bench" => run_bench(&config),
        other => return Err(format!("unknown mode: {other}").into()),
    }
    Ok(())
}
