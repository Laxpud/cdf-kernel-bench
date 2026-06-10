use std::env;
use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

// Rust 原生实现提供 compute 和 bench 两种模式：
// compute 输出完整数组给 Python runner 验证，bench 只计核心 kernel 时间。
const DEFAULT_NX: usize = 512;
const DEFAULT_NY: usize = 512;
const DEFAULT_STEPS: usize = 20;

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

// 所有原生实现都采用 row-major 一维数组：第 j 行第 i 列映射到 j * nx + i。
fn flat_index(i: usize, j: usize, nx: usize) -> usize {
    j * nx + i
}

fn deterministic_value(i: usize, j: usize, nx: usize, ny: usize) -> f64 {
    // 输入公式必须与 Python reference 完全一致，否则验证会比较到输入差异。
    let x = i as f64 / (nx - 1) as f64;
    let y = j as f64 / (ny - 1) as f64;
    1.0 + 0.25 * x - 0.5 * y + 0.125 * x * y + 0.01 * ((i % 17) as f64 - 8.0)
        - 0.02 * ((j % 19) as f64 - 9.0)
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
    // 5 点 stencil 至少需要一圈边界和一个内部点。
    if config.nx < 3 || config.ny < 3 {
        return Err("nx and ny must both be at least 3".into());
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

fn run_kernel(current: &mut Vec<f64>, scratch: &mut Vec<f64>, nx: usize, ny: usize, steps: usize) {
    // source_is_current 表示本步从哪个缓冲区读。这样写可以避开同时借用两个可变切片的复杂性。
    let mut source_is_current = true;

    for _ in 0..steps {
        // 每一步显式清零输出网格，使边界点固定为 0.0。
        if source_is_current {
            scratch.fill(0.0);
            // 只更新内部点，边界不写入。
            for j in 1..ny - 1 {
                for i in 1..nx - 1 {
                    let center = flat_index(i, j, nx);
                    scratch[center] = current[flat_index(i - 1, j, nx)]
                        + current[flat_index(i + 1, j, nx)]
                        + current[flat_index(i, j - 1, nx)]
                        + current[flat_index(i, j + 1, nx)]
                        - 4.0 * current[center];
                }
            }
        } else {
            current.fill(0.0);
            // 与上一个分支完全对称：这一次从 scratch 读、写入 current。
            for j in 1..ny - 1 {
                for i in 1..nx - 1 {
                    let center = flat_index(i, j, nx);
                    current[center] = scratch[flat_index(i - 1, j, nx)]
                        + scratch[flat_index(i + 1, j, nx)]
                        + scratch[flat_index(i, j - 1, nx)]
                        + scratch[flat_index(i, j + 1, nx)]
                        - 4.0 * scratch[center];
                }
            }
        }
        // 下一步读写缓冲区互换，避免本步新值污染同一步后续计算。
        source_is_current = !source_is_current;
    }

    // 如果最终结果落在 scratch 中，交换回 current，保持调用者读取 current 的约定。
    if !source_is_current {
        std::mem::swap(current, scratch);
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
    // compute 模式只生成最终场，用于统一验证，不记录 timing。
    let mut current = generate_input(config.nx, config.ny);
    let mut scratch = vec![0.0; current.len()];
    run_kernel(
        &mut current,
        &mut scratch,
        config.nx,
        config.ny,
        config.steps,
    );
    write_field(&current, config)
}

fn timed_run_seconds(
    base_input: &[f64],
    current: &mut Vec<f64>,
    scratch: &mut Vec<f64>,
    config: &Config,
) -> f64 {
    // 每个计时样本都从同一份输入重置，避免多次运行之间相互影响。
    current.copy_from_slice(base_input);
    let started_at = Instant::now();
    run_kernel(current, scratch, config.nx, config.ny, config.steps);
    started_at.elapsed().as_secs_f64()
}

fn run_bench(config: &Config) {
    // 输入生成和数组分配在计时区间外完成，只让 Instant 包住核心 kernel。
    let base_input = generate_input(config.nx, config.ny);
    let mut current = vec![0.0; base_input.len()];
    let mut scratch = vec![0.0; base_input.len()];

    for _ in 0..config.warmups {
        let _ = timed_run_seconds(&base_input, &mut current, &mut scratch, config);
    }

    let mut samples = Vec::with_capacity(config.runs);
    for _ in 0..config.runs {
        samples.push(timed_run_seconds(
            &base_input,
            &mut current,
            &mut scratch,
            config,
        ));
    }
    // 与 Python runner 一样报告中位数，降低偶发系统调度噪声影响。
    samples.sort_by(|left, right| left.partial_cmp(right).unwrap());

    let median = samples[samples.len() / 2];
    let time_per_step = median / config.steps as f64;
    let active_cells = ((config.nx - 2) * (config.ny - 2)) as f64;
    let throughput = active_cells * config.steps as f64 / median / 1.0e6;

    println!("kernel_name=laplacian2d");
    println!("language=rust");
    println!("implementation=rust_native");
    println!("compiler_or_runtime=rust");
    println!("compiler_flags=unknown");
    println!("precision=float64");
    println!("data_layout=row_major_2d_shape_ny_nx");
    println!("array_size={}x{}", config.ny, config.nx);
    println!("num_steps={}", config.steps);
    println!("runs={}", config.runs);
    println!("wall_time_seconds={median:.17e}");
    println!("time_per_step_seconds={time_per_step:.17e}");
    println!("throughput_mcells_per_second={throughput:.17e}");
    println!("checksum={:.17e}", checksum(&current));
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
