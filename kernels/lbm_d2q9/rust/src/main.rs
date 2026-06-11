use std::env;
use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

// Rust 原生实现提供 compute 和 bench 两种模式：
// compute 输出完整分布函数给 Python runner 验证，bench 只计核心 LBM 时间。
const DEFAULT_NX: usize = 128;
const DEFAULT_NY: usize = 128;
const DEFAULT_STEPS: usize = 20;
const D2Q9_Q: usize = 9;
const RELAXATION_OMEGA: f64 = 1.1;
const CX: [isize; D2Q9_Q] = [0, 1, 0, -1, 0, 1, -1, -1, 1];
const CY: [isize; D2Q9_Q] = [0, 0, 1, 0, -1, 1, 1, -1, -1];
const WEIGHTS: [f64; D2Q9_Q] = [
    4.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
];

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

#[derive(Debug)]
struct Macros {
    rho: f64,
    ux: f64,
    uy: f64,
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

// q-major 分布函数：第 q 个方向、第 j 行、第 i 列映射到 q * ny * nx + j * nx + i。
fn flat_index(q: usize, i: usize, j: usize, nx: usize, ny: usize) -> usize {
    q * nx * ny + j * nx + i
}

fn wrap_neighbor(value: isize, limit: usize) -> usize {
    // D2Q9 streaming 每次只偏移 -1/0/+1，因此一次加减即可完成周期包裹。
    if value < 0 {
        (value + limit as isize) as usize
    } else if value >= limit as isize {
        (value - limit as isize) as usize
    } else {
        value as usize
    }
}

fn equilibrium_population(q: usize, rho: f64, ux: f64, uy: f64) -> f64 {
    let cx = CX[q] as f64;
    let cy = CY[q] as f64;
    let cu = cx * ux + cy * uy;
    let u2 = ux * ux + uy * uy;
    WEIGHTS[q] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2)
}

fn deterministic_macros(i: usize, j: usize, nx: usize, ny: usize) -> Macros {
    // 输入宏观量公式必须与 Python reference 完全一致，验证才能只比较 kernel 差异。
    let x = (i as f64 + 0.5) / nx as f64;
    let y = (j as f64 + 0.5) / ny as f64;
    let rho = 1.0 + 0.02 * (x - y) + 0.001 * (((3 * i + 5 * j) % 17) as f64 - 8.0);
    let ux = 0.04 * (x - 0.5) + 0.002 * (((i + 2 * j) % 13) as f64 - 6.0);
    let uy = -0.03 * (y - 0.5) + 0.002 * (((2 * i + j) % 11) as f64 - 5.0);
    Macros { rho, ux, uy }
}

fn deterministic_distribution(q: usize, i: usize, j: usize, nx: usize, ny: usize) -> f64 {
    let macros = deterministic_macros(i, j, nx, ny);
    let perturbation = 1.0e-4
        * WEIGHTS[q]
        * macros.rho
        * ((((q + 1) * (i + 1) + (q + 3) * (j + 2)) % 7) as f64 - 3.0);
    equilibrium_population(q, macros.rho, macros.ux, macros.uy) + perturbation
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
    // 周期 streaming 至少需要每个方向两个节点，避免周期邻居退化成自己。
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
    let mut distribution = vec![0.0; D2Q9_Q * nx * ny];
    // 生成顺序和存储顺序都按 q-major，便于和 Python 读回结果逐点对齐。
    for q in 0..D2Q9_Q {
        for j in 0..ny {
            for i in 0..nx {
                distribution[flat_index(q, i, j, nx, ny)] =
                    deterministic_distribution(q, i, j, nx, ny);
            }
        }
    }
    distribution
}

fn collide_and_stream(
    source: &[f64],
    post_collision: &mut [f64],
    target: &mut [f64],
    nx: usize,
    ny: usize,
) {
    // collision 阶段先计算每个节点的 rho/ux/uy，再写出 post-collision 分布函数。
    for j in 0..ny {
        for i in 0..nx {
            let f0 = source[flat_index(0, i, j, nx, ny)];
            let f1 = source[flat_index(1, i, j, nx, ny)];
            let f2 = source[flat_index(2, i, j, nx, ny)];
            let f3 = source[flat_index(3, i, j, nx, ny)];
            let f4 = source[flat_index(4, i, j, nx, ny)];
            let f5 = source[flat_index(5, i, j, nx, ny)];
            let f6 = source[flat_index(6, i, j, nx, ny)];
            let f7 = source[flat_index(7, i, j, nx, ny)];
            let f8 = source[flat_index(8, i, j, nx, ny)];
            let rho = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8;
            let inv_rho = 1.0 / rho;
            let ux = (f1 + f5 + f8 - f3 - f6 - f7) * inv_rho;
            let uy = (f2 + f5 + f6 - f4 - f7 - f8) * inv_rho;

            for q in 0..D2Q9_Q {
                let index = flat_index(q, i, j, nx, ny);
                let feq = equilibrium_population(q, rho, ux, uy);
                post_collision[index] =
                    source[index] - RELAXATION_OMEGA * (source[index] - feq);
            }
        }
    }

    // pull streaming：目标节点从反方向的周期邻居拉取上一阶段 post_collision。
    for q in 0..D2Q9_Q {
        let cx = CX[q];
        let cy = CY[q];
        for j in 0..ny {
            let source_j = wrap_neighbor(j as isize - cy, ny);
            for i in 0..nx {
                let source_i = wrap_neighbor(i as isize - cx, nx);
                target[flat_index(q, i, j, nx, ny)] =
                    post_collision[flat_index(q, source_i, source_j, nx, ny)];
            }
        }
    }
}

fn run_kernel(
    current: &mut [f64],
    post_collision: &mut [f64],
    next_state: &mut [f64],
    nx: usize,
    ny: usize,
    steps: usize,
) -> bool {
    let mut active_is_current = true;
    for _ in 0..steps {
        // 双缓冲交换避免把整场复制混入核心 kernel 计时边界。
        if active_is_current {
            collide_and_stream(current, post_collision, next_state, nx, ny);
        } else {
            collide_and_stream(next_state, post_collision, current, nx, ny);
        }
        active_is_current = !active_is_current;
    }
    active_is_current
}

fn checksum(values: &[f64]) -> f64 {
    values.iter().sum()
}

fn write_distribution(values: &[f64], config: &Config) -> Result<(), Box<dyn Error>> {
    let output = config
        .output
        .as_ref()
        .ok_or("--output is required in compute mode")?;
    let file = File::create(output)?;
    let mut writer = BufWriter::new(file);
    writeln!(writer, "{} {} {}", D2Q9_Q, config.ny, config.nx)?;
    // Python runner 按同样的一维顺序读回，再 reshape 成 (9, ny, nx)。
    for value in values {
        writeln!(writer, "{value:.17e}")?;
    }
    Ok(())
}

fn run_compute(config: &Config) -> Result<(), Box<dyn Error>> {
    // compute 模式只生成最终分布函数，用于统一验证，不记录 timing。
    let mut current = generate_input(config.nx, config.ny);
    let mut post_collision = vec![0.0; current.len()];
    let mut next_state = vec![0.0; current.len()];
    let final_in_current = run_kernel(
        &mut current,
        &mut post_collision,
        &mut next_state,
        config.nx,
        config.ny,
        config.steps,
    );
    if final_in_current {
        write_distribution(&current, config)
    } else {
        write_distribution(&next_state, config)
    }
}

fn timed_run_seconds(
    base_input: &[f64],
    current: &mut [f64],
    post_collision: &mut [f64],
    next_state: &mut [f64],
    config: &Config,
) -> (f64, f64) {
    // 每个样本都从同一份初始分布开始，避免上一次 streaming 状态泄漏到下一次。
    current.copy_from_slice(base_input);
    let started_at = Instant::now();
    let final_in_current = run_kernel(
        current,
        post_collision,
        next_state,
        config.nx,
        config.ny,
        config.steps,
    );
    let elapsed = started_at.elapsed().as_secs_f64();
    let final_checksum = if final_in_current {
        checksum(current)
    } else {
        checksum(next_state)
    };
    (elapsed, final_checksum)
}

fn run_bench(config: &Config) {
    // 输入生成和数组分配在计时区间外完成，只让 Instant 包住核心 LBM。
    let base_input = generate_input(config.nx, config.ny);
    let mut current = vec![0.0; base_input.len()];
    let mut post_collision = vec![0.0; base_input.len()];
    let mut next_state = vec![0.0; base_input.len()];

    let mut final_checksum = 0.0;
    for _ in 0..config.warmups {
        (_, final_checksum) = timed_run_seconds(
            &base_input,
            &mut current,
            &mut post_collision,
            &mut next_state,
            config,
        );
    }

    let mut samples = Vec::with_capacity(config.runs);
    for _ in 0..config.runs {
        let (elapsed, checksum_value) = timed_run_seconds(
            &base_input,
            &mut current,
            &mut post_collision,
            &mut next_state,
            config,
        );
        final_checksum = checksum_value;
        samples.push(elapsed);
    }
    // 与其他原生实现一致，报告排序后的中位样本；throughput 即 MLUPS。
    samples.sort_by(|left, right| left.partial_cmp(right).unwrap());

    let median = samples[samples.len() / 2];
    let time_per_step = median / config.steps as f64;
    let active_cells = (config.nx * config.ny) as f64;
    let throughput = active_cells * config.steps as f64 / median / 1.0e6;

    println!("kernel_name=lbm_d2q9");
    println!("language=rust");
    println!("implementation=rust_native");
    println!("compiler_or_runtime=rust");
    println!("compiler_flags=unknown");
    println!("precision=float64");
    println!("data_layout=q_major_3d_shape_9_ny_nx_periodic_pull_streaming");
    println!("array_size={}x{}", config.ny, config.nx);
    println!("num_steps={}", config.steps);
    println!("runs={}", config.runs);
    println!("wall_time_seconds={median:.17e}");
    println!("time_per_step_seconds={time_per_step:.17e}");
    println!("throughput_mcells_per_second={throughput:.17e}");
    println!("checksum={final_checksum:.17e}");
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
