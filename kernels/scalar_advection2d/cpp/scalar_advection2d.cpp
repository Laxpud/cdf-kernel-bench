#include <algorithm>
#include <chrono>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// C++ 原生实现提供两种模式：
// compute 输出完整 residual 给 Python runner 验证，bench 只计核心 kernel 时间。
namespace {

constexpr int kDefaultNx = 512;
constexpr int kDefaultNy = 512;
constexpr int kDefaultSteps = 20;
constexpr double kVelocityX = 0.75;
constexpr double kVelocityY = 0.25;

struct Config {
    std::string mode = "compute";
    int nx = kDefaultNx;
    int ny = kDefaultNy;
    int steps = kDefaultSteps;
    int warmups = 1;
    int runs = 5;
    std::string output;
};

// 内部场使用 row-major 一维数组：第 j 行第 i 列映射到 j * nx + i。
int flat_index(int i, int j, int nx) {
    return j * nx + i;
}

// ghost 数组同样使用 row-major，但宽度是 nx + 2。
int ghost_index(int i, int j, int ghost_nx) {
    return j * ghost_nx + i;
}

double deterministic_value(int i, int j, int nx, int ny) {
    // 输入公式必须与 Python reference 完全一致，否则验证会比较到输入差异。
    const double x = (static_cast<double>(i) + 0.5) / static_cast<double>(nx);
    const double y = (static_cast<double>(j) + 0.5) / static_cast<double>(ny);
    return 1.0 + 0.20 * x - 0.15 * y + 0.07 * x * y
        + 0.01 * static_cast<double>(((3 * i + 5 * j) % 23) - 11);
}

void validate_config(const Config& config) {
    // 周期迎风差分至少需要每个方向两个 cell，避免周期邻居退化成自己。
    if (config.nx < 2 || config.ny < 2) {
        throw std::invalid_argument("nx and ny must both be at least 2");
    }
    if (config.steps < 1) {
        throw std::invalid_argument("steps must be at least 1");
    }
    if (config.warmups < 0) {
        throw std::invalid_argument("warmups must be non-negative");
    }
    if (config.runs < 1) {
        throw std::invalid_argument("runs must be at least 1");
    }
}

int parse_int(const std::string& value, const std::string& name) {
    try {
        size_t consumed = 0;
        const int parsed = std::stoi(value, &consumed);
        if (consumed != value.size()) {
            throw std::invalid_argument("trailing characters");
        }
        return parsed;
    } catch (const std::exception&) {
        throw std::invalid_argument("invalid integer for " + name + ": " + value);
    }
}

Config parse_args(int argc, char** argv) {
    Config config;
    for (int index = 1; index < argc; ++index) {
        const std::string arg = argv[index];
        auto read_next = [&](const std::string& name) -> std::string {
            if (index + 1 >= argc) {
                throw std::invalid_argument("missing value after " + name);
            }
            ++index;
            return argv[index];
        };

        if (arg == "--mode") {
            config.mode = read_next(arg);
        } else if (arg == "--nx") {
            config.nx = parse_int(read_next(arg), arg);
        } else if (arg == "--ny") {
            config.ny = parse_int(read_next(arg), arg);
        } else if (arg == "--steps") {
            config.steps = parse_int(read_next(arg), arg);
        } else if (arg == "--warmups") {
            config.warmups = parse_int(read_next(arg), arg);
        } else if (arg == "--runs") {
            config.runs = parse_int(read_next(arg), arg);
        } else if (arg == "--output") {
            config.output = read_next(arg);
        } else {
            throw std::invalid_argument("unknown argument: " + arg);
        }
    }
    validate_config(config);
    return config;
}

std::string compiler_label() {
    // 编译器标签进入结果元数据，帮助解释同一代码在不同工具链下的差异。
#if defined(__clang__)
    return std::string("clang++ ") + __clang_version__;
#elif defined(__GNUC__)
    return std::string("g++ ") + __VERSION__;
#elif defined(_MSC_VER)
    return std::string("MSVC ") + std::to_string(_MSC_VER);
#else
    return "unknown_cpp_compiler";
#endif
}

std::vector<double> generate_input(int nx, int ny) {
    std::vector<double> field(static_cast<size_t>(nx) * static_cast<size_t>(ny));
    // 生成顺序和存储顺序都采用 row-major，便于与 Python 读回结果对应。
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            field[flat_index(i, j, nx)] = deterministic_value(i, j, nx, ny);
        }
    }
    return field;
}

void fill_periodic_ghost_cells(
    const std::vector<double>& current,
    std::vector<double>& ghost,
    int nx,
    int ny
) {
    const int ghost_nx = nx + 2;

    // 先填内部场和左右 ghost columns，表达 x 方向周期边界。
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            ghost[ghost_index(i + 1, j + 1, ghost_nx)] =
                current[flat_index(i, j, nx)];
        }
        ghost[ghost_index(0, j + 1, ghost_nx)] =
            current[flat_index(nx - 1, j, nx)];
        ghost[ghost_index(nx + 1, j + 1, ghost_nx)] =
            current[flat_index(0, j, nx)];
    }

    // 再填上下 ghost rows 和四个角，对应 y 方向周期边界。
    for (int i = 0; i < nx; ++i) {
        ghost[ghost_index(i + 1, 0, ghost_nx)] =
            current[flat_index(i, ny - 1, nx)];
        ghost[ghost_index(i + 1, ny + 1, ghost_nx)] =
            current[flat_index(i, 0, nx)];
    }
    ghost[ghost_index(0, 0, ghost_nx)] = current[flat_index(nx - 1, ny - 1, nx)];
    ghost[ghost_index(nx + 1, 0, ghost_nx)] = current[flat_index(0, ny - 1, nx)];
    ghost[ghost_index(0, ny + 1, ghost_nx)] = current[flat_index(nx - 1, 0, nx)];
    ghost[ghost_index(nx + 1, ny + 1, ghost_nx)] = current[flat_index(0, 0, nx)];
}

void run_kernel(
    const std::vector<double>& current,
    std::vector<double>& ghost,
    std::vector<double>& residual,
    int nx,
    int ny,
    int steps
) {
    const int ghost_nx = nx + 2;
    const double inv_dx = static_cast<double>(nx);
    const double inv_dy = static_cast<double>(ny);

    for (int step = 0; step < steps; ++step) {
        // 本 benchmark 不推进 current，只重复同一个 residual kernel 以扩大计时量。
        fill_periodic_ghost_cells(current, ghost, nx, ny);
        for (int j = 0; j < ny; ++j) {
            const int ghost_j = j + 1;
            for (int i = 0; i < nx; ++i) {
                const int ghost_i = i + 1;
                const double dphi_dx =
                    (ghost[ghost_index(ghost_i, ghost_j, ghost_nx)]
                     - ghost[ghost_index(ghost_i - 1, ghost_j, ghost_nx)])
                    * inv_dx;
                const double dphi_dy =
                    (ghost[ghost_index(ghost_i, ghost_j, ghost_nx)]
                     - ghost[ghost_index(ghost_i, ghost_j - 1, ghost_nx)])
                    * inv_dy;
                residual[flat_index(i, j, nx)] =
                    -(kVelocityX * dphi_dx + kVelocityY * dphi_dy);
            }
        }
    }
}

double checksum(const std::vector<double>& values) {
    double total = 0.0;
    for (const double value : values) {
        total += value;
    }
    return total;
}

void write_field(const std::vector<double>& field, const Config& config) {
    if (config.output.empty()) {
        throw std::invalid_argument("--output is required in compute mode");
    }
    std::ofstream output(config.output);
    if (!output) {
        throw std::runtime_error("failed to open output file: " + config.output);
    }
    output << config.ny << ' ' << config.nx << '\n';
    output << std::setprecision(17);
    // Python runner 按同样的 row-major 顺序读回，再 reshape 成 (ny, nx)。
    for (const double value : field) {
        output << value << '\n';
    }
}

double timed_run_seconds(
    const std::vector<double>& base_input,
    std::vector<double>& current,
    std::vector<double>& ghost,
    std::vector<double>& residual,
    const Config& config
) {
    // current 理论上不被修改，仍重置一次以保持每个样本从同一状态开始。
    current = base_input;
    const auto started_at = std::chrono::steady_clock::now();
    run_kernel(current, ghost, residual, config.nx, config.ny, config.steps);
    const auto finished_at = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(finished_at - started_at).count();
}

void run_compute(const Config& config) {
    // compute 模式不做重复计时，只生成 residual 数组供统一 runner 验证。
    const std::vector<double> current = generate_input(config.nx, config.ny);
    std::vector<double> ghost(
        static_cast<size_t>(config.nx + 2) * static_cast<size_t>(config.ny + 2),
        0.0
    );
    std::vector<double> residual(current.size(), 0.0);
    run_kernel(current, ghost, residual, config.nx, config.ny, config.steps);
    write_field(residual, config);
}

void run_bench(const Config& config) {
    // bench 模式自己计时核心 kernel，Python 只解析 key=value 输出。
    const std::vector<double> base_input = generate_input(config.nx, config.ny);
    std::vector<double> current(base_input.size(), 0.0);
    std::vector<double> ghost(
        static_cast<size_t>(config.nx + 2) * static_cast<size_t>(config.ny + 2),
        0.0
    );
    std::vector<double> residual(base_input.size(), 0.0);

    for (int run = 0; run < config.warmups; ++run) {
        timed_run_seconds(base_input, current, ghost, residual, config);
    }

    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(config.runs));
    for (int run = 0; run < config.runs; ++run) {
        samples.push_back(timed_run_seconds(base_input, current, ghost, residual, config));
    }

    // 与 laplacian2d 原生实现一致，报告排序后的中位样本。
    std::sort(samples.begin(), samples.end());
    const double median = samples[samples.size() / 2];
    const double time_per_step = median / static_cast<double>(config.steps);
    const double active_cells = static_cast<double>(config.nx * config.ny);
    const double throughput =
        active_cells * static_cast<double>(config.steps) / median / 1.0e6;

    std::cout << std::setprecision(17)
              << "kernel_name=scalar_advection2d\n"
              << "language=cpp\n"
              << "implementation=cpp_native\n"
              << "compiler_or_runtime=" << compiler_label() << '\n'
              << "compiler_flags=unknown\n"
              << "precision=float64\n"
              << "data_layout=row_major_2d_shape_ny_nx_with_periodic_ghost_cells\n"
              << "array_size=" << config.ny << 'x' << config.nx << '\n'
              << "num_steps=" << config.steps << '\n'
              << "runs=" << config.runs << '\n'
              << "wall_time_seconds=" << median << '\n'
              << "time_per_step_seconds=" << time_per_step << '\n'
              << "throughput_mcells_per_second=" << throughput << '\n'
              << "checksum=" << checksum(residual) << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Config config = parse_args(argc, argv);
        if (config.mode == "compute") {
            run_compute(config);
        } else if (config.mode == "bench") {
            run_bench(config);
        } else {
            throw std::invalid_argument("unknown mode: " + config.mode);
        }
    } catch (const std::exception& exc) {
        std::cerr << "error: " << exc.what() << '\n';
        return 2;
    }
    return 0;
}
