#include <algorithm>
#include <array>
#include <chrono>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// C++ 原生实现提供两种模式：
// compute 输出完整分布函数给 Python runner 验证，bench 只计核心 LBM 时间。
namespace {

constexpr int kDefaultNx = 128;
constexpr int kDefaultNy = 128;
constexpr int kDefaultSteps = 20;
constexpr int kD2Q9Q = 9;
constexpr double kRelaxationOmega = 1.1;
constexpr std::array<int, kD2Q9Q> kCx = {0, 1, 0, -1, 0, 1, -1, -1, 1};
constexpr std::array<int, kD2Q9Q> kCy = {0, 0, 1, 0, -1, 1, 1, -1, -1};
constexpr std::array<double, kD2Q9Q> kWeights = {
    4.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
};

struct Config {
    std::string mode = "compute";
    int nx = kDefaultNx;
    int ny = kDefaultNy;
    int steps = kDefaultSteps;
    int warmups = 1;
    int runs = 5;
    std::string output;
};

struct Macros {
    double rho;
    double ux;
    double uy;
};

// q-major 分布函数：第 q 个方向、第 j 行、第 i 列映射到 q * ny * nx + j * nx + i。
int flat_index(int q, int i, int j, int nx, int ny) {
    return q * nx * ny + j * nx + i;
}

int wrap_neighbor(int value, int limit) {
    // D2Q9 streaming 每次只偏移 -1/0/+1，因此一次加减即可完成周期包裹。
    if (value < 0) {
        return value + limit;
    }
    if (value >= limit) {
        return value - limit;
    }
    return value;
}

double equilibrium_population(int q, double rho, double ux, double uy) {
    const double cx = static_cast<double>(kCx[q]);
    const double cy = static_cast<double>(kCy[q]);
    const double cu = cx * ux + cy * uy;
    const double u2 = ux * ux + uy * uy;
    return kWeights[q] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2);
}

Macros deterministic_macros(int i, int j, int nx, int ny) {
    // 输入宏观量公式必须与 Python reference 完全一致，否则验证会比较到输入差异。
    const double x = (static_cast<double>(i) + 0.5) / static_cast<double>(nx);
    const double y = (static_cast<double>(j) + 0.5) / static_cast<double>(ny);
    const double rho =
        1.0 + 0.02 * (x - y) + 0.001 * static_cast<double>(((3 * i + 5 * j) % 17) - 8);
    const double ux =
        0.04 * (x - 0.5) + 0.002 * static_cast<double>(((i + 2 * j) % 13) - 6);
    const double uy =
        -0.03 * (y - 0.5) + 0.002 * static_cast<double>(((2 * i + j) % 11) - 5);
    return Macros{rho, ux, uy};
}

double deterministic_distribution(int q, int i, int j, int nx, int ny) {
    const Macros macros = deterministic_macros(i, j, nx, ny);
    const double perturbation =
        1.0e-4 * kWeights[q] * macros.rho
        * static_cast<double>((((q + 1) * (i + 1) + (q + 3) * (j + 2)) % 7) - 3);
    return equilibrium_population(q, macros.rho, macros.ux, macros.uy) + perturbation;
}

void validate_config(const Config& config) {
    // 周期 streaming 至少需要每个方向两个节点，避免周期邻居退化成自己。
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
    std::vector<double> distribution(
        static_cast<size_t>(kD2Q9Q) * static_cast<size_t>(nx) * static_cast<size_t>(ny)
    );
    // 生成顺序和存储顺序都采用 q-major，便于与 Python 读回结果对应。
    for (int q = 0; q < kD2Q9Q; ++q) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                distribution[flat_index(q, i, j, nx, ny)] =
                    deterministic_distribution(q, i, j, nx, ny);
            }
        }
    }
    return distribution;
}

void collide_and_stream(
    const std::vector<double>& source,
    std::vector<double>& post_collision,
    std::vector<double>& target,
    int nx,
    int ny
) {
    // collision 阶段先计算每个节点的 rho/ux/uy，再写出 post-collision 分布函数。
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const double f0 = source[flat_index(0, i, j, nx, ny)];
            const double f1 = source[flat_index(1, i, j, nx, ny)];
            const double f2 = source[flat_index(2, i, j, nx, ny)];
            const double f3 = source[flat_index(3, i, j, nx, ny)];
            const double f4 = source[flat_index(4, i, j, nx, ny)];
            const double f5 = source[flat_index(5, i, j, nx, ny)];
            const double f6 = source[flat_index(6, i, j, nx, ny)];
            const double f7 = source[flat_index(7, i, j, nx, ny)];
            const double f8 = source[flat_index(8, i, j, nx, ny)];
            const double rho = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8;
            const double inv_rho = 1.0 / rho;
            const double ux = (f1 + f5 + f8 - f3 - f6 - f7) * inv_rho;
            const double uy = (f2 + f5 + f6 - f4 - f7 - f8) * inv_rho;

            for (int q = 0; q < kD2Q9Q; ++q) {
                const int index = flat_index(q, i, j, nx, ny);
                const double feq = equilibrium_population(q, rho, ux, uy);
                post_collision[index] =
                    source[index] - kRelaxationOmega * (source[index] - feq);
            }
        }
    }

    // pull streaming：目标节点从反方向的周期邻居拉取上一阶段 post_collision。
    for (int q = 0; q < kD2Q9Q; ++q) {
        const int cx = kCx[q];
        const int cy = kCy[q];
        for (int j = 0; j < ny; ++j) {
            const int source_j = wrap_neighbor(j - cy, ny);
            for (int i = 0; i < nx; ++i) {
                const int source_i = wrap_neighbor(i - cx, nx);
                target[flat_index(q, i, j, nx, ny)] =
                    post_collision[flat_index(q, source_i, source_j, nx, ny)];
            }
        }
    }
}

bool run_kernel(
    std::vector<double>& current,
    std::vector<double>& post_collision,
    std::vector<double>& next_state,
    int nx,
    int ny,
    int steps
) {
    bool active_is_current = true;
    for (int step = 0; step < steps; ++step) {
        // 双缓冲交换避免把整场复制混入核心 kernel 计时边界。
        if (active_is_current) {
            collide_and_stream(current, post_collision, next_state, nx, ny);
        } else {
            collide_and_stream(next_state, post_collision, current, nx, ny);
        }
        active_is_current = !active_is_current;
    }
    return active_is_current;
}

double checksum(const std::vector<double>& values) {
    double total = 0.0;
    for (const double value : values) {
        total += value;
    }
    return total;
}

void write_distribution(const std::vector<double>& distribution, const Config& config) {
    if (config.output.empty()) {
        throw std::invalid_argument("--output is required in compute mode");
    }
    std::ofstream output(config.output);
    if (!output) {
        throw std::runtime_error("failed to open output file: " + config.output);
    }
    output << kD2Q9Q << ' ' << config.ny << ' ' << config.nx << '\n';
    output << std::setprecision(17);
    // Python runner 按同样的 q-major 顺序读回，再 reshape 成 (9, ny, nx)。
    for (const double value : distribution) {
        output << value << '\n';
    }
}

double timed_run_seconds(
    const std::vector<double>& base_input,
    std::vector<double>& current,
    std::vector<double>& post_collision,
    std::vector<double>& next_state,
    const Config& config,
    double& final_checksum
) {
    // 每个样本都从同一份初始分布开始，避免上一次 streaming 状态泄漏到下一次。
    current = base_input;
    const auto started_at = std::chrono::steady_clock::now();
    const bool final_in_current = run_kernel(
        current,
        post_collision,
        next_state,
        config.nx,
        config.ny,
        config.steps
    );
    const auto finished_at = std::chrono::steady_clock::now();
    final_checksum = checksum(final_in_current ? current : next_state);
    return std::chrono::duration<double>(finished_at - started_at).count();
}

void run_compute(const Config& config) {
    // compute 模式不做重复计时，只生成最终分布函数数组供统一 runner 验证。
    std::vector<double> current = generate_input(config.nx, config.ny);
    std::vector<double> post_collision(current.size(), 0.0);
    std::vector<double> next_state(current.size(), 0.0);
    const bool final_in_current = run_kernel(
        current,
        post_collision,
        next_state,
        config.nx,
        config.ny,
        config.steps
    );
    write_distribution(final_in_current ? current : next_state, config);
}

void run_bench(const Config& config) {
    // bench 模式自己计时核心 LBM，Python 只解析 key=value 输出。
    const std::vector<double> base_input = generate_input(config.nx, config.ny);
    std::vector<double> current(base_input.size(), 0.0);
    std::vector<double> post_collision(base_input.size(), 0.0);
    std::vector<double> next_state(base_input.size(), 0.0);

    double final_checksum = 0.0;
    for (int run = 0; run < config.warmups; ++run) {
        timed_run_seconds(
            base_input,
            current,
            post_collision,
            next_state,
            config,
            final_checksum
        );
    }

    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(config.runs));
    for (int run = 0; run < config.runs; ++run) {
        samples.push_back(
            timed_run_seconds(
                base_input,
                current,
                post_collision,
                next_state,
                config,
                final_checksum
            )
        );
    }

    // 与其他原生实现一致，报告排序后的中位样本；throughput 即 MLUPS。
    std::sort(samples.begin(), samples.end());
    const double median = samples[samples.size() / 2];
    const double time_per_step = median / static_cast<double>(config.steps);
    const double active_cells = static_cast<double>(config.nx * config.ny);
    const double throughput =
        active_cells * static_cast<double>(config.steps) / median / 1.0e6;

    std::cout << std::setprecision(17)
              << "kernel_name=lbm_d2q9\n"
              << "language=cpp\n"
              << "implementation=cpp_native\n"
              << "compiler_or_runtime=" << compiler_label() << '\n'
              << "compiler_flags=unknown\n"
              << "precision=float64\n"
              << "data_layout=q_major_3d_shape_9_ny_nx_periodic_pull_streaming\n"
              << "array_size=" << config.ny << 'x' << config.nx << '\n'
              << "num_steps=" << config.steps << '\n'
              << "runs=" << config.runs << '\n'
              << "wall_time_seconds=" << median << '\n'
              << "time_per_step_seconds=" << time_per_step << '\n'
              << "throughput_mcells_per_second=" << throughput << '\n'
              << "checksum=" << final_checksum << '\n';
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
