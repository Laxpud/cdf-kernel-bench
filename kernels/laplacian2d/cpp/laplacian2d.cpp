#include <algorithm>
#include <chrono>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kDefaultNx = 512;
constexpr int kDefaultNy = 512;
constexpr int kDefaultSteps = 20;

struct Config {
    std::string mode = "compute";
    int nx = kDefaultNx;
    int ny = kDefaultNy;
    int steps = kDefaultSteps;
    int warmups = 1;
    int runs = 5;
    std::string output;
};

int flat_index(int i, int j, int nx) {
    return j * nx + i;
}

double deterministic_value(int i, int j, int nx, int ny) {
    const double x = static_cast<double>(i) / static_cast<double>(nx - 1);
    const double y = static_cast<double>(j) / static_cast<double>(ny - 1);
    return 1.0 + 0.25 * x - 0.5 * y + 0.125 * x * y
        + 0.01 * static_cast<double>((i % 17) - 8)
        - 0.02 * static_cast<double>((j % 19) - 9);
}

void validate_config(const Config& config) {
    if (config.nx < 3 || config.ny < 3) {
        throw std::invalid_argument("nx and ny must both be at least 3");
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
    } catch (const std::exception& exc) {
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
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            field[flat_index(i, j, nx)] = deterministic_value(i, j, nx, ny);
        }
    }
    return field;
}

void run_kernel(
    std::vector<double>& current,
    std::vector<double>& scratch,
    int nx,
    int ny,
    int steps
) {
    std::vector<double>* source = &current;
    std::vector<double>* target = &scratch;

    for (int step = 0; step < steps; ++step) {
        // 每一步显式清零输出网格，使边界点固定为 0.0。
        std::fill(target->begin(), target->end(), 0.0);
        for (int j = 1; j < ny - 1; ++j) {
            for (int i = 1; i < nx - 1; ++i) {
                const int center = flat_index(i, j, nx);
                (*target)[center] =
                    (*source)[flat_index(i - 1, j, nx)]
                    + (*source)[flat_index(i + 1, j, nx)]
                    + (*source)[flat_index(i, j - 1, nx)]
                    + (*source)[flat_index(i, j + 1, nx)]
                    - 4.0 * (*source)[center];
            }
        }
        std::swap(source, target);
    }

    if (source != &current) {
        current.swap(scratch);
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
    for (const double value : field) {
        output << value << '\n';
    }
}

double timed_run_seconds(
    const std::vector<double>& base_input,
    std::vector<double>& current,
    std::vector<double>& scratch,
    const Config& config
) {
    current = base_input;
    const auto started_at = std::chrono::steady_clock::now();
    run_kernel(current, scratch, config.nx, config.ny, config.steps);
    const auto finished_at = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(finished_at - started_at).count();
}

void run_compute(const Config& config) {
    std::vector<double> current = generate_input(config.nx, config.ny);
    std::vector<double> scratch(current.size(), 0.0);
    run_kernel(current, scratch, config.nx, config.ny, config.steps);
    write_field(current, config);
}

void run_bench(const Config& config) {
    const std::vector<double> base_input = generate_input(config.nx, config.ny);
    std::vector<double> current(base_input.size(), 0.0);
    std::vector<double> scratch(base_input.size(), 0.0);

    for (int run = 0; run < config.warmups; ++run) {
        timed_run_seconds(base_input, current, scratch, config);
    }

    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(config.runs));
    for (int run = 0; run < config.runs; ++run) {
        samples.push_back(timed_run_seconds(base_input, current, scratch, config));
    }

    std::sort(samples.begin(), samples.end());
    const double median = samples[samples.size() / 2];
    const double time_per_step = median / static_cast<double>(config.steps);
    const double active_cells = static_cast<double>((config.nx - 2) * (config.ny - 2));
    const double throughput = active_cells * static_cast<double>(config.steps) / median / 1.0e6;

    std::cout << std::setprecision(17)
              << "kernel_name=laplacian2d\n"
              << "language=cpp\n"
              << "implementation=cpp_native\n"
              << "compiler_or_runtime=" << compiler_label() << '\n'
              << "compiler_flags=unknown\n"
              << "precision=float64\n"
              << "data_layout=row_major_2d_shape_ny_nx\n"
              << "array_size=" << config.ny << 'x' << config.nx << '\n'
              << "num_steps=" << config.steps << '\n'
              << "runs=" << config.runs << '\n'
              << "wall_time_seconds=" << median << '\n'
              << "time_per_step_seconds=" << time_per_step << '\n'
              << "throughput_mcells_per_second=" << throughput << '\n'
              << "checksum=" << checksum(current) << '\n';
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
