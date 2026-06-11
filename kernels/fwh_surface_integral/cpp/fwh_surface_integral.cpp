#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// C++ 原生实现提供两种模式：
// compute 输出完整 observer-time 信号给 Python runner 验证，bench 只计核心积分时间。
namespace {

constexpr int kDefaultFaces = 512;
constexpr int kDefaultObservers = 8;
constexpr int kDefaultTimes = 128;
constexpr int kDefaultSteps = 3;
constexpr int kSourceTimePadding = 128;
constexpr double kSourceDt = 2.0e-4;
constexpr double kSoundSpeed = 340.0;
constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kFourPi = 4.0 * kPi;

struct Config {
    std::string mode = "compute";
    int faces = kDefaultFaces;
    int observers = kDefaultObservers;
    int times = kDefaultTimes;
    int steps = kDefaultSteps;
    int warmups = 1;
    int runs = 5;
    std::string output;
};

struct InputData {
    std::vector<double> centers;
    std::vector<double> normals;
    std::vector<double> areas;
    std::vector<double> signal_history;
    std::vector<double> observers;
    std::vector<double> observer_times;
    int source_times = 0;
};

// 三维向量按 entity-major 存储：第 entity 个三维量的 component 映射到 entity * 3 + component。
int vector3_index(int entity_index, int component) {
    return entity_index * 3 + component;
}

// 源项历史采用 row-major (face, source_time)，单个 face 的时间序列连续。
int signal_index(int face_index, int time_index, int source_times) {
    return face_index * source_times + time_index;
}

// 输出采用 row-major (observer, observer_time)，单个 observer 的信号连续。
int output_index(int observer_index, int time_index, int times) {
    return observer_index * times + time_index;
}

void validate_config(const Config& config) {
    // 至少一个 face 和 observer 才能构成 surface-to-observer 积分。
    if (config.faces < 1) {
        throw std::invalid_argument("faces must be at least 1");
    }
    if (config.observers < 1) {
        throw std::invalid_argument("observers must be at least 1");
    }
    if (config.times < 1) {
        throw std::invalid_argument("times must be at least 1");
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
        } else if (arg == "--faces") {
            config.faces = parse_int(read_next(arg), arg);
        } else if (arg == "--observers") {
            config.observers = parse_int(read_next(arg), arg);
        } else if (arg == "--times") {
            config.times = parse_int(read_next(arg), arg);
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

double source_value(int face_index, double time_value) {
    const double phase = 0.17 * static_cast<double>(face_index % 19);
    const double frequency = 85.0 + 3.0 * static_cast<double>(face_index % 11);
    const double amplitude =
        1.0 + 0.05 * static_cast<double>((face_index % 7) - 3);
    return amplitude
        * (std::sin(2.0 * kPi * frequency * time_value + phase)
           + 0.25 * std::cos(kPi * frequency * time_value + 0.5 * phase));
}

void normalize3(
    double x,
    double y,
    double z,
    double& nx,
    double& ny,
    double& nz
) {
    const double length = std::sqrt(x * x + y * y + z * z);
    if (length == 0.0) {
        throw std::invalid_argument("cannot normalize a zero vector");
    }
    nx = x / length;
    ny = y / length;
    nz = z / length;
}

InputData generate_input(const Config& config) {
    InputData data;
    data.source_times = config.times + kSourceTimePadding;
    data.centers.resize(static_cast<size_t>(config.faces) * 3U);
    data.normals.resize(static_cast<size_t>(config.faces) * 3U);
    data.areas.resize(static_cast<size_t>(config.faces));
    data.observers.resize(static_cast<size_t>(config.observers) * 3U);
    data.observer_times.resize(static_cast<size_t>(config.times));
    data.signal_history.resize(
        static_cast<size_t>(config.faces) * static_cast<size_t>(data.source_times)
    );

    // surface face 分布在轻微起伏的椭圆柱面上，与 Python reference 的公式一致。
    for (int face = 0; face < config.faces; ++face) {
        const double angle =
            2.0 * kPi * (static_cast<double>(face) + 0.5)
            / static_cast<double>(config.faces);
        const double z_fraction =
            (static_cast<double>((17 * face) % config.faces) + 0.5)
            / static_cast<double>(config.faces);
        const double z = -0.45 + 0.90 * z_fraction;
        const double radius = 1.0 + 0.08 * std::cos(3.0 * angle);
        data.centers[vector3_index(face, 0)] = radius * std::cos(angle);
        data.centers[vector3_index(face, 1)] = 0.75 * radius * std::sin(angle);
        data.centers[vector3_index(face, 2)] = z;
        normalize3(
            std::cos(angle),
            std::sin(angle),
            0.20 * std::sin(z),
            data.normals[vector3_index(face, 0)],
            data.normals[vector3_index(face, 1)],
            data.normals[vector3_index(face, 2)]
        );
        data.areas[face] = kFourPi / static_cast<double>(config.faces)
            * (1.0 + 0.02 * static_cast<double>((face % 5) - 2));
    }

    // observer 放在远场圆周上，z 方向轻微错开以覆盖多个 retarded-time 插值位置。
    for (int observer = 0; observer < config.observers; ++observer) {
        const double angle =
            2.0 * kPi * static_cast<double>(observer)
            / static_cast<double>(config.observers);
        data.observers[vector3_index(observer, 0)] = 6.0 * std::cos(angle);
        data.observers[vector3_index(observer, 1)] = 6.0 * std::sin(angle);
        data.observers[vector3_index(observer, 2)] =
            0.35 * static_cast<double>((observer % 3) - 1);
    }

    double max_delay = 0.0;
    for (int observer = 0; observer < config.observers; ++observer) {
        for (int face = 0; face < config.faces; ++face) {
            const double dx =
                data.observers[vector3_index(observer, 0)]
                - data.centers[vector3_index(face, 0)];
            const double dy =
                data.observers[vector3_index(observer, 1)]
                - data.centers[vector3_index(face, 1)];
            const double dz =
                data.observers[vector3_index(observer, 2)]
                - data.centers[vector3_index(face, 2)];
            max_delay = std::max(max_delay, std::sqrt(dx * dx + dy * dy + dz * dz) / kSoundSpeed);
        }
    }
    const double observer_start = max_delay + 2.0 * kSourceDt;
    for (int time = 0; time < config.times; ++time) {
        data.observer_times[time] = observer_start + kSourceDt * static_cast<double>(time);
    }

    // 合成源项时间历程按 face-major 写入；插值时固定 face 后访问相邻时间样本。
    for (int face = 0; face < config.faces; ++face) {
        for (int time = 0; time < data.source_times; ++time) {
            data.signal_history[signal_index(face, time, data.source_times)] =
                source_value(face, static_cast<double>(time) * kSourceDt);
        }
    }

    return data;
}

double interpolate_sample(
    const InputData& data,
    int face,
    double retarded_time
) {
    const double scaled = retarded_time / kSourceDt;
    const int lower = static_cast<int>(std::floor(scaled));
    if (lower < 0 || lower >= data.source_times - 1) {
        return 0.0;
    }
    const double fraction = scaled - static_cast<double>(lower);
    const double left = data.signal_history[signal_index(face, lower, data.source_times)];
    const double right =
        data.signal_history[signal_index(face, lower + 1, data.source_times)];
    return (1.0 - fraction) * left + fraction * right;
}

void run_kernel(const InputData& data, std::vector<double>& output, const Config& config) {
    for (int step = 0; step < config.steps; ++step) {
        // steps 只重复同一段积分以扩大计时量，不推进源项或 observer 时间。
        for (int observer = 0; observer < config.observers; ++observer) {
            const double ox = data.observers[vector3_index(observer, 0)];
            const double oy = data.observers[vector3_index(observer, 1)];
            const double oz = data.observers[vector3_index(observer, 2)];
            for (int time = 0; time < config.times; ++time) {
                const double observer_time = data.observer_times[time];
                double accumulator = 0.0;
                for (int face = 0; face < config.faces; ++face) {
                    const double dx = ox - data.centers[vector3_index(face, 0)];
                    const double dy = oy - data.centers[vector3_index(face, 1)];
                    const double dz = oz - data.centers[vector3_index(face, 2)];
                    const double radius = std::sqrt(dx * dx + dy * dy + dz * dz);
                    const double directivity =
                        (data.normals[vector3_index(face, 0)] * dx
                         + data.normals[vector3_index(face, 1)] * dy
                         + data.normals[vector3_index(face, 2)] * dz)
                        / radius;
                    const double retarded_time =
                        observer_time - radius / kSoundSpeed;
                    const double sampled_source =
                        interpolate_sample(data, face, retarded_time);
                    accumulator +=
                        data.areas[face] * directivity * sampled_source
                        / (kFourPi * radius);
                }
                output[output_index(observer, time, config.times)] = accumulator;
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
    output << config.observers << ' ' << config.times << '\n';
    output << std::setprecision(17);
    // Python runner 按 observer-major row-major 顺序读回，再 reshape 成 (observers, times)。
    for (const double value : field) {
        output << value << '\n';
    }
}

double timed_run_seconds(
    const InputData& data,
    std::vector<double>& output,
    const Config& config
) {
    const auto started_at = std::chrono::steady_clock::now();
    run_kernel(data, output, config);
    const auto finished_at = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(finished_at - started_at).count();
}

void run_compute(const Config& config) {
    // compute 模式只生成 observer-time 信号，用于统一验证，不记录 timing。
    const InputData data = generate_input(config);
    std::vector<double> output(
        static_cast<size_t>(config.observers) * static_cast<size_t>(config.times),
        0.0
    );
    run_kernel(data, output, config);
    write_field(output, config);
}

void run_bench(const Config& config) {
    // 输入生成和数组分配在计时区间外完成，只让计时器包住核心积分。
    const InputData data = generate_input(config);
    std::vector<double> output(
        static_cast<size_t>(config.observers) * static_cast<size_t>(config.times),
        0.0
    );

    for (int run = 0; run < config.warmups; ++run) {
        timed_run_seconds(data, output, config);
    }

    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(config.runs));
    for (int run = 0; run < config.runs; ++run) {
        samples.push_back(timed_run_seconds(data, output, config));
    }

    // 与其他原生实现一致，报告排序后的中位样本。
    std::sort(samples.begin(), samples.end());
    const double median = samples[samples.size() / 2];
    const double total_time_samples =
        static_cast<double>(config.times) * static_cast<double>(config.steps);
    const double time_per_step = median / total_time_samples;
    const double active_cells =
        static_cast<double>(config.faces) * static_cast<double>(config.observers);
    const double throughput = active_cells * total_time_samples / median / 1.0e6;

    std::cout << std::setprecision(17)
              << "kernel_name=fwh_surface_integral\n"
              << "language=cpp\n"
              << "implementation=cpp_native\n"
              << "compiler_or_runtime=" << compiler_label() << '\n'
              << "compiler_flags=unknown\n"
              << "precision=float64\n"
              << "data_layout=row_major_surface_time_history_faces_by_time_observers_by_time_output\n"
              << "array_size=" << config.observers << 'x' << config.faces << '\n'
              << "num_steps=" << static_cast<int>(total_time_samples) << '\n'
              << "runs=" << config.runs << '\n'
              << "wall_time_seconds=" << median << '\n'
              << "time_per_step_seconds=" << time_per_step << '\n'
              << "throughput_mcells_per_second=" << throughput << '\n'
              << "checksum=" << checksum(output) << '\n';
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
