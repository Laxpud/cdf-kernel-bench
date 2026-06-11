program fwh_surface_integral
    ! Fortran 原生实现同样提供 compute 和 bench 两种模式。
    ! compute 输出完整 observer-time 信号给 Python runner 验证；bench 只计核心积分时间。
    use, intrinsic :: iso_fortran_env, only: int64, real64
    implicit none

    integer, parameter :: default_faces = 512
    integer, parameter :: default_observers = 8
    integer, parameter :: default_times = 128
    integer, parameter :: default_steps = 3
    integer, parameter :: source_time_padding = 128
    real(real64), parameter :: source_dt = 2.0e-4_real64
    real(real64), parameter :: sound_speed = 340.0_real64
    real(real64), parameter :: pi = 4.0_real64 * atan(1.0_real64)
    real(real64), parameter :: four_pi = 4.0_real64 * pi

    ! config_t 保存命令行参数；字段名与 Python runner 传入的参数保持一致。
    type :: config_t
        character(len=32) :: mode = "compute"
        integer :: faces = default_faces
        integer :: observers = default_observers
        integer :: times = default_times
        integer :: steps = default_steps
        integer :: warmups = 1
        integer :: runs = 5
        character(len=512) :: output = ""
    end type config_t

    type(config_t) :: config

    call parse_args(config)
    call validate_config(config)

    select case (trim(config%mode))
    case ("compute")
        call run_compute(config)
    case ("bench")
        call run_bench(config)
    case default
        write (*, *) "error: unknown mode: ", trim(config%mode)
        stop 2
    end select

contains

    pure integer function vector3_index(entity_index, component) result(index)
        integer, intent(in) :: entity_index, component

        ! 三维向量按 entity-major 存储；返回值加 1 是为了匹配 Fortran 一基下标。
        index = entity_index * 3 + component + 1
    end function vector3_index

    pure integer function signal_index(face_index, time_index, source_times) result(index)
        integer, intent(in) :: face_index, time_index, source_times

        ! 源项历史采用 row-major (face, source_time)，单个 face 的时间序列连续。
        index = face_index * source_times + time_index + 1
    end function signal_index

    pure integer function output_index(observer_index, time_index, times) result(index)
        integer, intent(in) :: observer_index, time_index, times

        ! 输出采用 row-major (observer, observer_time)，单个 observer 的信号连续。
        index = observer_index * times + time_index + 1
    end function output_index

    pure real(real64) function source_value(face_index, time_value) result(value)
        integer, intent(in) :: face_index
        real(real64), intent(in) :: time_value
        real(real64) :: phase, frequency, amplitude

        ! 合成源项公式必须与 Python/C++/Rust 完全一致，验证才能比较 kernel 差异。
        phase = 0.17_real64 * real(mod(face_index, 19), real64)
        frequency = 85.0_real64 + 3.0_real64 * real(mod(face_index, 11), real64)
        amplitude = 1.0_real64 + 0.05_real64 * real(mod(face_index, 7) - 3, real64)
        value = amplitude * ( &
            sin(2.0_real64 * pi * frequency * time_value + phase) &
            + 0.25_real64 * cos(pi * frequency * time_value + 0.5_real64 * phase) &
        )
    end function source_value

    subroutine normalize3(x, y, z, nx_value, ny_value, nz_value)
        real(real64), intent(in) :: x, y, z
        real(real64), intent(out) :: nx_value, ny_value, nz_value
        real(real64) :: length

        length = sqrt(x * x + y * y + z * z)
        if (length == 0.0_real64) then
            write (*, *) "error: cannot normalize a zero vector"
            stop 2
        end if
        nx_value = x / length
        ny_value = y / length
        nz_value = z / length
    end subroutine normalize3

    subroutine parse_args(config)
        type(config_t), intent(inout) :: config
        integer :: argc, index
        character(len=512) :: arg, value

        ! 手写轻量级参数解析，避免为了一个小 kernel 引入额外依赖。
        argc = command_argument_count()
        index = 1
        do while (index <= argc)
            call get_command_argument(index, arg)
            select case (trim(arg))
            case ("--mode")
                call read_next(argc, index, arg, value)
                config%mode = trim(value)
            case ("--faces")
                call read_next(argc, index, arg, value)
                read (value, *) config%faces
            case ("--observers")
                call read_next(argc, index, arg, value)
                read (value, *) config%observers
            case ("--times")
                call read_next(argc, index, arg, value)
                read (value, *) config%times
            case ("--steps")
                call read_next(argc, index, arg, value)
                read (value, *) config%steps
            case ("--warmups")
                call read_next(argc, index, arg, value)
                read (value, *) config%warmups
            case ("--runs")
                call read_next(argc, index, arg, value)
                read (value, *) config%runs
            case ("--output")
                call read_next(argc, index, arg, value)
                config%output = trim(value)
            case default
                write (*, *) "error: unknown argument: ", trim(arg)
                stop 2
            end select
            index = index + 1
        end do
    end subroutine parse_args

    subroutine read_next(argc, index, name, value)
        integer, intent(in) :: argc
        integer, intent(inout) :: index
        character(len=*), intent(in) :: name
        character(len=*), intent(out) :: value

        if (index + 1 > argc) then
            write (*, *) "error: missing value after ", trim(name)
            stop 2
        end if
        index = index + 1
        call get_command_argument(index, value)
    end subroutine read_next

    subroutine validate_config(config)
        type(config_t), intent(in) :: config

        ! 至少一个 face 和 observer 才能构成 surface-to-observer 积分。
        if (config%faces < 1) then
            write (*, *) "error: faces must be at least 1"
            stop 2
        end if
        if (config%observers < 1) then
            write (*, *) "error: observers must be at least 1"
            stop 2
        end if
        if (config%times < 1) then
            write (*, *) "error: times must be at least 1"
            stop 2
        end if
        if (config%steps < 1) then
            write (*, *) "error: steps must be at least 1"
            stop 2
        end if
        if (config%warmups < 0) then
            write (*, *) "error: warmups must be non-negative"
            stop 2
        end if
        if (config%runs < 1) then
            write (*, *) "error: runs must be at least 1"
            stop 2
        end if
    end subroutine validate_config

    subroutine generate_input( &
        config, centers, normals, areas, signal_history, observers_xyz, &
        observer_times, source_times &
    )
        type(config_t), intent(in) :: config
        real(real64), allocatable, intent(out) :: centers(:), normals(:), areas(:)
        real(real64), allocatable, intent(out) :: signal_history(:)
        real(real64), allocatable, intent(out) :: observers_xyz(:), observer_times(:)
        integer, intent(out) :: source_times
        real(real64) :: angle, z_fraction, z, radius
        real(real64) :: normal_x, normal_y, normal_z
        real(real64) :: dx, dy, dz, max_delay, observer_start
        integer :: face_index, observer_index, time_index

        source_times = config%times + source_time_padding
        allocate (centers(3 * config%faces))
        allocate (normals(3 * config%faces))
        allocate (areas(config%faces))
        allocate (signal_history(config%faces * source_times))
        allocate (observers_xyz(3 * config%observers))
        allocate (observer_times(config%times))

        ! surface face 分布在轻微起伏的椭圆柱面上，与 Python reference 的公式一致。
        do face_index = 0, config%faces - 1
            angle = 2.0_real64 * pi * (real(face_index, real64) + 0.5_real64) &
                / real(config%faces, real64)
            z_fraction = (real(mod(17 * face_index, config%faces), real64) + 0.5_real64) &
                / real(config%faces, real64)
            z = -0.45_real64 + 0.90_real64 * z_fraction
            radius = 1.0_real64 + 0.08_real64 * cos(3.0_real64 * angle)
            centers(vector3_index(face_index, 0)) = radius * cos(angle)
            centers(vector3_index(face_index, 1)) = 0.75_real64 * radius * sin(angle)
            centers(vector3_index(face_index, 2)) = z
            call normalize3( &
                cos(angle), sin(angle), 0.20_real64 * sin(z), &
                normal_x, normal_y, normal_z &
            )
            normals(vector3_index(face_index, 0)) = normal_x
            normals(vector3_index(face_index, 1)) = normal_y
            normals(vector3_index(face_index, 2)) = normal_z
            areas(face_index + 1) = four_pi / real(config%faces, real64) &
                * (1.0_real64 + 0.02_real64 * real(mod(face_index, 5) - 2, real64))
        end do

        ! observer 放在远场圆周上，z 方向轻微错开以覆盖多个 retarded-time 插值位置。
        do observer_index = 0, config%observers - 1
            angle = 2.0_real64 * pi * real(observer_index, real64) &
                / real(config%observers, real64)
            observers_xyz(vector3_index(observer_index, 0)) = 6.0_real64 * cos(angle)
            observers_xyz(vector3_index(observer_index, 1)) = 6.0_real64 * sin(angle)
            observers_xyz(vector3_index(observer_index, 2)) = &
                0.35_real64 * real(mod(observer_index, 3) - 1, real64)
        end do

        max_delay = 0.0_real64
        do observer_index = 0, config%observers - 1
            do face_index = 0, config%faces - 1
                dx = observers_xyz(vector3_index(observer_index, 0)) &
                    - centers(vector3_index(face_index, 0))
                dy = observers_xyz(vector3_index(observer_index, 1)) &
                    - centers(vector3_index(face_index, 1))
                dz = observers_xyz(vector3_index(observer_index, 2)) &
                    - centers(vector3_index(face_index, 2))
                max_delay = max(max_delay, sqrt(dx * dx + dy * dy + dz * dz) / sound_speed)
            end do
        end do
        observer_start = max_delay + 2.0_real64 * source_dt
        do time_index = 0, config%times - 1
            observer_times(time_index + 1) = observer_start + source_dt * real(time_index, real64)
        end do

        ! 合成源项时间历程按 face-major 写入；插值时固定 face 后访问相邻时间样本。
        do face_index = 0, config%faces - 1
            do time_index = 0, source_times - 1
                signal_history(signal_index(face_index, time_index, source_times)) = &
                    source_value(face_index, real(time_index, real64) * source_dt)
            end do
        end do
    end subroutine generate_input

    pure real(real64) function interpolate_sample( &
        signal_history, face_index, retarded_time, source_times &
    ) result(value)
        real(real64), intent(in) :: signal_history(:), retarded_time
        integer, intent(in) :: face_index, source_times
        integer :: lower
        real(real64) :: scaled, fraction, left_value, right_value

        scaled = retarded_time / source_dt
        lower = floor(scaled)
        if (lower < 0 .or. lower >= source_times - 1) then
            value = 0.0_real64
            return
        end if
        fraction = scaled - real(lower, real64)
        left_value = signal_history(signal_index(face_index, lower, source_times))
        right_value = signal_history(signal_index(face_index, lower + 1, source_times))
        value = (1.0_real64 - fraction) * left_value + fraction * right_value
    end function interpolate_sample

    subroutine run_kernel( &
        centers, normals, areas, signal_history, observers_xyz, observer_times, &
        output, config, source_times &
    )
        real(real64), intent(in) :: centers(:), normals(:), areas(:), signal_history(:)
        real(real64), intent(in) :: observers_xyz(:), observer_times(:)
        real(real64), intent(inout) :: output(:)
        type(config_t), intent(in) :: config
        integer, intent(in) :: source_times
        real(real64) :: ox, oy, oz, dx, dy, dz, radius, directivity
        real(real64) :: retarded_time, sampled_source, accumulator
        integer :: step, observer_index, time_index, face_index

        do step = 1, config%steps
            ! steps 只重复同一段积分以扩大计时量，不推进源项或 observer 时间。
            do observer_index = 0, config%observers - 1
                ox = observers_xyz(vector3_index(observer_index, 0))
                oy = observers_xyz(vector3_index(observer_index, 1))
                oz = observers_xyz(vector3_index(observer_index, 2))
                do time_index = 0, config%times - 1
                    accumulator = 0.0_real64
                    do face_index = 0, config%faces - 1
                        dx = ox - centers(vector3_index(face_index, 0))
                        dy = oy - centers(vector3_index(face_index, 1))
                        dz = oz - centers(vector3_index(face_index, 2))
                        radius = sqrt(dx * dx + dy * dy + dz * dz)
                        directivity = ( &
                            normals(vector3_index(face_index, 0)) * dx &
                            + normals(vector3_index(face_index, 1)) * dy &
                            + normals(vector3_index(face_index, 2)) * dz &
                        ) / radius
                        retarded_time = observer_times(time_index + 1) - radius / sound_speed
                        sampled_source = interpolate_sample( &
                            signal_history, face_index, retarded_time, source_times &
                        )
                        accumulator = accumulator + areas(face_index + 1) &
                            * directivity * sampled_source / (four_pi * radius)
                    end do
                    output(output_index(observer_index, time_index, config%times)) = accumulator
                end do
            end do
        end do
    end subroutine run_kernel

    real(real64) function checksum(values) result(total)
        real(real64), intent(in) :: values(:)

        total = sum(values)
    end function checksum

    subroutine write_field(values, config)
        real(real64), intent(in) :: values(:)
        type(config_t), intent(in) :: config
        integer :: unit, index

        if (len_trim(config%output) == 0) then
            write (*, *) "error: --output is required in compute mode"
            stop 2
        end if
        open (newunit=unit, file=trim(config%output), status="replace", action="write")
        write (unit, "(I0,1X,I0)") config%observers, config%times
        ! Python runner 会按 observer-major row-major 顺序读回，再 reshape 成 (observers, times)。
        do index = 1, size(values)
            write (unit, "(ES26.17E3)") values(index)
        end do
        close (unit)
    end subroutine write_field

    subroutine run_compute(config)
        type(config_t), intent(in) :: config
        real(real64), allocatable :: centers(:), normals(:), areas(:), signal_history(:)
        real(real64), allocatable :: observers_xyz(:), observer_times(:), output(:)
        integer :: source_times

        ! compute 模式只生成 observer-time 信号，用于统一验证，不记录 timing。
        call generate_input( &
            config, centers, normals, areas, signal_history, observers_xyz, &
            observer_times, source_times &
        )
        allocate (output(config%observers * config%times))
        output = 0.0_real64
        call run_kernel( &
            centers, normals, areas, signal_history, observers_xyz, observer_times, &
            output, config, source_times &
        )
        call write_field(output, config)
    end subroutine run_compute

    real(real64) function timed_run_seconds( &
        centers, normals, areas, signal_history, observers_xyz, observer_times, &
        output, config, source_times &
    ) result(elapsed)
        real(real64), intent(in) :: centers(:), normals(:), areas(:), signal_history(:)
        real(real64), intent(in) :: observers_xyz(:), observer_times(:)
        real(real64), intent(inout) :: output(:)
        type(config_t), intent(in) :: config
        integer, intent(in) :: source_times
        integer(int64) :: start_count, stop_count, rate

        call system_clock(start_count, rate)
        call run_kernel( &
            centers, normals, areas, signal_history, observers_xyz, observer_times, &
            output, config, source_times &
        )
        call system_clock(stop_count, rate)
        elapsed = real(stop_count - start_count, real64) / real(rate, real64)
    end function timed_run_seconds

    subroutine run_bench(config)
        type(config_t), intent(in) :: config
        real(real64), allocatable :: centers(:), normals(:), areas(:), signal_history(:)
        real(real64), allocatable :: observers_xyz(:), observer_times(:), output(:)
        real(real64), allocatable :: samples(:)
        real(real64) :: median, time_per_step, throughput, total_time_samples
        real(real64) :: active_cells
        integer :: source_times, run

        ! 输入生成和数组分配在计时区间外完成，只让 system_clock 包住核心积分。
        call generate_input( &
            config, centers, normals, areas, signal_history, observers_xyz, &
            observer_times, source_times &
        )
        allocate (output(config%observers * config%times))
        allocate (samples(config%runs))
        output = 0.0_real64

        do run = 1, config%warmups
            call ignore_elapsed(timed_run_seconds( &
                centers, normals, areas, signal_history, observers_xyz, observer_times, &
                output, config, source_times &
            ))
        end do
        do run = 1, config%runs
            samples(run) = timed_run_seconds( &
                centers, normals, areas, signal_history, observers_xyz, observer_times, &
                output, config, source_times &
            )
        end do
        call sort_samples(samples)

        ! 与其他原生实现一致，报告排序后的中位样本。
        median = samples((config%runs + 1) / 2)
        total_time_samples = real(config%times * config%steps, real64)
        time_per_step = median / total_time_samples
        active_cells = real(config%faces * config%observers, real64)
        throughput = active_cells * total_time_samples / median / 1.0e6_real64

        write (*, "(A)") "kernel_name=fwh_surface_integral"
        write (*, "(A)") "language=fortran"
        write (*, "(A)") "implementation=fortran_native"
        write (*, "(A)") "compiler_or_runtime=fortran"
        write (*, "(A)") "compiler_flags=unknown"
        write (*, "(A)") "precision=float64"
        write (*, "(A)") &
            "data_layout=row_major_surface_time_history_faces_by_time_" // &
            "observers_by_time_output"
        write (*, "(A,I0,A,I0)") "array_size=", config%observers, "x", config%faces
        write (*, "(A,I0)") "num_steps=", config%times * config%steps
        write (*, "(A,I0)") "runs=", config%runs
        write (*, "(A,ES26.17E3)") "wall_time_seconds=", median
        write (*, "(A,ES26.17E3)") "time_per_step_seconds=", time_per_step
        write (*, "(A,ES26.17E3)") "throughput_mcells_per_second=", throughput
        write (*, "(A,ES26.17E3)") "checksum=", checksum(output)
    end subroutine run_bench

    subroutine ignore_elapsed(value)
        real(real64), intent(in) :: value
    end subroutine ignore_elapsed

    subroutine sort_samples(values)
        real(real64), intent(inout) :: values(:)
        real(real64) :: temp
        integer :: i, j

        ! runs 很小，简单排序足够清晰；这里不引入额外排序依赖。
        do i = 1, size(values) - 1
            do j = i + 1, size(values)
                if (values(j) < values(i)) then
                    temp = values(i)
                    values(i) = values(j)
                    values(j) = temp
                end if
            end do
        end do
    end subroutine sort_samples

end program fwh_surface_integral
