program lbm_d2q9
    ! Fortran 原生实现同样提供 compute 和 bench 两种模式。
    ! compute 输出完整分布函数给 Python runner 验证；bench 只计核心 LBM 时间。
    use, intrinsic :: iso_fortran_env, only: int64, real64
    implicit none

    integer, parameter :: d2q9_q = 9
    real(real64), parameter :: relaxation_omega = 1.1_real64
    integer, parameter :: cx(0:8) = [0, 1, 0, -1, 0, 1, -1, -1, 1]
    integer, parameter :: cy(0:8) = [0, 0, 1, 0, -1, 1, 1, -1, -1]
    real(real64), parameter :: weights(0:8) = [ &
        4.0_real64 / 9.0_real64, &
        1.0_real64 / 9.0_real64, &
        1.0_real64 / 9.0_real64, &
        1.0_real64 / 9.0_real64, &
        1.0_real64 / 9.0_real64, &
        1.0_real64 / 36.0_real64, &
        1.0_real64 / 36.0_real64, &
        1.0_real64 / 36.0_real64, &
        1.0_real64 / 36.0_real64 &
    ]

    ! config_t 保存命令行参数；字段名与 Python runner 传入的参数保持一致。
    type :: config_t
        character(len=32) :: mode = "compute"
        integer :: nx = 128
        integer :: ny = 128
        integer :: steps = 20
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

    pure integer function flat_index(q, i, j, nx, ny) result(index)
        integer, intent(in) :: q, i, j, nx, ny

        ! q-major 分布函数映射到一维数组；返回值加 1 是为了匹配 Fortran 一基下标。
        index = q * nx * ny + j * nx + i + 1
    end function flat_index

    pure integer function wrap_neighbor(value, limit) result(wrapped)
        integer, intent(in) :: value, limit

        ! D2Q9 streaming 每次只偏移 -1/0/+1，因此一次加减即可完成周期包裹。
        if (value < 0) then
            wrapped = value + limit
        else if (value >= limit) then
            wrapped = value - limit
        else
            wrapped = value
        end if
    end function wrap_neighbor

    pure real(real64) function equilibrium_population(q, rho, ux, uy) result(value)
        integer, intent(in) :: q
        real(real64), intent(in) :: rho, ux, uy
        real(real64) :: cu, u2

        cu = real(cx(q), real64) * ux + real(cy(q), real64) * uy
        u2 = ux * ux + uy * uy
        value = weights(q) * rho * (1.0_real64 + 3.0_real64 * cu &
            + 4.5_real64 * cu * cu - 1.5_real64 * u2)
    end function equilibrium_population

    subroutine deterministic_macros(i, j, nx, ny, rho, ux, uy)
        integer, intent(in) :: i, j, nx, ny
        real(real64), intent(out) :: rho, ux, uy
        real(real64) :: x, y

        ! 输入宏观量公式必须与 Python/C++/Rust 完全一致，验证才能只比较 kernel 差异。
        x = (real(i, real64) + 0.5_real64) / real(nx, real64)
        y = (real(j, real64) + 0.5_real64) / real(ny, real64)
        rho = 1.0_real64 + 0.02_real64 * (x - y) &
            + 0.001_real64 * real(mod(3 * i + 5 * j, 17) - 8, real64)
        ux = 0.04_real64 * (x - 0.5_real64) &
            + 0.002_real64 * real(mod(i + 2 * j, 13) - 6, real64)
        uy = -0.03_real64 * (y - 0.5_real64) &
            + 0.002_real64 * real(mod(2 * i + j, 11) - 5, real64)
    end subroutine deterministic_macros

    real(real64) function deterministic_distribution(q, i, j, nx, ny) result(value)
        integer, intent(in) :: q, i, j, nx, ny
        real(real64) :: rho, ux, uy, perturbation

        call deterministic_macros(i, j, nx, ny, rho, ux, uy)
        perturbation = 1.0e-4_real64 * weights(q) * rho &
            * real(mod((q + 1) * (i + 1) + (q + 3) * (j + 2), 7) - 3, real64)
        value = equilibrium_population(q, rho, ux, uy) + perturbation
    end function deterministic_distribution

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
            case ("--nx")
                call read_next(argc, index, arg, value)
                read (value, *) config%nx
            case ("--ny")
                call read_next(argc, index, arg, value)
                read (value, *) config%ny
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

        ! 周期 streaming 至少需要每个方向两个节点，避免周期邻居退化成自己。
        if (config%nx < 2 .or. config%ny < 2) then
            write (*, *) "error: nx and ny must both be at least 2"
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

    subroutine generate_input(distribution, nx, ny)
        real(real64), intent(out) :: distribution(:)
        integer, intent(in) :: nx, ny
        integer :: q, i, j

        ! 存储顺序按 q-major 的 flat_index 写入，便于与其他语言逐点对齐。
        do q = 0, d2q9_q - 1
            do j = 0, ny - 1
                do i = 0, nx - 1
                    distribution(flat_index(q, i, j, nx, ny)) = &
                        deterministic_distribution(q, i, j, nx, ny)
                end do
            end do
        end do
    end subroutine generate_input

    subroutine collide_and_stream(source, post_collision, target, nx, ny)
        real(real64), intent(in) :: source(:)
        real(real64), intent(inout) :: post_collision(:), target(:)
        integer, intent(in) :: nx, ny
        real(real64) :: f0, f1, f2, f3, f4, f5, f6, f7, f8
        real(real64) :: rho, inv_rho, ux, uy, feq
        integer :: q, i, j, source_i, source_j

        ! collision 阶段先计算每个节点的 rho/ux/uy，再写出 post-collision 分布函数。
        do j = 0, ny - 1
            do i = 0, nx - 1
                f0 = source(flat_index(0, i, j, nx, ny))
                f1 = source(flat_index(1, i, j, nx, ny))
                f2 = source(flat_index(2, i, j, nx, ny))
                f3 = source(flat_index(3, i, j, nx, ny))
                f4 = source(flat_index(4, i, j, nx, ny))
                f5 = source(flat_index(5, i, j, nx, ny))
                f6 = source(flat_index(6, i, j, nx, ny))
                f7 = source(flat_index(7, i, j, nx, ny))
                f8 = source(flat_index(8, i, j, nx, ny))
                rho = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8
                inv_rho = 1.0_real64 / rho
                ux = (f1 + f5 + f8 - f3 - f6 - f7) * inv_rho
                uy = (f2 + f5 + f6 - f4 - f7 - f8) * inv_rho

                do q = 0, d2q9_q - 1
                    feq = equilibrium_population(q, rho, ux, uy)
                    post_collision(flat_index(q, i, j, nx, ny)) = &
                        source(flat_index(q, i, j, nx, ny)) &
                        - relaxation_omega * (source(flat_index(q, i, j, nx, ny)) - feq)
                end do
            end do
        end do

        ! pull streaming：目标节点从反方向的周期邻居拉取上一阶段 post_collision。
        do q = 0, d2q9_q - 1
            do j = 0, ny - 1
                source_j = wrap_neighbor(j - cy(q), ny)
                do i = 0, nx - 1
                    source_i = wrap_neighbor(i - cx(q), nx)
                    target(flat_index(q, i, j, nx, ny)) = &
                        post_collision(flat_index(q, source_i, source_j, nx, ny))
                end do
            end do
        end do
    end subroutine collide_and_stream

    logical function run_kernel(current, post_collision, next_state, nx, ny, steps) &
        result(final_in_current)
        real(real64), intent(inout) :: current(:), post_collision(:), next_state(:)
        integer, intent(in) :: nx, ny, steps
        logical :: active_is_current
        integer :: step

        active_is_current = .true.
        do step = 1, steps
            ! 双缓冲交换避免把整场复制混入核心 kernel 计时边界。
            if (active_is_current) then
                call collide_and_stream(current, post_collision, next_state, nx, ny)
            else
                call collide_and_stream(next_state, post_collision, current, nx, ny)
            end if
            active_is_current = .not. active_is_current
        end do
        final_in_current = active_is_current
    end function run_kernel

    real(real64) function checksum(values) result(total)
        real(real64), intent(in) :: values(:)

        total = sum(values)
    end function checksum

    subroutine write_distribution(values, config)
        real(real64), intent(in) :: values(:)
        type(config_t), intent(in) :: config
        integer :: unit, index

        if (len_trim(config%output) == 0) then
            write (*, *) "error: --output is required in compute mode"
            stop 2
        end if
        open (newunit=unit, file=trim(config%output), status="replace", action="write")
        write (unit, "(I0,1X,I0,1X,I0)") d2q9_q, config%ny, config%nx
        ! Python runner 会按同样的一维顺序读回，再 reshape 成 (9, ny, nx)。
        do index = 1, size(values)
            write (unit, "(ES26.17E3)") values(index)
        end do
        close (unit)
    end subroutine write_distribution

    subroutine run_compute(config)
        type(config_t), intent(in) :: config
        real(real64), allocatable :: current(:), post_collision(:), next_state(:)
        logical :: final_in_current

        ! compute 模式只生成最终分布函数，用于统一验证，不记录 timing。
        allocate (current(d2q9_q * config%nx * config%ny))
        allocate (post_collision(d2q9_q * config%nx * config%ny))
        allocate (next_state(d2q9_q * config%nx * config%ny))
        call generate_input(current, config%nx, config%ny)
        post_collision = 0.0_real64
        next_state = 0.0_real64
        final_in_current = run_kernel( &
            current, post_collision, next_state, config%nx, config%ny, config%steps &
        )
        if (final_in_current) then
            call write_distribution(current, config)
        else
            call write_distribution(next_state, config)
        end if
    end subroutine run_compute

    real(real64) function timed_run_seconds( &
        base_input, current, post_collision, next_state, config, checksum_value &
    ) result(elapsed)
        real(real64), intent(in) :: base_input(:)
        real(real64), intent(inout) :: current(:), post_collision(:), next_state(:)
        type(config_t), intent(in) :: config
        real(real64), intent(out) :: checksum_value
        integer(int64) :: start_count, stop_count, rate
        logical :: final_in_current

        ! 每个样本都从同一份初始分布开始，避免上一次 streaming 状态泄漏到下一次。
        current = base_input
        call system_clock(start_count, rate)
        final_in_current = run_kernel( &
            current, post_collision, next_state, config%nx, config%ny, config%steps &
        )
        call system_clock(stop_count, rate)
        elapsed = real(stop_count - start_count, real64) / real(rate, real64)
        if (final_in_current) then
            checksum_value = checksum(current)
        else
            checksum_value = checksum(next_state)
        end if
    end function timed_run_seconds

    subroutine run_bench(config)
        type(config_t), intent(in) :: config
        real(real64), allocatable :: base_input(:), current(:), post_collision(:), next_state(:)
        real(real64), allocatable :: samples(:)
        real(real64) :: median, time_per_step, throughput, checksum_value
        real(real64) :: active_cells
        integer :: run

        ! 输入生成和数组分配在计时区间外完成，只让 system_clock 包住核心 LBM。
        allocate (base_input(d2q9_q * config%nx * config%ny))
        allocate (current(d2q9_q * config%nx * config%ny))
        allocate (post_collision(d2q9_q * config%nx * config%ny))
        allocate (next_state(d2q9_q * config%nx * config%ny))
        allocate (samples(config%runs))
        call generate_input(base_input, config%nx, config%ny)
        post_collision = 0.0_real64
        next_state = 0.0_real64
        checksum_value = 0.0_real64

        do run = 1, config%warmups
            call ignore_elapsed(timed_run_seconds( &
                base_input, current, post_collision, next_state, config, checksum_value &
            ))
        end do
        do run = 1, config%runs
            samples(run) = timed_run_seconds( &
                base_input, current, post_collision, next_state, config, checksum_value &
            )
        end do
        call sort_samples(samples)

        ! 与其他原生实现一致，报告排序后的中位样本；throughput 即 MLUPS。
        median = samples((config%runs + 1) / 2)
        time_per_step = median / real(config%steps, real64)
        active_cells = real(config%nx * config%ny, real64)
        throughput = active_cells * real(config%steps, real64) / median / 1.0e6_real64

        write (*, "(A)") "kernel_name=lbm_d2q9"
        write (*, "(A)") "language=fortran"
        write (*, "(A)") "implementation=fortran_native"
        write (*, "(A)") "compiler_or_runtime=fortran"
        write (*, "(A)") "compiler_flags=unknown"
        write (*, "(A)") "precision=float64"
        write (*, "(A)") "data_layout=q_major_3d_shape_9_ny_nx_periodic_pull_streaming"
        write (*, "(A,I0,A,I0)") "array_size=", config%ny, "x", config%nx
        write (*, "(A,I0)") "num_steps=", config%steps
        write (*, "(A,I0)") "runs=", config%runs
        write (*, "(A,ES26.17E3)") "wall_time_seconds=", median
        write (*, "(A,ES26.17E3)") "time_per_step_seconds=", time_per_step
        write (*, "(A,ES26.17E3)") "throughput_mcells_per_second=", throughput
        write (*, "(A,ES26.17E3)") "checksum=", checksum_value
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

end program lbm_d2q9
