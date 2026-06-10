program laplacian2d
    ! Fortran 原生实现同样提供 compute 和 bench 两种模式。
    ! compute 输出完整数组给 Python runner 验证；bench 只计核心 kernel 时间。
    use, intrinsic :: iso_fortran_env, only: int64, real64
    implicit none

    ! config_t 保存命令行参数；字段名与 Python runner 传入的参数保持一致。
    type :: config_t
        character(len=32) :: mode = "compute"
        integer :: nx = 512
        integer :: ny = 512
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

    pure integer function flat_index(i, j, nx) result(index)
        integer, intent(in) :: i, j, nx

        ! 数学坐标仍按零基 i/j 理解；返回值加 1 是为了匹配 Fortran 一基数组下标。
        index = j * nx + i + 1
    end function flat_index

    pure real(real64) function deterministic_value(i, j, nx, ny) result(value)
        integer, intent(in) :: i, j, nx, ny
        real(real64) :: x, y

        ! 输入公式必须与 Python/C++/Rust 完全一致，验证才能只比较 kernel 差异。
        x = real(i, real64) / real(nx - 1, real64)
        y = real(j, real64) / real(ny - 1, real64)
        value = 1.0_real64 + 0.25_real64 * x - 0.5_real64 * y &
            + 0.125_real64 * x * y &
            + 0.01_real64 * real(mod(i, 17) - 8, real64) &
            - 0.02_real64 * real(mod(j, 19) - 9, real64)
    end function deterministic_value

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

        ! 5 点 stencil 至少需要一圈边界和一个内部点。
        if (config%nx < 3 .or. config%ny < 3) then
            write (*, *) "error: nx and ny must both be at least 3"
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

    subroutine generate_input(field, nx, ny)
        real(real64), intent(out) :: field(:)
        integer, intent(in) :: nx, ny
        integer :: i, j

        ! 存储顺序按 row-major 的 flat_index 写入，便于与其他语言逐点对齐。
        do j = 0, ny - 1
            do i = 0, nx - 1
                field(flat_index(i, j, nx)) = deterministic_value(i, j, nx, ny)
            end do
        end do
    end subroutine generate_input

    subroutine run_kernel(current, scratch, nx, ny, steps)
        real(real64), pointer, intent(inout) :: current(:), scratch(:)
        integer, intent(in) :: nx, ny, steps
        real(real64), pointer :: temp(:)
        integer :: i, j, step, center

        ! current 是本步输入，scratch 是本步输出；每步结束交换指针实现双缓冲。
        do step = 1, steps
            ! 每一步显式清零输出网格，使边界点固定为 0.0。
            scratch = 0.0_real64
            ! 只更新内部点，边界不写入。
            do j = 1, ny - 2
                do i = 1, nx - 2
                    center = flat_index(i, j, nx)
                    scratch(center) = current(flat_index(i - 1, j, nx)) &
                        + current(flat_index(i + 1, j, nx)) &
                        + current(flat_index(i, j - 1, nx)) &
                        + current(flat_index(i, j + 1, nx)) &
                        - 4.0_real64 * current(center)
                end do
            end do
            ! 交换两个指针，避免本步新值污染同一步后续 stencil 读取。
            temp => current
            current => scratch
            scratch => temp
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
        write (unit, "(I0,1X,I0)") config%ny, config%nx
        ! Python runner 会按同样的一维顺序读回，再 reshape 成 (ny, nx)。
        do index = 1, size(values)
            write (unit, "(ES26.17E3)") values(index)
        end do
        close (unit)
    end subroutine write_field

    subroutine run_compute(config)
        type(config_t), intent(in) :: config
        real(real64), allocatable, target :: storage(:), work(:)
        real(real64), pointer :: current(:), scratch(:)

        ! compute 模式只生成最终场，用于统一验证，不记录 timing。
        allocate (storage(config%nx * config%ny))
        allocate (work(config%nx * config%ny))
        call generate_input(storage, config%nx, config%ny)
        work = 0.0_real64
        current => storage
        scratch => work
        call run_kernel(current, scratch, config%nx, config%ny, config%steps)
        call write_field(current, config)
    end subroutine run_compute

    real(real64) function timed_run_seconds(base_input, storage, work, config) result(elapsed)
        real(real64), intent(in) :: base_input(:)
        real(real64), allocatable, target, intent(inout) :: storage(:), work(:)
        type(config_t), intent(in) :: config
        real(real64), pointer :: current(:), scratch(:)
        integer(int64) :: start_count, stop_count, rate

        ! 每个计时样本都从同一份输入重置，避免多次运行之间相互污染。
        storage = base_input
        current => storage
        scratch => work
        call system_clock(start_count, rate)
        call run_kernel(current, scratch, config%nx, config%ny, config%steps)
        call system_clock(stop_count, rate)
        elapsed = real(stop_count - start_count, real64) / real(rate, real64)
    end function timed_run_seconds

    subroutine run_bench(config)
        type(config_t), intent(in) :: config
        real(real64), allocatable :: base_input(:)
        real(real64), allocatable, target :: storage(:), work(:)
        real(real64), allocatable :: samples(:)
        real(real64) :: median, time_per_step, throughput
        real(real64) :: active_cells
        integer :: run

        ! 输入生成和数组分配在计时区间外完成，只让 system_clock 包住核心 kernel。
        allocate (base_input(config%nx * config%ny))
        allocate (storage(config%nx * config%ny))
        allocate (work(config%nx * config%ny))
        allocate (samples(config%runs))
        call generate_input(base_input, config%nx, config%ny)
        work = 0.0_real64

        do run = 1, config%warmups
            call ignore_elapsed(timed_run_seconds(base_input, storage, work, config))
        end do
        do run = 1, config%runs
            samples(run) = timed_run_seconds(base_input, storage, work, config)
        end do
        call sort_samples(samples)

        ! 与 Python runner 一致，报告 repeated runs 的中位数。
        median = samples((config%runs + 1) / 2)
        time_per_step = median / real(config%steps, real64)
        active_cells = real((config%nx - 2) * (config%ny - 2), real64)
        throughput = active_cells * real(config%steps, real64) / median / 1.0e6_real64

        write (*, "(A)") "kernel_name=laplacian2d"
        write (*, "(A)") "language=fortran"
        write (*, "(A)") "implementation=fortran_native"
        write (*, "(A)") "compiler_or_runtime=fortran"
        write (*, "(A)") "compiler_flags=unknown"
        write (*, "(A)") "precision=float64"
        write (*, "(A)") "data_layout=row_major_2d_shape_ny_nx"
        write (*, "(A,I0,A,I0)") "array_size=", config%ny, "x", config%nx
        write (*, "(A,I0)") "num_steps=", config%steps
        write (*, "(A,I0)") "runs=", config%runs
        write (*, "(A,ES26.17E3)") "wall_time_seconds=", median
        write (*, "(A,ES26.17E3)") "time_per_step_seconds=", time_per_step
        write (*, "(A,ES26.17E3)") "throughput_mcells_per_second=", throughput
        write (*, "(A,ES26.17E3)") "checksum=", checksum(storage)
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

end program laplacian2d
