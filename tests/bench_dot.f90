program bench_dot
  use iso_c_binding, only: c_f_pointer, c_intptr_t, c_ptr
  use iso_fortran_env, only: int8, int64, real32, real64
  use gguf
  use quant
  implicit none

  integer, parameter :: DEFAULT_WARMUP = 3
  integer, parameter :: DEFAULT_ITERS = 20

  type(gguf_file_t) :: gf
  character(len=512) :: path, tensor_name, arg
  integer :: idx, warmup, iters, iter, n_cols, n_rows, n_experts
  integer :: row_bytes
  integer(int64) :: expert_bytes
  integer(int8), pointer :: expert_raw(:)
  real(real32), allocatable :: x(:), y_f32(:), y_int(:), y_asm(:)
  integer(int64) :: t0, t1, rate
  real(real64) :: us_f32, us_int, us_asm
  real(real64) :: bw_f32, bw_int, bw_asm
  real(real32) :: check_f32, check_int, check_asm, maxdiff
  integer :: i

  if (command_argument_count() < 1) then
    write(*, '(a)') 'Usage: bench_dot GGUF [tensor_name] [iters]'
    stop 2
  end if

  call get_command_argument(1, path)
  tensor_name = 'blk.1.ffn_down_exps.weight'
  if (command_argument_count() >= 2) call get_command_argument(2, tensor_name)

  iters = DEFAULT_ITERS
  if (command_argument_count() >= 3) then
    call get_command_argument(3, arg)
    read(arg, *) iters
  end if
  if (iters <= 0) error stop 'iters must be positive'
  warmup = DEFAULT_WARMUP

  gf = gguf_load(trim(path))
  if (.not. gf%valid) error stop 'cannot open/parse GGUF'

  idx = find_tensor(gf, trim(tensor_name))
  if (idx == 0) error stop 'tensor not found in GGUF shard'
  if (gf%tensors(idx)%ttype /= 2) error stop 'tensor must be Q4_0'
  if (gf%tensors(idx)%n_dims < 2) error stop 'tensor must have >= 2 dims'

  n_cols = int(gf%tensors(idx)%dims(1))
  n_rows = int(gf%tensors(idx)%dims(2))
  if (gf%tensors(idx)%n_dims >= 3) then
    n_experts = int(gf%tensors(idx)%dims(3))
  else
    n_experts = 1
  end if
  row_bytes = q4_0_row_bytes(n_cols)
  if (row_bytes < 0) error stop 'tensor row not Q4_0 aligned'
  expert_bytes = int(row_bytes, int64) * int(n_rows, int64)

  call c_f_pointer(gguf_tensor_ptr(gf, int(idx, int64)), expert_raw, [int(expert_bytes)])

  allocate(x(n_cols), y_f32(n_rows), y_int(n_rows), y_asm(n_rows))
  call fill_input(x)

  write(*, '(a)') '================================================================'
  write(*, '(a)') 'Q4_0 dot product benchmark — 3 implementations'
  write(*, '(a)') '================================================================'
  write(*, '(a,a)') 'Tensor:       ', trim(tensor_name)
  write(*, '(a,i0,a,i0,a,i0)') 'Shape:        ', n_cols, ' x ', n_rows, ' x ', n_experts
  write(*, '(a,i0,a)') 'Expert bytes: ', expert_bytes, ' (first expert slice)'
  write(*, '(a,i0,a,i0)') 'Warmup/iters: ', warmup, '/', iters
  write(*, '(a)') ''

  call system_clock(count_rate=rate)

  ! === 1. Original: Q4_0 x F32, FP32 accumulation ===
  do iter = 1, warmup
    call q4_0_matvec_f32(expert_raw, x, n_cols, n_rows, y_f32)
  end do
  check_f32 = 0.0_real32
  call system_clock(t0)
  do iter = 1, iters
    call q4_0_matvec_f32(expert_raw, x, n_cols, n_rows, y_f32)
    check_f32 = check_f32 + y_f32(1 + mod(iter - 1, n_rows))
  end do
  call system_clock(t1)
  us_f32 = real(t1 - t0, real64) / real(rate, real64) * 1.0e6_real64 / real(iters, real64)
  bw_f32 = real(expert_bytes, real64) / us_f32 / 1000.0_real64

  ! === 2. Fortran integer accumulation: Q4_0 x Q8_0 ===
  do iter = 1, warmup
    call q4_0_matvec_q8_0_int(expert_raw, x, n_cols, n_rows, y_int)
  end do
  check_int = 0.0_real32
  call system_clock(t0)
  do iter = 1, iters
    call q4_0_matvec_q8_0_int(expert_raw, x, n_cols, n_rows, y_int)
    check_int = check_int + y_int(1 + mod(iter - 1, n_rows))
  end do
  call system_clock(t1)
  us_int = real(t1 - t0, real64) / real(rate, real64) * 1.0e6_real64 / real(iters, real64)
  bw_int = real(expert_bytes, real64) / us_int / 1000.0_real64

  ! === 3. ASM vpmaddubsw: Q4_0 x Q8_0 ===
  do iter = 1, warmup
    call q4_0_matvec_q8_0_asm(expert_raw, x, n_cols, n_rows, y_asm)
  end do
  check_asm = 0.0_real32
  call system_clock(t0)
  do iter = 1, iters
    call q4_0_matvec_q8_0_asm(expert_raw, x, n_cols, n_rows, y_asm)
    check_asm = check_asm + y_asm(1 + mod(iter - 1, n_rows))
  end do
  call system_clock(t1)
  us_asm = real(t1 - t0, real64) / real(rate, real64) * 1.0e6_real64 / real(iters, real64)
  bw_asm = real(expert_bytes, real64) / us_asm / 1000.0_real64

  ! === Numerical comparison ===
  maxdiff = 0.0_real32
  do i = 1, n_rows
    maxdiff = max(maxdiff, abs(y_f32(i) - y_int(i)))
  end do

  write(*, '(a)') '--- Results ---'
  write(*, '(a)') ''
  write(*, '(a,f12.1,a,f8.3,a)') '  F32 accum (baseline):  ', us_f32, ' us    ', bw_f32, ' GB/s'
  write(*, '(a,f12.1,a,f8.3,a)') '  Int accum (Fortran):   ', us_int, ' us    ', bw_int, ' GB/s'
  write(*, '(a,f12.1,a,f8.3,a)') '  ASM vpmaddubsw:        ', us_asm, ' us    ', bw_asm, ' GB/s'
  write(*, '(a)') ''
  write(*, '(a,f6.2,a)') '  Speedup int/f32:  ', us_f32 / us_int, 'x'
  write(*, '(a,f6.2,a)') '  Speedup asm/f32:  ', us_f32 / us_asm, 'x'
  write(*, '(a,f6.2,a)') '  Speedup asm/int:  ', us_int / us_asm, 'x'
  write(*, '(a)') ''
  write(*, '(a,es12.4)') '  Max |y_f32 - y_int|: ', maxdiff
  write(*, '(a,es14.6,a,es14.6,a,es14.6)') '  Checksums: f32=', check_f32, '  int=', check_int, '  asm=', check_asm
  write(*, '(a)') ''
  write(*, '(a,f10.3,a)') '  Est. 8 experts (f32): ', us_f32 * 8.0_real64 / 1000.0_real64, ' ms'
  write(*, '(a,f10.3,a)') '  Est. 8 experts (int): ', us_int * 8.0_real64 / 1000.0_real64, ' ms'
  write(*, '(a,f10.3,a)') '  Est. 8 experts (asm): ', us_asm * 8.0_real64 / 1000.0_real64, ' ms'

  call gguf_unload(gf)

contains

  function find_tensor(gf, name) result(found_idx)
    type(gguf_file_t), intent(in) :: gf
    character(len=*), intent(in) :: name
    integer :: found_idx
    integer(int64) :: i

    found_idx = 0
    do i = 1, gf%n_tensors
      if (gf%tensors(i)%name == name) then
        found_idx = int(i)
        return
      end if
    end do
  end function

  subroutine fill_input(x)
    real(real32), intent(out) :: x(:)
    integer :: i

    do i = 1, size(x)
      x(i) = real(mod(i * 17, 257) - 128, real32) / 128.0_real32
    end do
  end subroutine

end program bench_dot
