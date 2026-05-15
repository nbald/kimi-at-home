program bench_q4_0
  use iso_c_binding, only: c_f_pointer, c_intptr_t, c_ptr
  use iso_fortran_env, only: int8, int64, real32, real64
  use gguf
  use quant
  implicit none

  integer, parameter :: DEFAULT_WARMUP = 3
  integer, parameter :: DEFAULT_ITERS = 20

  type(gguf_file_t) :: gf
  character(len=512) :: path, tensor_name, arg
  integer :: idx, warmup, iters, iter, n_cols, n_rows, n_experts, row_bytes
  integer(int64) :: expert_bytes
  integer(int8), pointer :: expert_raw(:)
  real(real32), allocatable :: x(:), y(:)
  integer(int64) :: t0, t1, rate
  real(real64) :: elapsed_s, avg_us, row_us, bytes_gbs, gflops
  real(real32) :: checksum

  if (command_argument_count() < 1) then
    write(*, '(a)') 'Usage: bench_q4_0 GGUF [tensor_name] [iters]'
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
  if (gf%tensors(idx)%ttype /= 2) error stop 'benchmark tensor must be Q4_0'
  if (gf%tensors(idx)%n_dims < 2) error stop 'benchmark tensor must have at least 2 dimensions'
  if (gf%tensors(idx)%dims(1) > huge(n_cols) .or. gf%tensors(idx)%dims(2) > huge(n_rows)) &
    error stop 'tensor dimensions too large for benchmark'

  n_cols = int(gf%tensors(idx)%dims(1))
  n_rows = int(gf%tensors(idx)%dims(2))
  if (gf%tensors(idx)%n_dims >= 3) then
    if (gf%tensors(idx)%dims(3) > huge(n_experts)) error stop 'expert count too large for benchmark'
    n_experts = int(gf%tensors(idx)%dims(3))
  else
    n_experts = 1
  end if
  row_bytes = q4_0_row_bytes(n_cols)
  if (row_bytes < 0) error stop 'tensor row is not Q4_0 block aligned'
  expert_bytes = int(row_bytes, int64) * int(n_rows, int64)
  if (expert_bytes > huge(1)) error stop 'single expert byte span too large for benchmark'

  call c_f_pointer(gguf_tensor_ptr(gf, int(idx, int64)), expert_raw, [int(expert_bytes)])

  allocate(x(n_cols), y(n_rows))
  call fill_input(x)

  do iter = 1, warmup
    call q4_0_matvec_f32(expert_raw, x, n_cols, n_rows, y)
  end do

  call system_clock(count_rate=rate)
  checksum = 0.0_real32
  call system_clock(t0)
  do iter = 1, iters
    call q4_0_matvec_f32(expert_raw, x, n_cols, n_rows, y)
    checksum = checksum + y(1 + mod(iter - 1, n_rows))
  end do
  call system_clock(t1)

  elapsed_s = real(t1 - t0, real64) / real(rate, real64)
  avg_us = elapsed_s * 1.0e6_real64 / real(iters, real64)
  row_us = avg_us / real(n_rows, real64)
  bytes_gbs = real(expert_bytes, real64) / avg_us / 1000.0_real64
  gflops = real(2_int64 * int(n_cols, int64) * int(n_rows, int64), real64) / &
           (avg_us * 1000.0_real64)

  write(*, '(a)') '================================================================'
  write(*, '(a)') 'Q4_0 real GGUF expert matvec benchmark'
  write(*, '(a)') '================================================================'
  write(*, '(a,a)') 'Tensor:       ', trim(tensor_name)
  write(*, '(a,i0,a,i0,a,i0)') 'Shape:        ', n_cols, ' x ', n_rows, ' x ', n_experts
  write(*, '(a,i0)') 'Row bytes:    ', row_bytes
  write(*, '(a,i0,a)') 'Expert bytes: ', expert_bytes, ' (first expert slice)'
  write(*, '(a,i0,a,i0)') 'Warmup/iters: ', warmup, '/', iters
  write(*, '(a)') ''
  write(*, '(a,f10.3)') 'Avg expert matvec (us): ', avg_us
  write(*, '(a,f10.6)') 'Avg row dot (us):       ', row_us
  write(*, '(a,f10.3)') 'Q4_0 byte bandwidth GB/s:', bytes_gbs
  write(*, '(a,f10.3)') 'FMA-equivalent GFLOP/s: ', gflops
  write(*, '(a,f10.3)') 'Estimated 8 experts ms: ', avg_us * 8.0_real64 / 1000.0_real64
  write(*, '(a,es14.6)') 'Checksum:               ', checksum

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

end program bench_q4_0
