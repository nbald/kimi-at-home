program test_worker
  use iso_c_binding, only: c_f_pointer
  use iso_fortran_env, only: int8, int32, int64, real32
  use gguf
  use quant
  use worker
  implicit none

  type(gguf_file_t) :: gf
  character(len=512) :: path

  call test_expert_offset_guards()
  call test_synthetic_backends()

  if (command_argument_count() >= 1) then
    call get_command_argument(1, path)
    call test_k2_backends(trim(path))
  else
    write(*, '(a)') 'GGUF path not provided; skipped real worker-slice check'
  end if

  write(*, '(a)') 'PASS'

contains

  subroutine test_synthetic_backends()
    integer, parameter :: n_cols = Q4_0_BLOCK_SIZE * 4
    integer, parameter :: n_rows = 8
    integer, parameter :: n_local_experts = 3
    integer, parameter :: n_selected = 2
    integer(int8), target :: blocks(n_rows * n_local_experts * Q4_0_BLOCK_BYTES * 4)
    integer :: selected(n_selected)
    real(real32) :: x(n_cols)
    real(real32) :: out_f32(n_rows, n_selected)
    real(real32) :: out_int(n_rows, n_selected)
    real(real32) :: out_asm(n_rows, n_selected)
    integer :: expert, row, expert_bytes, blk_off
    real(real32) :: maxdiff

    expert_bytes = n_rows * q4_0_row_bytes(n_cols)
    do expert = 0, n_local_experts - 1
      do row = 0, n_rows - 1
        blk_off = expert * expert_bytes + row * q4_0_row_bytes(n_cols)
        call fill_blocks(blocks(blk_off + 1 : blk_off + q4_0_row_bytes(n_cols)), &
                         expert * 11 + row * 3)
      end do
    end do

    call fill_input(x)
    selected = [2, 0]

    call worker_q4_0_selected_matvec(blocks, x, n_cols, n_rows, n_local_experts, &
                                     selected, out_f32, WORKER_BACKEND_F32)
    call worker_q4_0_selected_matvec(blocks, x, n_cols, n_rows, n_local_experts, &
                                     selected, out_int, WORKER_BACKEND_INT)
    call worker_q4_0_selected_matvec(blocks, x, n_cols, n_rows, n_local_experts, &
                                     selected, out_asm, WORKER_BACKEND_ASM)

    ! F32 vs int: tolerance for Q8_0 quantization of activation
    maxdiff = maxval(abs(out_f32 - out_int))
    write(*, '(a,es12.4)') '  synthetic max|f32-int|: ', maxdiff
    if (maxdiff > 0.1_real32) then
      write(*, '(a)') 'FAIL: f32 vs int divergence too large'
      error stop
    end if

    ! int vs asm: should be very close (same algorithm, different SIMD)
    maxdiff = maxval(abs(out_int - out_asm))
    write(*, '(a,es12.4)') '  synthetic max|int-asm|: ', maxdiff
    if (maxdiff > 1.0e-4_real32) then
      write(*, '(a)') 'FAIL: int vs asm divergence too large'
      error stop
    end if

    write(*, '(a)') '  synthetic 3-backend check OK'
  end subroutine

  subroutine test_expert_offset_guards()
    integer(int64) :: offset
    character(len=160) :: reason
    integer(int64), parameter :: expert_bytes = 8000000_int64
    integer(int64), parameter :: over_int32 = int(huge(0), int64) + 1_int64

    if (.not. worker_expert_byte_offset(300, 384, expert_bytes, offset, reason)) then
      write(*,'(a,a)') 'FAIL: valid >2GB expert offset rejected: ', trim(reason)
      error stop
    end if
    if (offset /= 2400000000_int64) then
      write(*,'(a,i0)') 'FAIL: wrong >2GB expert offset: ', offset
      error stop
    end if

    if (worker_expert_byte_offset(384, 384, expert_bytes, offset, reason)) then
      write(*,'(a)') 'FAIL: out-of-range local expert id accepted'
      error stop
    end if
    if (worker_expert_byte_offset(0, 1, over_int32, offset, reason)) then
      write(*,'(a)') 'FAIL: oversized expert slice accepted'
      error stop
    end if
    if (worker_expert_byte_offset(0, 1, 0_int64, offset, reason)) then
      write(*,'(a)') 'FAIL: zero-byte expert slice accepted'
      error stop
    end if

    write(*,'(a)') '  expert offset overflow guards OK'
  end subroutine

  subroutine test_k2_backends(path)
    character(len=*), intent(in) :: path
    integer, parameter :: n_local_experts = 3
    integer, parameter :: n_selected = 2
    integer :: idx, n_cols, n_rows, row_bytes, expert_bytes, selected(n_selected)
    integer(int8), pointer :: raw(:)
    real(real32), allocatable :: x(:)
    real(real32), allocatable :: out_f32(:,:), out_int(:,:), out_asm(:,:)
    real(real32) :: maxdiff

    gf = gguf_load(path)
    if (.not. gf%valid) error stop 'cannot open/parse GGUF'

    idx = find_tensor(gf, 'blk.1.ffn_down_exps.weight')
    if (idx == 0) error stop 'test requires blk.1.ffn_down_exps.weight'
    if (gf%tensors(idx)%ttype /= 2) error stop 'expected Q4_0'

    n_cols = int(gf%tensors(idx)%dims(1))
    n_rows = int(gf%tensors(idx)%dims(2))
    row_bytes = q4_0_row_bytes(n_cols)
    expert_bytes = row_bytes * n_rows

    call c_f_pointer(gguf_tensor_ptr(gf, int(idx, int64)), raw, &
                     [expert_bytes * n_local_experts])

    allocate(x(n_cols), out_f32(n_rows, n_selected), &
             out_int(n_rows, n_selected), out_asm(n_rows, n_selected))
    call fill_input(x)
    selected = [2, 0]

    call worker_q4_0_selected_matvec(raw, x, n_cols, n_rows, n_local_experts, &
                                     selected, out_f32, WORKER_BACKEND_F32)
    call worker_q4_0_selected_matvec(raw, x, n_cols, n_rows, n_local_experts, &
                                     selected, out_int, WORKER_BACKEND_INT)
    call worker_q4_0_selected_matvec(raw, x, n_cols, n_rows, n_local_experts, &
                                     selected, out_asm, WORKER_BACKEND_ASM)

    maxdiff = maxval(abs(out_f32 - out_int))
    write(*, '(a,es12.4)') '  real K2.6 max|f32-int|: ', maxdiff
    if (maxdiff > 0.05_real32) then
      write(*, '(a)') 'FAIL: f32 vs int divergence too large on real data'
      error stop
    end if

    maxdiff = maxval(abs(out_int - out_asm))
    write(*, '(a,es12.4)') '  real K2.6 max|int-asm|: ', maxdiff
    if (maxdiff > 1.0e-3_real32) then
      write(*, '(a)') 'FAIL: int vs asm divergence too large on real data'
      error stop
    end if

    write(*, '(a)') '  real K2.6 3-backend check OK'
    call gguf_unload(gf)
  end subroutine

  function find_tensor(gf, name) result(idx)
    type(gguf_file_t), intent(in) :: gf
    character(len=*), intent(in) :: name
    integer :: idx
    integer(int64) :: i

    idx = 0
    do i = 1, gf%n_tensors
      if (gf%tensors(i)%name == name) then
        idx = int(i)
        return
      end if
    end do
  end function

  subroutine fill_blocks(row_blocks, seed)
    integer(int8), intent(out) :: row_blocks(:)
    integer, intent(in) :: seed
    integer :: ib, j, nb, off, lo, hi

    nb = size(row_blocks) / Q4_0_BLOCK_BYTES
    do ib = 0, nb - 1
      off = ib * Q4_0_BLOCK_BYTES
      row_blocks(off + 1) = byte(0)
      row_blocks(off + 2) = byte(int(z'3c', int32))
      do j = 1, Q4_0_BLOCK_SIZE / 2
        lo = mod(seed + ib * 7 + j, 16)
        hi = mod(seed * 3 + ib * 11 + j * 5, 16)
        row_blocks(off + 2 + j) = byte(lo + shiftl(hi, 4))
      end do
    end do
  end subroutine

  subroutine fill_input(x)
    real(real32), intent(out) :: x(:)
    integer :: i

    do i = 1, size(x)
      x(i) = real(mod(i * 17, 257) - 128, real32) / 128.0_real32
    end do
  end subroutine

  pure function byte(u) result(b)
    integer(int32), intent(in) :: u
    integer(int8) :: b

    if (iand(u, 255_int32) < 128_int32) then
      b = int(iand(u, 255_int32), int8)
    else
      b = int(iand(u, 255_int32) - 256_int32, int8)
    end if
  end function

end program test_worker
