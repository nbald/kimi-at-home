program test_worker
  use iso_c_binding, only: c_f_pointer
  use iso_fortran_env, only: int8, int32, int64, real32
  use gguf
  use quant
  use worker
  implicit none

  type(gguf_file_t) :: gf
  character(len=512) :: path

  call test_synthetic_selected_q4_0()

  if (command_argument_count() >= 1) then
    call get_command_argument(1, path)
    call test_k2_selected_q4_0(trim(path))
  else
    write(*, '(a)') 'GGUF path not provided; skipped real worker-slice check'
  end if

  write(*, '(a)') 'PASS'

contains

  subroutine test_synthetic_selected_q4_0()
    integer, parameter :: n_cols = Q4_0_BLOCK_SIZE
    integer, parameter :: n_rows = 2
    integer, parameter :: n_local_experts = 3
    integer, parameter :: n_selected = 2
    integer(int8) :: blocks(n_rows * n_local_experts * Q4_0_BLOCK_BYTES)
    integer :: selected(n_selected)
    real(real32) :: x(n_cols), outputs(n_rows, n_selected), expected(n_rows)
    integer :: expert, row, slot, first, expert_bytes

    expert_bytes = n_rows * Q4_0_BLOCK_BYTES
    do expert = 0, n_local_experts - 1
      do row = 0, n_rows - 1
        first = expert * expert_bytes + row * Q4_0_BLOCK_BYTES + 1
        call fill_block(blocks(first:first + Q4_0_BLOCK_BYTES - 1), expert * 11 + row * 3)
      end do
    end do

    call fill_input(x)
    selected = [2, 0]

    call worker_q4_0_selected_matvec_f32(blocks, x, n_cols, n_rows, n_local_experts, &
                                         selected, outputs)

    do slot = 1, n_selected
      first = selected(slot) * expert_bytes + 1
      call q4_0_matvec_f32(blocks(first:first + expert_bytes - 1), x, n_cols, n_rows, expected)
      call assert_vector_close(outputs(:, slot), expected, 0.0_real32, 'synthetic selected expert')
    end do
  end subroutine

  subroutine test_k2_selected_q4_0(path)
    character(len=*), intent(in) :: path
    integer, parameter :: n_local_experts = 3
    integer, parameter :: n_selected = 2
    integer :: idx, n_cols, n_rows, row_bytes, expert_bytes, selected(n_selected)
    integer :: slot, first
    integer(int8), pointer :: raw(:)
    real(real32), allocatable :: x(:), outputs(:, :), expected(:)

    gf = gguf_load(path)
    if (.not. gf%valid) error stop 'cannot open/parse GGUF'

    idx = find_tensor(gf, 'blk.1.ffn_down_exps.weight')
    if (idx == 0) error stop 'test requires GGUF shard containing blk.1.ffn_down_exps.weight'
    if (gf%tensors(idx)%ttype /= 2) error stop 'expected blk.1.ffn_down_exps.weight to be Q4_0'
    if (any(gf%tensors(idx)%dims(1:3) /= [2048_8, 7168_8, 384_8])) &
      error stop 'unexpected K2.6 expert tensor dimensions'

    n_cols = int(gf%tensors(idx)%dims(1))
    n_rows = int(gf%tensors(idx)%dims(2))
    row_bytes = q4_0_row_bytes(n_cols)
    if (row_bytes < 0) error stop 'real tensor row is not Q4_0 block aligned'
    expert_bytes = row_bytes * n_rows

    call c_f_pointer(gguf_tensor_ptr(gf, int(idx, int64)), raw, [expert_bytes * n_local_experts])

    allocate(x(n_cols), outputs(n_rows, n_selected), expected(n_rows))
    call fill_input(x)
    selected = [2, 0]

    call worker_q4_0_selected_matvec_f32(raw, x, n_cols, n_rows, n_local_experts, selected, outputs)

    do slot = 1, n_selected
      first = selected(slot) * expert_bytes + 1
      call q4_0_matvec_f32(raw(first:first + expert_bytes - 1), x, n_cols, n_rows, expected)
      call assert_vector_close(outputs(:, slot), expected, 0.0_real32, 'real selected expert')
    end do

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

  subroutine fill_block(block, seed)
    integer(int8), intent(out) :: block(Q4_0_BLOCK_BYTES)
    integer, intent(in) :: seed
    integer :: j, lo, hi

    block(1) = byte(0)
    block(2) = byte(int(z'3c', int32))
    do j = 1, Q4_0_BLOCK_SIZE / 2
      lo = mod(seed + j, 16)
      hi = mod(seed * 3 + j * 5, 16)
      block(2 + j) = byte(lo + shiftl(hi, 4))
    end do
  end subroutine

  subroutine fill_input(x)
    real(real32), intent(out) :: x(:)
    integer :: i

    do i = 1, size(x)
      x(i) = real(mod(i * 17, 257) - 128, real32) / 128.0_real32
    end do
  end subroutine

  subroutine assert_vector_close(actual, expected, tol, label)
    real(real32), intent(in) :: actual(:), expected(:), tol
    character(len=*), intent(in) :: label
    integer :: i

    if (size(actual) /= size(expected)) error stop 'assert_vector_close shape mismatch'
    do i = 1, size(actual)
      if (abs(actual(i) - expected(i)) > tol) then
        write(*, '(a,a)') 'FAIL: ', label
        write(*, '(a,i0)') '  index:    ', i
        write(*, '(a,es16.8)') '  actual:   ', actual(i)
        write(*, '(a,es16.8)') '  expected: ', expected(i)
        error stop 'assert_vector_close failed'
      end if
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
