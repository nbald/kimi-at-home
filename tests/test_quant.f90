program test_quant
  use iso_c_binding, only: c_f_pointer
  use iso_fortran_env, only: int8, int32, real32
  use gguf
  use quant
  implicit none

  type(gguf_file_t) :: gf
  character(len=512) :: path

  call test_fp16()
  call test_synthetic_q4_0()

  if (command_argument_count() >= 1) then
    call get_command_argument(1, path)
    call test_k2_q4_0_block(trim(path))
  else
    write(*, '(a)') 'GGUF path not provided; skipped real-tensor check'
  end if

  write(*, '(a)') 'PASS'

contains

  subroutine test_fp16()
    call assert_close(fp16_to_real32_bits(int(z'00003c00', int32)), 1.0_real32, 0.0_real32, 'fp16 1.0')
    call assert_close(fp16_to_real32_bits(int(z'0000c000', int32)), -2.0_real32, 0.0_real32, 'fp16 -2.0')
    call assert_close(fp16_to_real32_bits(int(z'00000001', int32)), 5.9604645e-8_real32, &
                      1.0e-14_real32, 'fp16 min subnormal')
    call assert_close(fp16_to_real32_bits(int(z'00009ea5', int32)), -0.00648880005_real32, &
                      1.0e-10_real32, 'fp16 real K2 scale')
  end subroutine

  subroutine test_synthetic_q4_0()
    integer(int8) :: block(Q4_0_BLOCK_BYTES), mat_blocks(2 * Q4_0_BLOCK_BYTES)
    real(real32) :: y(Q4_0_BLOCK_SIZE), row(Q4_0_BLOCK_SIZE)
    real(real32) :: expected(Q4_0_BLOCK_SIZE), x(Q4_0_BLOCK_SIZE), mv(2)
    real(real32) :: dot, expected_dot
    integer :: j

    if (q4_0_row_bytes(Q4_0_BLOCK_SIZE) /= Q4_0_BLOCK_BYTES) &
      error stop 'q4_0_row_bytes failed'

    block(1) = byte(0)
    block(2) = byte(int(z'3c', int32))
    do j = 1, Q4_0_BLOCK_SIZE / 2
      block(2 + j) = byte((j - 1) + shiftl(16 - j, 4))
      expected(j) = real(j - 9, real32)
      expected(j + Q4_0_BLOCK_SIZE / 2) = real(8 - j, real32)
    end do

    call q4_0_dequant_block(block, y)
    call q4_0_dequant_row(block, Q4_0_BLOCK_SIZE, row)
    do j = 1, Q4_0_BLOCK_SIZE
      call assert_close(y(j), expected(j), 0.0_real32, 'synthetic block')
      call assert_close(row(j), expected(j), 0.0_real32, 'synthetic row')
      x(j) = real(j, real32) / 32.0_real32
    end do

    expected_dot = sum(expected * x)
    dot = q4_0_dot_f32(block, x, Q4_0_BLOCK_SIZE)
    call assert_close(dot, expected_dot, 1.0e-6_real32, 'synthetic dot')

    mat_blocks(1:Q4_0_BLOCK_BYTES) = block
    mat_blocks(Q4_0_BLOCK_BYTES + 1:2 * Q4_0_BLOCK_BYTES) = block
    call q4_0_matvec_f32(mat_blocks, x, Q4_0_BLOCK_SIZE, 2, mv)
    call assert_close(mv(1), expected_dot, 1.0e-6_real32, 'synthetic matvec row 1')
    call assert_close(mv(2), expected_dot, 1.0e-6_real32, 'synthetic matvec row 2')
  end subroutine

  subroutine test_k2_q4_0_block(path)
    character(len=*), intent(in) :: path
    integer, parameter :: expected_raw(Q4_0_BLOCK_BYTES) = [ &
      int(z'a5', int32), int(z'9e', int32), int(z'9d', int32), int(z'ae', int32), &
      int(z'78', int32), int(z'98', int32), int(z'48', int32), int(z'b3', int32), &
      int(z'96', int32), int(z'99', int32), int(z'a5', int32), int(z'87', int32), &
      int(z'ca', int32), int(z'6c', int32), int(z'64', int32), int(z'47', int32), &
      int(z'41', int32), int(z'57', int32) ]
    real(real32), parameter :: expected(Q4_0_BLOCK_SIZE) = [ &
      -0.0324440002_real32, -0.0389328003_real32, -0.0_real32, -0.0_real32, &
      -0.0_real32,  0.0324440002_real32,  0.0129776001_real32, -0.00648880005_real32, &
       0.0194664001_real32,  0.00648880005_real32, -0.0129776001_real32, -0.0259552002_real32, &
       0.0259552002_real32,  0.00648880005_real32,  0.0454216003_real32,  0.00648880005_real32, &
      -0.00648880005_real32, -0.0129776001_real32,  0.00648880005_real32, -0.00648880005_real32, &
       0.0259552002_real32, -0.0194664001_real32, -0.00648880005_real32, -0.00648880005_real32, &
      -0.0129776001_real32, -0.0_real32, -0.0259552002_real32,  0.0129776001_real32, &
       0.0129776001_real32,  0.0259552002_real32,  0.0259552002_real32,  0.0194664001_real32 ]
    integer :: idx, j
    integer(int8), pointer :: raw(:)
    real(real32) :: y(Q4_0_BLOCK_SIZE), x(Q4_0_BLOCK_SIZE), dot

    gf = gguf_load(path)
    if (.not. gf%valid) error stop 'cannot open/parse GGUF'

    idx = find_tensor(gf, 'blk.1.ffn_down_exps.weight')
    if (idx == 0) error stop 'test requires GGUF shard containing blk.1.ffn_down_exps.weight'
    if (gf%tensors(idx)%ttype /= 2) error stop 'expected blk.1.ffn_down_exps.weight to be Q4_0'
    if (any(gf%tensors(idx)%dims(1:3) /= [2048_8, 7168_8, 384_8])) &
      error stop 'unexpected K2.6 expert tensor dimensions'

    call c_f_pointer(gguf_tensor_ptr(gf, int(idx, 8)), raw, [Q4_0_BLOCK_BYTES])
    do j = 1, Q4_0_BLOCK_BYTES
      if (unsigned(raw(j)) /= expected_raw(j)) error stop 'unexpected real K2 Q4_0 block bytes'
    end do

    call q4_0_dequant_block(raw, y)
    do j = 1, Q4_0_BLOCK_SIZE
      call assert_close(y(j), expected(j), 5.0e-8_real32, 'real K2 dequant')
      x(j) = real(j, real32) / 32.0_real32
    end do

    dot = q4_0_dot_f32(raw, x, Q4_0_BLOCK_SIZE)
    call assert_close(dot, 0.0782711506_real32, 1.0e-6_real32, 'real K2 dot')

    call gguf_unload(gf)
  end subroutine

  function find_tensor(gf, name) result(idx)
    type(gguf_file_t), intent(in) :: gf
    character(len=*), intent(in) :: name
    integer :: idx
    integer(8) :: i

    idx = 0
    do i = 1, gf%n_tensors
      if (gf%tensors(i)%name == name) then
        idx = int(i)
        return
      end if
    end do
  end function

  subroutine assert_close(actual, expected, tol, label)
    real(real32), intent(in) :: actual, expected, tol
    character(len=*), intent(in) :: label

    if (abs(actual - expected) > tol) then
      write(*, '(a,a)') 'FAIL: ', label
      write(*, '(a,es16.8)') '  actual:   ', actual
      write(*, '(a,es16.8)') '  expected: ', expected
      error stop 'assert_close failed'
    end if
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

  pure function unsigned(b) result(u)
    integer(int8), intent(in) :: b
    integer(int32) :: u

    u = iand(int(b, int32), 255_int32)
  end function

end program test_quant
