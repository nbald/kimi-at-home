program test_quant
  use iso_c_binding, only: c_f_pointer, c_loc, c_ptr
  use iso_fortran_env, only: int8, int32, real32
  use gguf
  use quant
  implicit none

  type(gguf_file_t) :: gf
  character(len=512) :: path

  call test_fp16()
  call test_synthetic_q4_0()
  call test_q8_0_quantize()
  call test_dot_backends()
  call test_q8_0_dot()
  call test_repack()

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

  subroutine test_q8_0_quantize()
    integer, parameter :: n = Q4_0_BLOCK_SIZE * 2
    real(real32) :: x(n), reconstructed(n)
    integer(int8) :: qs(n)
    real(real32) :: scales(n / Q4_0_BLOCK_SIZE)
    integer :: ib, j, base
    real(real32) :: maxerr

    do j = 1, n
      x(j) = real(mod(j * 17, 257) - 128, real32) / 128.0_real32
    end do

    call q8_0_quantize_row(x, n, qs, scales)

    ! Verify scales are positive (or zero for zero blocks)
    do ib = 1, n / Q4_0_BLOCK_SIZE
      if (scales(ib) < 0.0_real32) error stop 'Q8_0 scale must be non-negative'
    end do

    ! Verify roundtrip: dequant should be close to original
    maxerr = 0.0_real32
    do ib = 0, n / Q4_0_BLOCK_SIZE - 1
      base = ib * Q4_0_BLOCK_SIZE
      do j = 1, Q4_0_BLOCK_SIZE
        reconstructed(base + j) = real(qs(base + j), real32) * scales(ib + 1)
      end do
    end do

    maxerr = maxval(abs(x - reconstructed))
    ! Q8_0 with 127 levels should give <1% relative error for values near 1.0
    if (maxerr > 0.02_real32) then
      write(*, '(a,es12.4)') 'Q8_0 roundtrip max error too large: ', maxerr
      error stop
    end if
    write(*, '(a,es12.4)') '  Q8_0 roundtrip max error: ', maxerr
  end subroutine

  subroutine test_dot_backends()
    integer, parameter :: n_cols = Q4_0_BLOCK_SIZE * 4
    integer, parameter :: n_rows = 4
    integer(int8), target :: blocks(n_rows * Q4_0_BLOCK_BYTES * 4)
    real(real32) :: x(n_cols)
    real(real32) :: y_f32(n_rows), y_int(n_rows), y_asm(n_rows)
    real(real32) :: maxdiff
    integer :: row, ib, off, j, lo, hi, row_bytes

    row_bytes = q4_0_row_bytes(n_cols)

    ! Fill blocks with deterministic pattern
    do row = 0, n_rows - 1
      do ib = 0, n_cols / Q4_0_BLOCK_SIZE - 1
        off = row * row_bytes + ib * Q4_0_BLOCK_BYTES
        blocks(off + 1) = byte(0)
        blocks(off + 2) = byte(int(z'3c', int32))
        do j = 1, Q4_0_BLOCK_SIZE / 2
          lo = mod(row * 7 + ib * 11 + j, 16)
          hi = mod(row * 3 + ib * 5 + j * 13, 16)
          blocks(off + 2 + j) = byte(lo + shiftl(hi, 4))
        end do
      end do
    end do

    do j = 1, n_cols
      x(j) = real(mod(j * 17, 257) - 128, real32) / 128.0_real32
    end do

    call q4_0_matvec_f32(blocks, x, n_cols, n_rows, y_f32)
    call q4_0_matvec_q8_0_int(blocks, x, n_cols, n_rows, y_int)
    call q4_0_matvec_q8_0_asm(blocks, x, n_cols, n_rows, y_asm)

    ! F32 vs int: Q8_0 quantization adds small error.
    ! Synthetic test uses FP16 scale=1.0 which amplifies the error.
    ! On real K2.6 data (scale~0.006), divergence is ~0.007.
    maxdiff = maxval(abs(y_f32 - y_int))
    write(*, '(a,es12.4)') '  dot backends max|f32-int|: ', maxdiff
    if (maxdiff > 0.15_real32) then
      write(*, '(a)') 'FAIL: f32 vs int divergence'
      error stop
    end if

    ! int vs asm: same algorithm, different SIMD, should match closely
    maxdiff = maxval(abs(y_int - y_asm))
    write(*, '(a,es12.4)') '  dot backends max|int-asm|: ', maxdiff
    if (maxdiff > 1.0e-3_real32) then
      write(*, '(a)') 'FAIL: int vs asm divergence'
      error stop
    end if

    write(*, '(a)') '  dot 3-backend validation OK'
  end subroutine

  subroutine test_q8_0_dot()
    integer, parameter :: nb = 2
    integer, parameter :: n = nb * Q8_0_BLOCK_SIZE
    integer(int8), target :: wblocks(nb * Q8_0_BLOCK_BYTES)
    integer(int8), target :: act_qs(n)
    real(real32), target :: act_sc(nb)
    real(real32) :: y_1row(1), y_2row(2)
    real(real32) :: expected, maxdiff
    integer :: j

    ! Block 0: weight_scale = 1.0 (FP16 0x3C00), weight_values = all 1
    wblocks(1) = byte(0)
    wblocks(2) = byte(int(z'3c', int32))
    do j = 3, 34
      wblocks(j) = 1_int8
    end do

    ! Block 1: weight_scale = 0.5 (FP16 0x3800), weight_values = all -2
    wblocks(35) = byte(0)
    wblocks(36) = byte(int(z'38', int32))
    do j = 37, 68
      wblocks(j) = -2_int8
    end do

    ! Activation: block 0 scale=1.0 values=3, block 1 scale=2.0 values=4
    act_sc(1) = 1.0_real32
    act_sc(2) = 2.0_real32
    do j = 1, 32
      act_qs(j) = 3_int8
    end do
    do j = 33, 64
      act_qs(j) = 4_int8
    end do

    ! Expected per block:
    !   block 0: w_scale(1.0) * a_scale(1.0) * sum(1 * 3, 32 times) = 96
    !   block 1: w_scale(0.5) * a_scale(2.0) * sum(-2 * 4, 32 times) = 0.5*2.0*(-256) = -256
    ! Total = 96 + (-256) = -160
    expected = 1.0 * 1.0 * (1.0 * 3.0 * 32.0) + 0.5 * 2.0 * ((-2.0) * 4.0 * 32.0)

    call q8_0_matvec_asm_preq(wblocks, act_qs, act_sc, n, 1, y_1row)

    if (abs(y_1row(1) - expected) > 0.01_real32) then
      write(*, '(a,f12.4,a,f12.4)') '  FAIL Q8_0 dot: actual=', y_1row(1), &
        ' expected=', expected
      error stop 'Q8_0 dot mismatch'
    end if

    ! 2-row test: verifies row stride (34 bytes/block) is correct.
    ! Row 0 = same blocks as above. Row 1 = same blocks repeated.
    ! If stride were wrong (e.g. 18 instead of 34), row 1 would read garbage.
    block
      integer(int8), target :: mat(2 * nb * Q8_0_BLOCK_BYTES)
      mat(1 : nb * Q8_0_BLOCK_BYTES) = wblocks
      mat(nb * Q8_0_BLOCK_BYTES + 1 : 2 * nb * Q8_0_BLOCK_BYTES) = wblocks
      call q8_0_matvec_asm_preq(mat, act_qs, act_sc, n, 2, y_2row)
    end block

    maxdiff = max(abs(y_2row(1) - expected), abs(y_2row(2) - expected))
    if (maxdiff > 0.01_real32) then
      write(*, '(a,2f12.4)') '  FAIL Q8_0 2-row: ', y_2row(1), y_2row(2)
      error stop 'Q8_0 matvec stride mismatch'
    end if

    write(*, '(a,f12.4)') '  Q8_0 dot = ', y_1row(1), ' (expected -160.0)'
    write(*, '(a)') '  Q8_0 dot + matvec stride OK'
  end subroutine

  subroutine test_repack()
    integer, parameter :: n_cols = 256, n_rows = 8
    integer :: nb, row_bytes, row
    integer(int8), allocatable, target :: orig(:), repacked(:)
    integer(int8), allocatable, target :: q8_qs(:)
    real(real32), allocatable, target :: q8_scales(:), x(:)
    real(real32) :: dot_orig, dot_repack, maxdiff

    nb = n_cols / Q4_0_BLOCK_SIZE
    row_bytes = q4_0_row_bytes(n_cols)
    allocate(orig(row_bytes * n_rows), repacked(row_bytes * n_rows))
    allocate(x(n_cols), q8_qs(n_cols), q8_scales(nb))

    call random_seed()
    do row = 1, size(orig)
      orig(row) = int(mod(row * 17 + 3, 256) - 128, int8)
    end do
    do row = 1, n_cols
      x(row) = sin(real(row, real32) * 0.1_real32)
    end do
    call q8_0_quantize_row(x, n_cols, q8_qs, q8_scales)

    do row = 1, n_rows
      call q4_0_repack_row( &
        orig((row-1)*row_bytes+1 : row*row_bytes), &
        repacked((row-1)*row_bytes+1 : row*row_bytes), n_cols)
    end do

    maxdiff = 0.0_real32
    do row = 0, n_rows - 1
      dot_orig = q4_0_dot_q8_0_asm( &
        orig(row*row_bytes+1 : (row+1)*row_bytes), q8_qs, q8_scales, nb)
      dot_repack = q4_0r_dot_q8_0_asm( &
        repacked(row*row_bytes+1 : (row+1)*row_bytes), q8_qs, q8_scales, nb)
      maxdiff = max(maxdiff, abs(dot_orig - dot_repack))
    end do

    if (maxdiff > 1.0e-6_real32) then
      write(*, '(a, es12.4)') '  FAIL repack maxdiff: ', maxdiff
      error stop 'repack dot mismatch'
    end if
    write(*, '(a, es12.4)') '  repack max|orig-repack|: ', maxdiff
    write(*, '(a)') '  repack OK'

    deallocate(orig, repacked, x, q8_qs, q8_scales)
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
