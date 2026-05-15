module quant
  use iso_fortran_env, only: int8, int16, int32, int64, real32
  use iso_c_binding, only: c_ptr, c_float, c_int, c_int8_t, c_loc
  use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_positive_inf, ieee_quiet_nan
  implicit none
  private

  integer, public, parameter :: Q4_0_BLOCK_SIZE  = 32
  integer, public, parameter :: Q4_0_BLOCK_BYTES = 18
  integer, public, parameter :: Q8_0_BLOCK_SIZE  = 32
  integer, public, parameter :: Q8_0_BLOCK_BYTES = 34

  public :: fp16_to_real32_bits
  public :: q4_0_row_bytes, q4_0_dequant_block, q4_0_dequant_row
  public :: q4_0_dot_f32, q4_0_matvec_f32
  public :: q8_0_quantize_row, q8_0_row_bytes
  public :: q4_0_dot_q8_0_int, q4_0_matvec_q8_0_int
  public :: q4_0_dot_q8_0_asm, q4_0_matvec_q8_0_asm
  public :: q4_0_matvec_q8_0_asm_preq, q4_0_matvec_q8_0_int_preq
  public :: q8_0_matvec_asm_preq
  public :: q4_0_repack_row, q4_0r_dot_q8_0_asm, q4_0_matvec_q8_0_asm_preq_r

  interface
    real(c_float) function q4_0_dot_q8_0_avx2(q4_row, q8_qs, q8_d, nb) &
        bind(C, name="q4_0_dot_q8_0_avx2")
      import :: c_ptr, c_float, c_int
      type(c_ptr), value :: q4_row, q8_qs, q8_d
      integer(c_int), value :: nb
    end function
    subroutine fp16_to_f32_row_avx2(q4_row, out, nb) &
        bind(C, name="fp16_to_f32_row")
      import :: c_ptr, c_int
      type(c_ptr), value :: q4_row, out
      integer(c_int), value :: nb
    end subroutine
    real(c_float) function q8_0_dot_q8_0_avx2(q8_row, q8_qs, q8_d, nb) &
        bind(C, name="q8_0_dot_q8_0_avx2")
      import :: c_ptr, c_float, c_int
      type(c_ptr), value :: q8_row, q8_qs, q8_d
      integer(c_int), value :: nb
    end function
    real(c_float) function q4_0r_dot_q8_0_avx2(q4_repacked, q8_qs, q8_d, nb) &
        bind(C, name="q4_0r_dot_q8_0_avx2")
      import :: c_ptr, c_float, c_int
      type(c_ptr), value :: q4_repacked, q8_qs, q8_d
      integer(c_int), value :: nb
    end function
  end interface

contains

  pure function fp16_to_real32_bits(bits_in) result(x)
    integer(int32), intent(in) :: bits_in
    real(real32) :: x
    integer(int32) :: bits, exponent, mantissa
    real(real32) :: sign

    bits = iand(bits_in, int(z'0000ffff', int32))
    if (iand(bits, int(z'00008000', int32)) == 0) then
      sign = 1.0_real32
    else
      sign = -1.0_real32
    end if

    exponent = iand(shiftr(bits, 10), 31_int32)
    mantissa = iand(bits, 1023_int32)

    select case (exponent)
    case (0)
      if (mantissa == 0) then
        x = sign * 0.0_real32
      else
        x = sign * scale(real(mantissa, real32), -24)
      end if
    case (31)
      if (mantissa == 0) then
        x = sign * ieee_value(1.0_real32, ieee_positive_inf)
      else
        x = ieee_value(1.0_real32, ieee_quiet_nan)
      end if
    case default
      x = sign * scale(1.0_real32 + real(mantissa, real32) / 1024.0_real32, &
                       int(exponent) - 15)
    end select
  end function

  pure function q4_0_row_bytes(n) result(nbytes)
    integer, intent(in) :: n
    integer :: nbytes

    if (mod(n, Q4_0_BLOCK_SIZE) /= 0) then
      nbytes = -1
    else
      nbytes = (n / Q4_0_BLOCK_SIZE) * Q4_0_BLOCK_BYTES
    end if
  end function

  pure subroutine q4_0_dequant_block(block, y)
    integer(int8), intent(in) :: block(Q4_0_BLOCK_BYTES)
    real(real32), intent(out) :: y(Q4_0_BLOCK_SIZE)
    real(real32) :: d
    integer(int32) :: b, scale_bits, lo, hi
    integer :: j

    scale_bits = ior(u8(block(1)), shiftl(u8(block(2)), 8))
    d = fp16_to_real32_bits(scale_bits)

    do j = 1, Q4_0_BLOCK_SIZE / 2
      b = u8(block(2 + j))
      lo = iand(b, 15_int32) - 8_int32
      hi = shiftr(b, 4) - 8_int32
      y(j) = real(lo, real32) * d
      y(j + Q4_0_BLOCK_SIZE / 2) = real(hi, real32) * d
    end do
  end subroutine

  subroutine q4_0_dequant_row(blocks, n, y)
    integer(int8), intent(in) :: blocks(:)
    integer, intent(in) :: n
    real(real32), intent(out) :: y(:)
    real(real32) :: tmp(Q4_0_BLOCK_SIZE)
    integer :: ib, nb, off

    call require_valid_q4_0_args(blocks, n, y)
    nb = n / Q4_0_BLOCK_SIZE

    do ib = 0, nb - 1
      off = ib * Q4_0_BLOCK_BYTES
      call q4_0_dequant_block(blocks(off + 1:off + Q4_0_BLOCK_BYTES), tmp)
      y(ib * Q4_0_BLOCK_SIZE + 1:(ib + 1) * Q4_0_BLOCK_SIZE) = tmp
    end do
  end subroutine

  function q4_0_dot_f32(blocks, x, n) result(dot)
    integer(int8), intent(in) :: blocks(:)
    real(real32), intent(in) :: x(:)
    integer, intent(in) :: n
    real(real32) :: dot
    real(real32) :: d
    integer(int32) :: b, scale_bits, lo, hi
    integer :: ib, j, off, pos, nb

    if (mod(n, Q4_0_BLOCK_SIZE) /= 0) error stop 'q4_0_dot_f32: n must be a multiple of 32'
    if (size(blocks) < q4_0_row_bytes(n)) error stop 'q4_0_dot_f32: not enough input bytes'
    if (size(x) < n) error stop 'q4_0_dot_f32: input vector too short'

    dot = 0.0_real32
    nb = n / Q4_0_BLOCK_SIZE

    do ib = 0, nb - 1
      off = ib * Q4_0_BLOCK_BYTES
      scale_bits = ior(u8(blocks(off + 1)), shiftl(u8(blocks(off + 2)), 8))
      d = fp16_to_real32_bits(scale_bits)

      do j = 1, Q4_0_BLOCK_SIZE / 2
        b = u8(blocks(off + 2 + j))
        lo = iand(b, 15_int32) - 8_int32
        hi = shiftr(b, 4) - 8_int32
        pos = ib * Q4_0_BLOCK_SIZE + j
        dot = dot + real(lo, real32) * d * x(pos)
        dot = dot + real(hi, real32) * d * x(pos + Q4_0_BLOCK_SIZE / 2)
      end do
    end do
  end function

  subroutine q4_0_matvec_f32(blocks, x, n_cols, n_rows, y)
    integer(int8), intent(in) :: blocks(:)
    real(real32), intent(in) :: x(:)
    integer, intent(in) :: n_cols, n_rows
    real(real32), intent(out) :: y(:)
    real(real32) :: d, dot
    integer(int32) :: b, scale_bits, lo, hi
    integer :: row, ib, j, row_bytes, row_off, block_off, pos, nb

    if (n_cols <= 0) error stop 'q4_0_matvec_f32: n_cols must be positive'
    if (n_rows <= 0) error stop 'q4_0_matvec_f32: n_rows must be positive'
    if (mod(n_cols, Q4_0_BLOCK_SIZE) /= 0) &
      error stop 'q4_0_matvec_f32: n_cols must be a multiple of 32'
    row_bytes = q4_0_row_bytes(n_cols)
    if (int(size(blocks), 8) < int(row_bytes, 8) * int(n_rows, 8)) &
      error stop 'q4_0_matvec_f32: not enough input bytes'
    if (size(x) < n_cols) error stop 'q4_0_matvec_f32: input vector too short'
    if (size(y) < n_rows) error stop 'q4_0_matvec_f32: output vector too short'

    nb = n_cols / Q4_0_BLOCK_SIZE

    do row = 0, n_rows - 1
      row_off = row * row_bytes
      dot = 0.0_real32

      do ib = 0, nb - 1
        block_off = row_off + ib * Q4_0_BLOCK_BYTES
        scale_bits = ior(u8(blocks(block_off + 1)), shiftl(u8(blocks(block_off + 2)), 8))
        d = fp16_to_real32_bits(scale_bits)

        do j = 1, Q4_0_BLOCK_SIZE / 2
          b = u8(blocks(block_off + 2 + j))
          lo = iand(b, 15_int32) - 8_int32
          hi = shiftr(b, 4) - 8_int32
          pos = ib * Q4_0_BLOCK_SIZE + j
          dot = dot + real(lo, real32) * d * x(pos)
          dot = dot + real(hi, real32) * d * x(pos + Q4_0_BLOCK_SIZE / 2)
        end do
      end do

      y(row + 1) = dot
    end do
  end subroutine

  subroutine require_valid_q4_0_args(blocks, n, y)
    integer(int8), intent(in) :: blocks(:)
    integer, intent(in) :: n
    real(real32), intent(in) :: y(:)

    if (mod(n, Q4_0_BLOCK_SIZE) /= 0) error stop 'q4_0_dequant_row: n must be a multiple of 32'
    if (size(blocks) < q4_0_row_bytes(n)) error stop 'q4_0_dequant_row: not enough input bytes'
    if (size(y) < n) error stop 'q4_0_dequant_row: output vector too short'
  end subroutine

  pure function u8(x) result(v)
    integer(int8), intent(in) :: x
    integer(int32) :: v

    v = iand(int(x, int32), 255_int32)
  end function

  ! --- Q8_0 quantization: F32 activation → int8 + per-block scale ---

  subroutine q8_0_quantize_row(x, n, qs, scales)
    real(real32), intent(in) :: x(:)
    integer, intent(in) :: n
    integer(int8), intent(out) :: qs(:)
    real(real32), intent(out) :: scales(:)
    integer :: ib, j, base, nb
    real(real32) :: amax, d, id

    if (mod(n, Q8_0_BLOCK_SIZE) /= 0) error stop 'q8_0_quantize_row: n must be multiple of 32'
    nb = n / Q8_0_BLOCK_SIZE

    do ib = 0, nb - 1
      base = ib * Q8_0_BLOCK_SIZE
      amax = 0.0_real32
      do j = 1, Q8_0_BLOCK_SIZE
        amax = max(amax, abs(x(base + j)))
      end do
      d = amax / 127.0_real32
      scales(ib + 1) = d
      if (amax > 0.0_real32) then
        id = 127.0_real32 / amax
      else
        id = 0.0_real32
      end if
      do j = 1, Q8_0_BLOCK_SIZE
        qs(base + j) = int(nint(x(base + j) * id), int8)
      end do
    end do
  end subroutine

  ! --- Q4_0 x Q8_0 dot product with integer accumulation (Fortran auto-vec) ---
  ! Dot inlined into matvec to avoid array-slice function call barrier.

  function q4_0_dot_q8_0_int(q4_blocks, q8_qs, q8_scales, n) result(dot)
    integer(int8), intent(in) :: q4_blocks(:)
    integer(int8), intent(in) :: q8_qs(:)
    real(real32), intent(in) :: q8_scales(:)
    integer, intent(in) :: n
    real(real32) :: dot

    integer :: ib, j, nb, q4_off, q8_off
    integer(int32) :: sumi, b, v0, v1
    real(real32) :: d_q4

    if (mod(n, Q4_0_BLOCK_SIZE) /= 0) error stop 'q4_0_dot_q8_0_int: n must be multiple of 32'
    nb = n / Q4_0_BLOCK_SIZE
    dot = 0.0_real32

    do ib = 0, nb - 1
      q4_off = ib * Q4_0_BLOCK_BYTES
      q8_off = ib * Q4_0_BLOCK_SIZE

      d_q4 = fp16_to_real32_bits(ior(u8(q4_blocks(q4_off + 1)), &
                                     shiftl(u8(q4_blocks(q4_off + 2)), 8)))
      sumi = 0_int32

      !$omp simd reduction(+:sumi)
      do j = 1, Q4_0_BLOCK_SIZE / 2
        b = u8(q4_blocks(q4_off + 2 + j))
        v0 = iand(b, 15_int32) - 8_int32
        v1 = ishft(b, -4) - 8_int32
        sumi = sumi + v0 * int(q8_qs(q8_off + j), int32)
        sumi = sumi + v1 * int(q8_qs(q8_off + Q4_0_BLOCK_SIZE / 2 + j), int32)
      end do

      dot = dot + real(sumi, real32) * d_q4 * q8_scales(ib + 1)
    end do
  end function

  subroutine q4_0_matvec_q8_0_int(blocks, x, n_cols, n_rows, y)
    integer(int8), intent(in), target :: blocks(:)
    real(real32), intent(in) :: x(:)
    integer, intent(in) :: n_cols, n_rows
    real(real32), intent(out) :: y(:)

    integer :: row, ib, j, nb, row_bytes, q4_off, q8_off
    integer(int32) :: sumi, b, v0, v1
    real(real32) :: dot
    integer(int8), allocatable :: q8_qs(:)
    real(real32), allocatable :: q8_scales(:)
    real(real32), allocatable, target :: q4_scales(:)

    if (mod(n_cols, Q4_0_BLOCK_SIZE) /= 0) &
      error stop 'q4_0_matvec_q8_0_int: n_cols must be multiple of 32'

    nb = n_cols / Q4_0_BLOCK_SIZE
    row_bytes = q4_0_row_bytes(n_cols)

    allocate(q8_qs(n_cols), q8_scales(nb), q4_scales(nb))
    call q8_0_quantize_row(x, n_cols, q8_qs, q8_scales)

    do row = 0, n_rows - 1
      ! Batch-decode Q4_0 FP16 scales via hardware vcvtph2ps
      call fp16_to_f32_row_avx2(c_loc(blocks(row * row_bytes + 1)), &
                                c_loc(q4_scales), nb)

      dot = 0.0_real32
      do ib = 0, nb - 1
        q4_off = row * row_bytes + ib * Q4_0_BLOCK_BYTES
        q8_off = ib * Q4_0_BLOCK_SIZE
        sumi = 0_int32

        !$omp simd reduction(+:sumi)
        do j = 1, Q4_0_BLOCK_SIZE / 2
          b = u8(blocks(q4_off + 2 + j))
          v0 = iand(b, 15_int32) - 8_int32
          v1 = ishft(b, -4) - 8_int32
          sumi = sumi + v0 * int(q8_qs(q8_off + j), int32)
          sumi = sumi + v1 * int(q8_qs(q8_off + Q4_0_BLOCK_SIZE / 2 + j), int32)
        end do

        dot = dot + real(sumi, real32) * q4_scales(ib + 1) * q8_scales(ib + 1)
      end do

      y(row + 1) = dot
    end do

    deallocate(q8_qs, q8_scales, q4_scales)
  end subroutine

  ! --- Q4_0 x Q8_0 via ASM kernel (vpmaddubsw) ---
  ! The ASM kernel reads raw Q4_0 blocks directly (18 bytes each:
  ! 2-byte FP16 scale + 16 nibble bytes). No extraction overhead.
  ! Uses vcvtph2ps for FP16 decode and vpsignb for signed nibbles.

  function q4_0_dot_q8_0_asm(q4_row, q8_qs, q8_scales, nb) result(dot)
    integer(int8), intent(in), target :: q4_row(:)
    integer(int8), intent(in), target :: q8_qs(:)
    real(real32), intent(in), target :: q8_scales(:)
    integer, intent(in) :: nb
    real(real32) :: dot

    dot = q4_0_dot_q8_0_avx2(c_loc(q4_row), c_loc(q8_qs), &
                              c_loc(q8_scales), nb)
  end function

  subroutine q4_0_matvec_q8_0_asm(blocks, x, n_cols, n_rows, y)
    integer(int8), intent(in), target :: blocks(:)
    real(real32), intent(in) :: x(:)
    integer, intent(in) :: n_cols, n_rows
    real(real32), intent(out) :: y(:)

    integer :: row, nb, row_bytes
    integer(int8), allocatable, target :: q8_qs(:)
    real(real32), allocatable, target :: q8_scales(:)

    if (mod(n_cols, Q4_0_BLOCK_SIZE) /= 0) &
      error stop 'q4_0_matvec_q8_0_asm: n_cols must be multiple of 32'

    nb = n_cols / Q4_0_BLOCK_SIZE
    row_bytes = q4_0_row_bytes(n_cols)

    allocate(q8_qs(n_cols), q8_scales(nb))
    call q8_0_quantize_row(x, n_cols, q8_qs, q8_scales)

    do row = 0, n_rows - 1
      y(row + 1) = q4_0_dot_q8_0_avx2( &
        c_loc(blocks(row * row_bytes + 1)), &
        c_loc(q8_qs), c_loc(q8_scales), nb)
    end do

    deallocate(q8_qs, q8_scales)
  end subroutine

  subroutine q4_0_matvec_q8_0_asm_preq(blocks, q8_qs, q8_scales, n_cols, n_rows, y)
    integer(int8), intent(in), target :: blocks(:)
    integer(int8), intent(in), target :: q8_qs(:)
    real(real32), intent(in), target :: q8_scales(:)
    integer, intent(in) :: n_cols, n_rows
    real(real32), intent(out) :: y(:)

    integer :: row, nb, row_bytes

    if (mod(n_cols, Q4_0_BLOCK_SIZE) /= 0) &
      error stop 'q4_0_matvec_q8_0_asm_preq: n_cols must be multiple of 32'

    nb = n_cols / Q4_0_BLOCK_SIZE
    row_bytes = q4_0_row_bytes(n_cols)

    do row = 0, n_rows - 1
      y(row + 1) = q4_0_dot_q8_0_avx2( &
        c_loc(blocks(row * row_bytes + 1)), &
        c_loc(q8_qs), c_loc(q8_scales), nb)
    end do
  end subroutine

  subroutine q4_0_matvec_q8_0_int_preq(blocks, q8_qs, q8_scales, n_cols, n_rows, y)
    integer(int8), intent(in), target :: blocks(:)
    integer(int8), intent(in), target :: q8_qs(:)
    real(real32), intent(in), target :: q8_scales(:)
    integer, intent(in) :: n_cols, n_rows
    real(real32), intent(out) :: y(:)

    integer :: row, ib, j, nb, row_bytes, q4_off, q8_off
    integer(int32) :: sumi, b, v0, v1
    real(real32) :: dot
    real(real32), allocatable, target :: q4_scales(:)

    if (mod(n_cols, Q4_0_BLOCK_SIZE) /= 0) &
      error stop 'q4_0_matvec_q8_0_int_preq: n_cols must be multiple of 32'

    nb = n_cols / Q4_0_BLOCK_SIZE
    row_bytes = q4_0_row_bytes(n_cols)
    allocate(q4_scales(nb))

    do row = 0, n_rows - 1
      call fp16_to_f32_row_avx2(c_loc(blocks(row * row_bytes + 1)), &
                                c_loc(q4_scales), nb)
      dot = 0.0_real32
      do ib = 0, nb - 1
        q4_off = row * row_bytes + ib * Q4_0_BLOCK_BYTES
        q8_off = ib * Q4_0_BLOCK_SIZE
        sumi = 0_int32

        !$omp simd reduction(+:sumi)
        do j = 1, Q4_0_BLOCK_SIZE / 2
          b = u8(blocks(q4_off + 2 + j))
          v0 = iand(b, 15_int32) - 8_int32
          v1 = ishft(b, -4) - 8_int32
          sumi = sumi + v0 * int(q8_qs(q8_off + j), int32)
          sumi = sumi + v1 * int(q8_qs(q8_off + Q4_0_BLOCK_SIZE / 2 + j), int32)
        end do

        dot = dot + real(sumi, real32) * q4_scales(ib + 1) * q8_scales(ib + 1)
      end do
      y(row + 1) = dot
    end do

    deallocate(q4_scales)
  end subroutine

  pure function q8_0_row_bytes(n) result(nbytes)
    integer, intent(in) :: n
    integer :: nbytes
    if (mod(n, Q8_0_BLOCK_SIZE) /= 0) then
      nbytes = -1
    else
      nbytes = (n / Q8_0_BLOCK_SIZE) * Q8_0_BLOCK_BYTES
    end if
  end function

  subroutine q8_0_matvec_asm_preq(blocks, q8_qs, q8_scales, n_cols, n_rows, y)
    integer(int8), intent(in), target :: blocks(:)
    integer(int8), intent(in), target :: q8_qs(:)
    real(real32), intent(in), target :: q8_scales(:)
    integer, intent(in) :: n_cols, n_rows
    real(real32), intent(out) :: y(:)

    integer :: row, nb, row_bytes

    if (mod(n_cols, Q8_0_BLOCK_SIZE) /= 0) &
      error stop 'q8_0_matvec_asm_preq: n_cols must be multiple of 32'

    nb = n_cols / Q8_0_BLOCK_SIZE
    row_bytes = nb * Q8_0_BLOCK_BYTES

    do row = 0, n_rows - 1
      y(row + 1) = q8_0_dot_q8_0_avx2( &
        c_loc(blocks(row * row_bytes + 1)), &
        c_loc(q8_qs), c_loc(q8_scales), nb)
    end do
  end subroutine

  subroutine q4_0_repack_row(src, dst, n)
    integer(int8), intent(in) :: src(:)
    integer(int8), intent(out) :: dst(:)
    integer, intent(in) :: n
    integer :: nb, ib, s_off, d_off

    if (mod(n, Q4_0_BLOCK_SIZE) /= 0) &
      error stop 'q4_0_repack_row: n must be multiple of 32'
    nb = n / Q4_0_BLOCK_SIZE

    do ib = 0, nb - 1
      s_off = ib * Q4_0_BLOCK_BYTES
      dst(ib * 2 + 1) = src(s_off + 1)
      dst(ib * 2 + 2) = src(s_off + 2)
    end do
    d_off = nb * 2
    do ib = 0, nb - 1
      s_off = ib * Q4_0_BLOCK_BYTES + 2
      dst(d_off + 1 : d_off + 16) = src(s_off + 1 : s_off + 16)
      d_off = d_off + 16
    end do
  end subroutine

  function q4_0r_dot_q8_0_asm(q4_repacked, q8_qs, q8_scales, nb) result(dot)
    integer(int8), intent(in), target :: q4_repacked(:)
    integer(int8), intent(in), target :: q8_qs(:)
    real(real32), intent(in), target :: q8_scales(:)
    integer, intent(in) :: nb
    real(real32) :: dot

    dot = q4_0r_dot_q8_0_avx2(c_loc(q4_repacked), c_loc(q8_qs), &
                                c_loc(q8_scales), nb)
  end function

  subroutine q4_0_matvec_q8_0_asm_preq_r(blocks, q8_qs, q8_scales, n_cols, n_rows, y)
    integer(int8), intent(in), target :: blocks(:)
    integer(int8), intent(in), target :: q8_qs(:)
    real(real32), intent(in), target :: q8_scales(:)
    integer, intent(in) :: n_cols, n_rows
    real(real32), intent(out) :: y(:)

    integer :: row, nb, row_bytes

    if (mod(n_cols, Q4_0_BLOCK_SIZE) /= 0) &
      error stop 'q4_0_matvec_q8_0_asm_preq_r: n_cols must be multiple of 32'

    nb = n_cols / Q4_0_BLOCK_SIZE
    row_bytes = q4_0_row_bytes(n_cols)

    do row = 0, n_rows - 1
      y(row + 1) = q4_0r_dot_q8_0_avx2( &
        c_loc(blocks(row * row_bytes + 1)), &
        c_loc(q8_qs), c_loc(q8_scales), nb)
    end do
  end subroutine

end module quant
