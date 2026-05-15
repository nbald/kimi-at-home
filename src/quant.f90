module quant
  use iso_fortran_env, only: int8, int32, real32
  use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_positive_inf, ieee_quiet_nan
  implicit none
  private

  integer, public, parameter :: Q4_0_BLOCK_SIZE  = 32
  integer, public, parameter :: Q4_0_BLOCK_BYTES = 18

  public :: fp16_to_real32_bits
  public :: q4_0_row_bytes, q4_0_dequant_block, q4_0_dequant_row
  public :: q4_0_dot_f32, q4_0_matvec_f32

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

end module quant
