module ggml_oracle
  use iso_c_binding
  implicit none
  private

  integer, parameter, public :: QK = 32
  integer(c_size_t), parameter, public :: BS_Q4_0 = 18  ! sizeof(block_q4_0)
  integer(c_size_t), parameter, public :: BS_Q8_0 = 34  ! sizeof(block_q8_0)
  integer(c_size_t), parameter, public :: BS_Q8_1 = 36  ! sizeof(block_q8_1)

  public :: oracle_cpu_init
  public :: oracle_quantize_q8_0, oracle_quantize_q8_1
  public :: oracle_dequantize_q4_0, oracle_dequantize_q8_0
  public :: oracle_vec_dot_q4_0_q8_0, oracle_vec_dot_q8_0_q8_0
  public :: ref_rmsnorm, ref_rope_yarn_normal
  public :: ref_gemv_q8_0, ref_gemv_q4_0

  interface
    subroutine oracle_cpu_init() bind(C, name='ggml_cpu_init')
    end subroutine

    subroutine oracle_quantize_q8_0(x, y, k) &
        bind(C, name='quantize_row_q8_0')
      import :: c_float, c_ptr, c_int64_t
      real(c_float), intent(in) :: x(*)
      type(c_ptr), value :: y
      integer(c_int64_t), value :: k
    end subroutine

    subroutine oracle_quantize_q8_1(x, y, k) &
        bind(C, name='quantize_row_q8_1')
      import :: c_float, c_ptr, c_int64_t
      real(c_float), intent(in) :: x(*)
      type(c_ptr), value :: y
      integer(c_int64_t), value :: k
    end subroutine

    subroutine oracle_dequantize_q4_0(x, y, k) &
        bind(C, name='dequantize_row_q4_0')
      import :: c_float, c_ptr, c_int64_t
      type(c_ptr), value :: x
      real(c_float), intent(out) :: y(*)
      integer(c_int64_t), value :: k
    end subroutine

    subroutine oracle_dequantize_q8_0(x, y, k) &
        bind(C, name='dequantize_row_q8_0')
      import :: c_float, c_ptr, c_int64_t
      type(c_ptr), value :: x
      real(c_float), intent(out) :: y(*)
      integer(c_int64_t), value :: k
    end subroutine

    subroutine oracle_vec_dot_q4_0_q8_0(n, s, bs, vx, bx, vy, by, nrc) &
        bind(C, name='ggml_vec_dot_q4_0_q8_0')
      import :: c_int, c_float, c_size_t, c_ptr
      integer(c_int), value :: n
      real(c_float) :: s(*)
      integer(c_size_t), value :: bs
      type(c_ptr), value :: vx
      integer(c_size_t), value :: bx
      type(c_ptr), value :: vy
      integer(c_size_t), value :: by
      integer(c_int), value :: nrc
    end subroutine

    subroutine oracle_vec_dot_q8_0_q8_0(n, s, bs, vx, bx, vy, by, nrc) &
        bind(C, name='ggml_vec_dot_q8_0_q8_0')
      import :: c_int, c_float, c_size_t, c_ptr
      integer(c_int), value :: n
      real(c_float) :: s(*)
      integer(c_size_t), value :: bs
      type(c_ptr), value :: vx
      integer(c_size_t), value :: bx
      type(c_ptr), value :: vy
      integer(c_size_t), value :: by
      integer(c_int), value :: nrc
    end subroutine
  end interface

contains

  subroutine ref_rmsnorm(x, w, out, n, eps)
    integer, intent(in) :: n
    real(4), intent(in) :: x(n), w(n)
    real(4), intent(out) :: out(n)
    real(4), intent(in) :: eps
    real(4) :: ss
    integer :: i
    ss = 0.0
    do i = 1, n
      ss = ss + x(i) * x(i)
    end do
    ss = 1.0 / sqrt(ss / real(n) + eps)
    do i = 1, n
      out(i) = x(i) * ss * w(i)
    end do
  end subroutine

  subroutine ref_rope_yarn_normal(x, out, n_dims, pos, freq_base, &
       freq_scale, ext_factor, attn_factor, beta_fast, beta_slow, &
       n_ctx_orig)
    integer, intent(in) :: n_dims, pos, n_ctx_orig
    real(4), intent(in) :: x(n_dims)
    real(4), intent(out) :: out(n_dims)
    real(4), intent(in) :: freq_base, freq_scale, ext_factor
    real(4), intent(in) :: attn_factor, beta_fast, beta_slow

    real(4) :: corr_lo, corr_hi, pair_idx
    real(4) :: theta_ext, theta_int, ramp_y, ramp_mix, theta_final
    real(4) :: angle, cs, sn, mscale
    integer :: i, half, j
    real(4), parameter :: PI = 3.14159265358979323846

    half = n_dims / 2
    corr_lo = max(0.0, real(floor(real(n_dims) * &
         log(real(n_ctx_orig) / (beta_fast * 2.0 * PI)) / &
         (2.0 * log(freq_base))), 4))
    corr_hi = min(real(half - 1), real(ceiling(real(n_dims) * &
         log(real(n_ctx_orig) / (beta_slow * 2.0 * PI)) / &
         (2.0 * log(freq_base))), 4))

    mscale = attn_factor * (1.0 + 0.1 * log(1.0 / freq_scale))

    do i = 1, half
      pair_idx = real(i - 1)
      theta_ext = freq_base ** (-(2.0 * pair_idx) / real(n_dims))
      theta_int = freq_scale * theta_ext

      theta_final = theta_int
      if (ext_factor /= 0.0) then
        ramp_y = (pair_idx - corr_lo) / max(0.001, corr_hi - corr_lo)
        ramp_mix = (1.0 - min(1.0, max(0.0, ramp_y))) * ext_factor
        theta_final = theta_int * (1.0 - ramp_mix) + theta_ext * ramp_mix
      end if

      angle = real(pos) * theta_final
      cs = cos(angle) * mscale
      sn = sin(angle) * mscale
      j = 2 * (i - 1) + 1
      out(j)     = x(j) * cs - x(j + 1) * sn
      out(j + 1) = x(j) * sn + x(j + 1) * cs
    end do
  end subroutine

  subroutine ref_gemv_q8_0(w_ptr, rows, cols, x, y)
    type(c_ptr), intent(in) :: w_ptr
    integer, intent(in) :: rows, cols
    real(4), intent(in) :: x(cols)
    real(4), intent(out) :: y(rows)
    integer(1), pointer :: w_bytes(:)
    integer(c_int) :: n
    integer(c_size_t) :: bs_f, bx_w, by_q
    type(c_ptr) :: row_ptr, q_ptr
    integer(c_int64_t) :: k64
    integer :: r, nb, row_bytes
    integer(1), allocatable, target :: q8_buf(:)

    nb = cols / QK
    row_bytes = nb * int(BS_Q8_0)
    n = int(cols, c_int)
    bs_f = 4_c_size_t
    bx_w = BS_Q8_0
    by_q = BS_Q8_0

    allocate(q8_buf(nb * int(BS_Q8_0)))
    k64 = int(cols, c_int64_t)
    q_ptr = c_loc(q8_buf(1))
    call oracle_quantize_q8_0(x, q_ptr, k64)

    call c_f_pointer(w_ptr, w_bytes, [rows * row_bytes])
    do r = 1, rows
      row_ptr = c_loc(w_bytes((r-1)*row_bytes + 1))
      call oracle_vec_dot_q8_0_q8_0(n, y(r:r), bs_f, row_ptr, bx_w, &
           q_ptr, by_q, 1_c_int)
    end do
    deallocate(q8_buf)
  end subroutine

  subroutine ref_gemv_q4_0(w_ptr, rows, cols, x, y)
    type(c_ptr), intent(in) :: w_ptr
    integer, intent(in) :: rows, cols
    real(4), intent(in) :: x(cols)
    real(4), intent(out) :: y(rows)
    integer(1), pointer :: w_bytes(:)
    integer(c_int) :: n
    integer(c_size_t) :: bs_f, bx_w, by_q
    type(c_ptr) :: row_ptr, q_ptr
    integer(c_int64_t) :: k64
    integer :: r, nb, row_bytes
    integer(1), allocatable, target :: q8_buf(:)

    nb = cols / QK
    row_bytes = nb * int(BS_Q4_0)
    n = int(cols, c_int)
    bs_f = 4_c_size_t
    bx_w = BS_Q4_0
    by_q = BS_Q8_0

    allocate(q8_buf(nb * int(BS_Q8_0)))
    k64 = int(cols, c_int64_t)
    q_ptr = c_loc(q8_buf(1))
    call oracle_quantize_q8_0(x, q_ptr, k64)

    call c_f_pointer(w_ptr, w_bytes, [rows * row_bytes])
    do r = 1, rows
      row_ptr = c_loc(w_bytes((r-1)*row_bytes + 1))
      call oracle_vec_dot_q4_0_q8_0(n, y(r:r), bs_f, row_ptr, bx_w, &
           q_ptr, by_q, 1_c_int)
    end do
    deallocate(q8_buf)
  end subroutine

end module ggml_oracle
