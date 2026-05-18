program test_oracle_sanity
  use iso_c_binding
  use ggml_oracle
  implicit none

  integer, parameter :: N = 256
  real(4) :: x(N), y_deq(N), y_ref(N), w(N), y_norm(N)
  integer(1), allocatable, target :: q8_buf(:), q8_buf2(:)
  type(c_ptr) :: q8_ptr, q8_ptr2
  integer(c_int64_t) :: k64
  real(4) :: dot_result, manual_dot, err, maxerr
  integer :: i, nb, pass, fail

  pass = 0; fail = 0
  nb = N / QK
  call oracle_cpu_init()

  ! --- Test 1: Q8_0 quantize + dequantize roundtrip ---
  do i = 1, N
    x(i) = sin(real(i) * 0.1) * 2.0
  end do
  allocate(q8_buf(nb * int(BS_Q8_0)))
  k64 = int(N, c_int64_t)
  q8_ptr = c_loc(q8_buf(1))
  call oracle_quantize_q8_0(x, q8_ptr, k64)
  call oracle_dequantize_q8_0(q8_ptr, y_deq, k64)

  maxerr = 0.0
  do i = 1, N
    err = abs(x(i) - y_deq(i))
    if (err > maxerr) maxerr = err
  end do
  if (maxerr < 0.05) then
    write(*,'(a,f8.5)') '  PASS  q8_0 roundtrip max_err=', maxerr
    pass = pass + 1
  else
    write(*,'(a,f8.5)') '  FAIL  q8_0 roundtrip max_err=', maxerr
    fail = fail + 1
  end if

  ! --- Test 2: Q8_0 vec_dot vs manual ---
  allocate(q8_buf2(nb * int(BS_Q8_0)))
  q8_ptr2 = c_loc(q8_buf2(1))
  do i = 1, N
    y_deq(i) = cos(real(i) * 0.07) * 1.5
  end do
  call oracle_quantize_q8_0(y_deq, q8_ptr2, k64)

  block
    real(4), target :: dot_arr(1)
    call oracle_vec_dot_q8_0_q8_0(int(N, c_int), dot_arr, &
         4_c_size_t, q8_ptr, BS_Q8_0, q8_ptr2, BS_Q8_0, 1_c_int)
    dot_result = dot_arr(1)
  end block

  manual_dot = sum(x * y_deq)
  err = abs(dot_result - manual_dot) / max(abs(manual_dot), 1e-10)
  if (err < 0.05) then
    write(*,'(a,f10.4,a,f10.4,a,f8.5)') &
         '  PASS  q8_dot oracle=', dot_result, ' manual=', manual_dot, &
         ' rel_err=', err
    pass = pass + 1
  else
    write(*,'(a,f10.4,a,f10.4,a,f8.5)') &
         '  FAIL  q8_dot oracle=', dot_result, ' manual=', manual_dot, &
         ' rel_err=', err
    fail = fail + 1
  end if

  ! --- Test 3: RMSNorm reference ---
  do i = 1, N
    w(i) = 1.0 + real(i) * 0.001
  end do
  call ref_rmsnorm(x, w, y_norm, N, 1.0e-5)
  err = abs(sum(y_norm * y_norm) / N - sum(w * w) / N)
  if (all(abs(y_norm) < 100.0) .and. any(y_norm /= 0.0)) then
    write(*,'(a,f10.4,a,f10.4)') &
         '  PASS  rmsnorm L2=', sqrt(sum(y_norm*y_norm)), &
         ' first=', y_norm(1)
    pass = pass + 1
  else
    write(*,'(a)') '  FAIL  rmsnorm produced zeros or NaN'
    fail = fail + 1
  end if

  ! --- Test 4: RoPE YaRN reference ---
  block
    integer, parameter :: ND = 64
    real(4) :: xr(ND), yr(ND), l2_in, l2_out
    do i = 1, ND
      xr(i) = sin(real(i) * 0.3)
    end do
    l2_in = sqrt(sum(xr*xr))
    call ref_rope_yarn_normal(xr, yr, ND, 5, 50000.0, &
         1.0/64.0, 1.0, 0.70627, 32.0, 1.0, 4096)
    l2_out = sqrt(sum(yr*yr))
    err = abs(l2_in - l2_out) / l2_in
    if (err < 0.01 .and. any(yr /= xr)) then
      write(*,'(a,f8.4,a,f8.4,a,f8.5)') &
           '  PASS  rope L2_in=', l2_in, ' L2_out=', l2_out, &
           ' rel_err=', err
      pass = pass + 1
    else
      write(*,'(a,f8.4,a,f8.4)') &
           '  FAIL  rope L2_in=', l2_in, ' L2_out=', l2_out
      fail = fail + 1
    end if
  end block

  deallocate(q8_buf, q8_buf2)

  write(*,*)
  write(*,'(a,i0,a,i0,a,i0)') 'TOTAL: ', pass, ' pass, ', fail, &
       ' fail / ', pass + fail
  if (fail > 0) error stop 'ORACLE SANITY FAILED'
  write(*,'(a)') 'ALL ORACLE SANITY TESTS PASSED'
end program test_oracle_sanity
