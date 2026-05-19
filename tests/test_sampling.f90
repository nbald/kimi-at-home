program test_sampling
  use sampling, only: sampling_params_t, sampling_init, sample_token
  use iso_fortran_env, only: real32
  implicit none

  type(sampling_params_t) :: sp
  integer :: top_ids(5), token, i, counts(5)
  real(real32) :: top_vals(5)

  top_ids  = [100, 200, 300, 400, 500]
  top_vals = [10.0, 9.0, 8.0, 7.0, 6.0]

  write(*,'(a)') '=== test_sampling ==='

  write(*,'(a)', advance='no') 'greedy (temp=0): '
  call sampling_init(sp, 0.0_real32, 1.0_real32, 0, 42)
  token = sample_token(sp, top_ids, top_vals, 5)
  if (token /= 100) then
    write(*,'(a,i0)') 'FAIL: expected 100 got ', token; error stop
  end if
  write(*,'(a)') 'PASS'

  write(*,'(a)', advance='no') 'temp=1.0, top_p=1.0: '
  call sampling_init(sp, 1.0_real32, 1.0_real32, 0, 42)
  counts = 0
  do i = 1, 1000
    token = sample_token(sp, top_ids, top_vals, 5)
    if (token == 100) counts(1) = counts(1) + 1
    if (token == 200) counts(2) = counts(2) + 1
    if (token == 300) counts(3) = counts(3) + 1
    if (token == 400) counts(4) = counts(4) + 1
    if (token == 500) counts(5) = counts(5) + 1
  end do
  write(*,'(5(i4,1x))') counts
  if (counts(1) <= counts(5)) then
    write(*,'(a)') 'FAIL: token 100 should dominate'; error stop
  end if
  if (counts(1) < 500) then
    write(*,'(a)') 'FAIL: token 100 should be >50% at temp=1'; error stop
  end if
  write(*,'(a)') 'PASS (token 100 dominates as expected)'

  write(*,'(a)', advance='no') 'temp=0.5 (sharper): '
  call sampling_init(sp, 0.5_real32, 1.0_real32, 0, 42)
  counts = 0
  do i = 1, 1000
    token = sample_token(sp, top_ids, top_vals, 5)
    if (token == 100) counts(1) = counts(1) + 1
    if (token == 200) counts(2) = counts(2) + 1
  end do
  write(*,'(2(i4,1x))') counts(1:2)
  if (counts(1) < 800) then
    write(*,'(a)') 'FAIL: at temp=0.5, token 100 should be >80%'; error stop
  end if
  write(*,'(a)') 'PASS (low temp concentrates on top)'

  write(*,'(a)', advance='no') 'top_p=0.5: '
  call sampling_init(sp, 1.0_real32, 0.5_real32, 0, 42)
  counts = 0
  do i = 1, 1000
    token = sample_token(sp, top_ids, top_vals, 5)
    if (token == 100) counts(1) = counts(1) + 1
    if (token == 200) counts(2) = counts(2) + 1
    if (token == 300) counts(3) = counts(3) + 1
    if (token == 400) counts(4) = counts(4) + 1
    if (token == 500) counts(5) = counts(5) + 1
  end do
  write(*,'(5(i4,1x))') counts
  if (counts(4) + counts(5) > 50) then
    write(*,'(a)') 'FAIL: low-prob tokens should be rare with top_p=0.5'; error stop
  end if
  write(*,'(a)') 'PASS (top_p filters low-prob tokens)'

  write(*,'(a)', advance='no') 'top_k=2: '
  call sampling_init(sp, 1.0_real32, 1.0_real32, 2, 42)
  counts = 0
  do i = 1, 1000
    token = sample_token(sp, top_ids, top_vals, 5)
    if (token == 100) counts(1) = counts(1) + 1
    if (token == 200) counts(2) = counts(2) + 1
    if (token == 300) counts(3) = counts(3) + 1
    if (token == 400) counts(4) = counts(4) + 1
    if (token == 500) counts(5) = counts(5) + 1
  end do
  write(*,'(5(i4,1x))') counts
  if (counts(3) + counts(4) + counts(5) > 0) then
    write(*,'(a)') 'FAIL: top_k=2 should only sample from top 2'; error stop
  end if
  write(*,'(a)') 'PASS (top_k restricts candidates)'

  write(*,'(a)', advance='no') 'seed reproducibility: '
  call sampling_init(sp, 1.0_real32, 0.9_real32, 0, 12345)
  counts(1) = sample_token(sp, top_ids, top_vals, 5)
  counts(2) = sample_token(sp, top_ids, top_vals, 5)
  counts(3) = sample_token(sp, top_ids, top_vals, 5)
  call sampling_init(sp, 1.0_real32, 0.9_real32, 0, 12345)
  counts(4) = sample_token(sp, top_ids, top_vals, 5)
  counts(5) = sample_token(sp, top_ids, top_vals, 5)
  if (counts(1) /= counts(4) .or. counts(2) /= counts(5)) then
    write(*,'(a)') 'FAIL: same seed should give same sequence'
    write(*,'(a,3(i0,1x),a,2(i0,1x))') '  seq1: ', counts(1:3), ' seq2: ', counts(4:5)
    error stop
  end if
  write(*,'(a)') 'PASS'

  write(*,'(a)') 'All sampling tests PASS'
end program
