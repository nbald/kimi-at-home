program bench_shmem
  use shmem_f
  use iso_c_binding
  implicit none

  integer, parameter :: WARMUP  = 50
  integer, parameter :: ITERS   = 500
  integer, parameter :: N_SIZES = 5
  integer(c_size_t), parameter :: sizes(N_SIZES) = &
      [1024_c_size_t, 7168_c_size_t, 28672_c_size_t, 57344_c_size_t, 229376_c_size_t]
  character(len=12), parameter :: labels(N_SIZES) = &
      ['1 KiB       ', '7 KiB (h/2) ', '28 KiB (1t) ', '56 KiB (rt) ', '224 KiB (8t)']

  integer(c_int) :: me, npes, i, s
  integer(c_size_t) :: nbytes, nelems
  type(c_ptr) :: send_cptr, recv_cptr
  real(c_float), pointer :: send_buf(:), recv_buf(:)
  integer(c_size_t) :: max_bytes

  integer(c_int64_t) :: t0, t1, rate
  real(c_double) :: elapsed_us, min_us, max_us, sum_us, avg_us
  real(c_double) :: bw_mbs
  real(c_double) :: all_times(ITERS)

  call shmem_init()
  me   = shmem_my_pe()
  npes = shmem_n_pes()

  if (npes < 2) then
    if (me == 0) print '(A)', 'Need >= 2 PEs. Run with: oshrun -np 2 --host a:1,b:1 ...'
    call shmem_finalize()
    stop
  end if

  if (me == 0) then
    print '(A)', '================================================================'
    print '(A,I0,A)', 'OpenSHMEM put benchmark: ', npes, ' PEs'
    print '(A,I0,A,I0,A)', 'Warmup: ', WARMUP, '  Iters: ', ITERS
    print '(A)', '================================================================'
    print '(A)', ''
    print '(A)', 'Size         |  avg (us) |  min (us) |  max (us) |  BW (MB/s)'
    print '(A)', '-------------|-----------|-----------|-----------|------------'
  end if

  call system_clock(count_rate=rate)

  max_bytes = sizes(N_SIZES)
  send_cptr = shmem_align(64_c_size_t, max_bytes)
  recv_cptr = shmem_align(64_c_size_t, max_bytes)
  call c_f_pointer(send_cptr, send_buf, [max_bytes / 4])
  call c_f_pointer(recv_cptr, recv_buf, [max_bytes / 4])

  do s = 1, N_SIZES
    nbytes = sizes(s)
    nelems = nbytes / 4_c_size_t

    ! Init buffers
    send_buf(1:nelems) = real(me + 1, c_float)
    recv_buf(1:nelems) = 0.0_c_float

    call shmem_barrier_all()

    ! --- Warmup: PE 0 puts to PE 1 ---
    do i = 1, WARMUP
      if (me == 0) then
        call shmem_float_put(recv_buf, send_buf, nelems, 1_c_int)
        call shmem_quiet()
      end if
      call shmem_barrier_all()
    end do

    ! --- Timed: PE 0 puts to PE 1 ---
    do i = 1, ITERS
      call shmem_barrier_all()
      if (me == 0) then
        call system_clock(t0)
        call shmem_float_put(recv_buf, send_buf, nelems, 1_c_int)
        call shmem_quiet()
        call system_clock(t1)
        all_times(i) = real(t1 - t0, c_double) / real(rate, c_double) * 1.0d6
      end if
    end do

    if (me == 0) then
      min_us = all_times(1)
      max_us = all_times(1)
      sum_us = 0.0d0
      do i = 1, ITERS
        sum_us = sum_us + all_times(i)
        if (all_times(i) < min_us) min_us = all_times(i)
        if (all_times(i) > max_us) max_us = all_times(i)
      end do
      avg_us = sum_us / real(ITERS, c_double)
      bw_mbs = real(nbytes, c_double) / avg_us  ! bytes/us = MB/s

      print '(A12,A,F9.2,A,F9.2,A,F9.2,A,F10.1)', &
          labels(s), ' | ', avg_us, ' | ', min_us, ' | ', max_us, ' | ', bw_mbs
    end if

    ! Verify last transfer
    call shmem_barrier_all()
    if (me == 1) then
      if (abs(recv_buf(1) - 1.0_c_float) > 0.001_c_float) then
        print '(A,I0,A,F8.3)', 'FAIL at size ', nbytes, ': got ', recv_buf(1)
      end if
    end if
  end do

  if (me == 0) then
    print '(A)', ''
    print '(A)', 'Sizes: 1t = 1 token (7168 * F32), rt = round-trip, 8t = 8 tokens'
  end if

  call shmem_free(send_cptr)
  call shmem_free(recv_cptr)
  call shmem_finalize()
end program bench_shmem
