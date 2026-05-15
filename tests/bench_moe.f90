program bench_moe
  use shmem
  use iso_c_binding
  use iso_fortran_env, only: int8, int32, int64, real32, real64
  use quant, only: q4_0_matvec_f32, q4_0_row_bytes
  implicit none

  integer, parameter :: EXP_COLS = 32
  integer, parameter :: EXP_ROWS = 32
  integer, parameter :: N_LAYERS = 60
  integer, parameter :: WARMUP = 5
  integer, parameter :: ITERS = 20
  integer, parameter :: MAX_WORKERS = 8
  integer, parameter :: TIMEOUT_POLLS = 500000000

  integer(c_int) :: me, npes, n_workers
  type(c_ptr) :: flag_cp, act_cp, rflag_cp, rout_cp
  integer(c_int), contiguous, pointer :: req_flag(:), resp_flags(:)
  real(c_float), contiguous, pointer :: req_act(:), resp_out(:)

  integer(int8), allocatable :: expert_q4(:)
  real(real32), allocatable :: activation(:), merged(:), local_out(:)
  real(real32) :: weight
  integer :: il, iter, w, j, poll, roff, global_layer
  integer(c_int) :: fbuf(1)
  integer(c_size_t) :: act_n, out_n
  integer(int64) :: t0, t1, trate
  real(real64) :: iter_us, sum_us, min_us, max_us
  logical :: timeout

  call shmem_init()
  me = shmem_my_pe()
  npes = shmem_n_pes()
  n_workers = npes - 1

  if (n_workers < 1 .or. n_workers > MAX_WORKERS) then
    if (me == 0) print '(A,I0,A)', &
      'ERROR: need 2-9 PEs (got ', npes, ')'
    call shmem_finalize()
    stop
  end if

  flag_cp  = shmem_malloc(4_c_size_t)
  act_cp   = shmem_malloc(int(EXP_COLS, c_size_t) * 4_c_size_t)
  rflag_cp = shmem_malloc(int(MAX_WORKERS, c_size_t) * 4_c_size_t)
  rout_cp  = shmem_malloc(int(EXP_ROWS * MAX_WORKERS, c_size_t) * 4_c_size_t)

  call c_f_pointer(flag_cp, req_flag, [1])
  call c_f_pointer(act_cp, req_act, [EXP_COLS])
  call c_f_pointer(rflag_cp, resp_flags, [MAX_WORKERS])
  call c_f_pointer(rout_cp, resp_out, [EXP_ROWS * MAX_WORKERS])

  req_flag(1) = 0
  resp_flags = 0

  weight = 1.0_real32 / real(n_workers, real32)
  act_n = int(EXP_COLS, c_size_t)
  out_n = int(EXP_ROWS, c_size_t)
  call system_clock(count_rate=trate)

  if (me == 0) then
    allocate(activation(EXP_COLS), merged(EXP_ROWS))
    call random_number(activation)
  else
    allocate(expert_q4(q4_0_row_bytes(EXP_COLS) * EXP_ROWS))
    allocate(local_out(EXP_ROWS))
    call fill_q4(expert_q4)
  end if

  call shmem_barrier_all()

  if (me == 0) then
    print '(A)', '================================================================'
    print '(A,I0,A,I0,A)', &
      'MoE dispatch bench: 1 engine + ', n_workers, ' workers, ', N_LAYERS, ' layers'
    print '(A,I0,A,I0,A,I0,A,I0)', &
      'Expert: ', EXP_COLS, 'x', EXP_ROWS, ' Q4_0  Warmup: ', WARMUP, '  Iters: ', ITERS
    print '(A)', '================================================================'
  end if

  global_layer = 0
  sum_us = 0.0_real64
  min_us = 1.0d12
  max_us = 0.0_real64
  timeout = .false.

  do iter = 1, WARMUP + ITERS
    call shmem_barrier_all()

    if (me == 0) then
      call system_clock(t0)

      do il = 1, N_LAYERS
        global_layer = global_layer + 1

        do w = 1, n_workers
          call shmem_float_put_nbi(req_act, activation, act_n, w)
        end do
        call shmem_quiet()
        fbuf(1) = global_layer
        do w = 1, n_workers
          call shmem_int_put_nbi(req_flag, fbuf, 1_c_size_t, w)
        end do
        call shmem_quiet()

        do w = 1, n_workers
          poll = 0
          do while (resp_flags(w) < global_layer)
            poll = poll + 1
            if (poll > TIMEOUT_POLLS) then
              print '(A,I0,A,I0)', 'TIMEOUT: worker ', w, ' layer ', global_layer
              timeout = .true.
              exit
            end if
          end do
          if (timeout) exit
        end do
        if (timeout) exit

        merged = 0.0_real32
        do w = 1, n_workers
          roff = (w - 1) * EXP_ROWS
          do j = 1, EXP_ROWS
            merged(j) = merged(j) + weight * resp_out(roff + j)
          end do
        end do
      end do

      call system_clock(t1)

      if (.not. timeout .and. iter > WARMUP) then
        iter_us = real(t1 - t0, real64) / real(trate, real64) * 1.0d6
        sum_us = sum_us + iter_us
        if (iter_us < min_us) min_us = iter_us
        if (iter_us > max_us) max_us = iter_us
      end if

    else
      do il = 1, N_LAYERS
        global_layer = global_layer + 1

        poll = 0
        do while (req_flag(1) < global_layer)
          poll = poll + 1
          if (poll > TIMEOUT_POLLS) then
            print '(A,I0,A,I0)', 'WORKER ', me, ' TIMEOUT layer ', global_layer
            timeout = .true.
            exit
          end if
        end do
        if (timeout) exit

        call q4_0_matvec_f32(expert_q4, req_act, EXP_COLS, EXP_ROWS, local_out)

        roff = (me - 1) * EXP_ROWS + 1
        call shmem_float_put_nbi(resp_out(roff:roff+EXP_ROWS-1), local_out, &
                                 out_n, 0_c_int)
        call shmem_quiet()
        fbuf(1) = global_layer
        call shmem_int_put_nbi(resp_flags(me:me), fbuf, 1_c_size_t, 0_c_int)
        call shmem_quiet()
      end do
    end if

    if (timeout) exit
  end do

  if (me == 0 .and. .not. timeout) then
    print '(A)', ''
    print '(A,F9.1,A)', '  Per layer avg: ', sum_us / ITERS / N_LAYERS, ' us'
    print '(A,F9.1,A)', '  Per layer min: ', min_us / N_LAYERS, ' us'
    print '(A,F9.1,A)', '  Per layer max: ', max_us / N_LAYERS, ' us'
    print '(A,F9.1,A,I0,A)', &
      '  Total avg:     ', sum_us / ITERS, ' us (', N_LAYERS, ' layers)'
    print '(A)', ''
    if (sum_us / ITERS / N_LAYERS < 200.0d0) then
      print '(A)', 'GATE PASS: overhead < 200 us/layer'
    else
      print '(A,F9.1,A)', &
        'GATE FAIL: ', sum_us / ITERS / N_LAYERS, ' us/layer (target < 200)'
    end if
    if (any(merged /= 0.0_real32)) then
      print '(A)', 'Merge: OK (non-zero output)'
    else
      print '(A)', 'Merge: WARN (all-zero output)'
    end if
  end if

  if (timeout) then
    call shmem_finalize()
    error stop 'dispatch timeout'
  end if

  if (me == 0) deallocate(activation, merged)
  if (me /= 0) deallocate(expert_q4, local_out)

  call shmem_free(flag_cp)
  call shmem_free(act_cp)
  call shmem_free(rflag_cp)
  call shmem_free(rout_cp)
  call shmem_finalize()

contains

  subroutine fill_q4(blocks)
    integer(int8), intent(out) :: blocks(:)
    integer :: i
    do i = 1, size(blocks)
      blocks(i) = int(mod(i * 7 + 13, 256) - 128, int8)
    end do
  end subroutine

end program bench_moe
