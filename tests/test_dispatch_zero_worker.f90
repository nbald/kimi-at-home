program test_dispatch_zero_worker
  use iso_fortran_env, only: real32
  use shmem
  use dispatch, only: dispatch_t, dispatch_init, dispatch_free, &
       dispatch_send, dispatch_wait, dispatch_shutdown
  use worker, only: worker_state_t, worker_loop
  implicit none

  integer, parameter :: TEST_EMBD = 8
  integer, parameter :: TEST_USED = 2

  type(dispatch_t) :: d
  type(worker_state_t) :: ws
  integer :: me, npes, n_workers
  logical :: ok

  call shmem_init()
  me = shmem_my_pe()
  npes = shmem_n_pes()

  if (npes < 3) then
    if (me == 0) write(*, '(a)') 'FAIL: test_dispatch_zero_worker needs at least 3 PEs'
    call shmem_finalize()
    error stop 1
  end if

  n_workers = npes - 1
  call dispatch_init(d, n_workers, TEST_EMBD, TEST_USED)
  call shmem_barrier_all()

  ok = .true.
  if (me == 0) then
    ok = run_zero_worker_round(d, n_workers)
  else
    ws%w_id = me
    ws%n_embd = TEST_EMBD
    ws%n_ff = 1
    ws%n_moe_layers = 1
    ws%n_total = 0
    call worker_loop(ws, d)
  end if

  call shmem_barrier_all()
  call dispatch_free(d)

  if (me == 0) then
    if (ok) then
      write(*, '(a)') 'PASS dispatch zero-worker responses clear stale slots'
    else
      call shmem_finalize()
      error stop 1
    end if
  end if

  call shmem_finalize()

contains

  logical function run_zero_worker_round(d, n_workers) result(ok)
    type(dispatch_t), intent(inout) :: d
    integer, intent(in) :: n_workers
    real(real32) :: h_norm(TEST_EMBD)
    real(real32) :: w_wts(TEST_USED, n_workers)
    integer :: w_nsel(n_workers), w_lids(TEST_USED, n_workers)
    integer :: i

    ok = .true.
    do i = 1, TEST_EMBD
      h_norm(i) = real(i, real32)
    end do

    w_nsel = 0
    w_lids = -1
    w_wts = -1.0_real32

    d%resp_out(1:n_workers * TEST_EMBD) = 12345.0_real32
    call dispatch_send(d, h_norm, w_nsel, w_lids, w_wts, 1)
    call dispatch_wait(d)

    if (any(d%resp_out(1:n_workers * TEST_EMBD) /= 0.0_real32)) then
      ok = .false.
      write(*, '(a)') 'FAIL: inactive worker response slot kept stale data'
      call print_response_slots(d, n_workers)
    end if

    call dispatch_shutdown(d)
  end function

  subroutine print_response_slots(d, n_workers)
    type(dispatch_t), intent(in) :: d
    integer, intent(in) :: n_workers
    integer :: w, off

    do w = 1, n_workers
      off = (w - 1) * TEST_EMBD
      write(*, '(a,i0,a,*(f8.1,1x))') '  worker ', w, ': ', &
           d%resp_out(off + 1:off + TEST_EMBD)
    end do
  end subroutine

end program test_dispatch_zero_worker
