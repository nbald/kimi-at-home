program test_dispatch_timeout
  use iso_fortran_env, only: real32
  use shmem
  use dispatch, only: dispatch_t, dispatch_init, dispatch_free, &
       dispatch_send, dispatch_wait
  implicit none

  integer, parameter :: TEST_EMBD = 8
  integer, parameter :: TEST_USED = 2
  integer, parameter :: TEST_TIMEOUT_MS = 50

  type(dispatch_t) :: d
  integer :: me, npes
  logical :: ok

  call shmem_init()
  me = shmem_my_pe()
  npes = shmem_n_pes()

  if (npes < 2) then
    if (me == 0) write(*, '(a)') 'FAIL: test_dispatch_timeout needs at least 2 PEs'
    call shmem_finalize()
    error stop 1
  end if

  call dispatch_init(d, 1, TEST_EMBD, TEST_USED)
  call shmem_barrier_all()

  ok = .true.
  if (me == 0) ok = run_timeout_round(d)

  call shmem_barrier_all()
  call dispatch_free(d)

  if (me == 0) then
    if (ok) then
      write(*, '(a)') 'PASS dispatch_wait reports worker timeout'
    else
      call shmem_finalize()
      error stop 1
    end if
  end if

  call shmem_finalize()

contains

  logical function run_timeout_round(d) result(ok)
    type(dispatch_t), intent(inout) :: d
    real(real32) :: h_norm(TEST_EMBD)
    real(real32) :: w_wts(TEST_USED, 1)
    integer :: w_nsel(1), w_lids(TEST_USED, 1)
    logical :: wait_ok
    integer :: i

    do i = 1, TEST_EMBD
      h_norm(i) = real(i, real32)
    end do
    w_nsel = 0
    w_lids = -1
    w_wts = 0.0_real32

    call dispatch_send(d, h_norm, w_nsel, w_lids, w_wts, 1)
    call dispatch_wait(d, timeout_ms=TEST_TIMEOUT_MS, ok=wait_ok)

    ok = .not. wait_ok
    if (.not. ok) then
      write(*, '(a)') 'FAIL: dispatch_wait returned success without a worker response'
    end if
  end function

end program test_dispatch_timeout
