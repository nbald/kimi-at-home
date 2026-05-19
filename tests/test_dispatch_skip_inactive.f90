program test_dispatch_skip_inactive
  use iso_c_binding, only: c_f_pointer, c_int, c_int32_t, c_size_t
  use iso_fortran_env, only: real32
  use shmem
  use dispatch, only: dispatch_t, dispatch_init, dispatch_free, dispatch_send, &
       dispatch_wait, c_ptr_add, SHMEM_CMP_GT
  implicit none

  integer, parameter :: TEST_EMBD = 4
  integer, parameter :: TEST_USED = 1
  integer, parameter :: N_WORKERS = 2

  type(dispatch_t) :: d
  integer :: me, npes
  logical :: ok

  call shmem_init()
  me = shmem_my_pe()
  npes = shmem_n_pes()

  if (npes < 3) then
    if (me == 0) write(*, '(a)') 'FAIL: test_dispatch_skip_inactive needs at least 3 PEs'
    call shmem_finalize()
    error stop 1
  end if

  call dispatch_init(d, N_WORKERS, TEST_EMBD, TEST_USED)
  call shmem_barrier_all()

  select case (me)
  case (0)
    ok = run_controller(d)
  case (1)
    call serve_request(d, expected_request=1, expected_layer=11, value=10.0_real32)
    call shmem_barrier_all()
    call shmem_barrier_all()
    if (d%req_flag(1) /= 1) call fail('worker 1 was woken while inactive in round 2')
  case (2)
    call shmem_barrier_all()
    if (d%req_flag(1) /= 0) call fail('worker 2 was woken while inactive in round 1')
    call serve_request(d, expected_request=2, expected_layer=22, value=20.0_real32)
    call shmem_barrier_all()
  case default
    call shmem_barrier_all()
    call shmem_barrier_all()
  end select

  call shmem_barrier_all()
  call dispatch_free(d)

  if (me == 0) then
    if (ok) then
      write(*, '(a)') 'PASS dispatch skips inactive workers and clears local slots'
    else
      call shmem_finalize()
      error stop 1
    end if
  end if

  call shmem_finalize()

contains

  logical function run_controller(d) result(ok)
    type(dispatch_t), intent(inout) :: d
    real(real32) :: h_norm(TEST_EMBD)
    real(real32) :: w_wts(TEST_USED, N_WORKERS)
    integer :: w_nsel(N_WORKERS), w_lids(TEST_USED, N_WORKERS)
    integer :: i

    ok = .true.
    do i = 1, TEST_EMBD
      h_norm(i) = real(i, real32)
    end do
    w_lids = 0
    w_wts = 1.0_real32

    d%resp_out(1:N_WORKERS * TEST_EMBD) = -99.0_real32
    w_nsel = [1, 0]
    call dispatch_send(d, h_norm, w_nsel, w_lids, w_wts, 11)
    if (d%n_active /= 1 .or. d%active_workers(1) /= 1) then
      write(*, '(a)') 'FAIL: round 1 active worker list is wrong'
      ok = .false.
    end if
    call dispatch_wait(d)
    ok = ok .and. expect_response_slot(d, worker_id=1, value=10.0_real32)
    ok = ok .and. expect_zero_slot(d, worker_id=2)
    call shmem_barrier_all()

    d%resp_out(1:N_WORKERS * TEST_EMBD) = -88.0_real32
    w_nsel = [0, 1]
    call dispatch_send(d, h_norm, w_nsel, w_lids, w_wts, 22)
    if (d%n_active /= 1 .or. d%active_workers(1) /= 2) then
      write(*, '(a)') 'FAIL: round 2 active worker list is wrong'
      ok = .false.
    end if
    call dispatch_wait(d)
    ok = ok .and. expect_zero_slot(d, worker_id=1)
    ok = ok .and. expect_response_slot(d, worker_id=2, value=20.0_real32)
    call shmem_barrier_all()
  end function

  subroutine serve_request(d, expected_request, expected_layer, value)
    type(dispatch_t), intent(in) :: d
    integer, intent(in) :: expected_request, expected_layer
    real(real32), intent(in) :: value
    real(real32) :: response(TEST_EMBD)
    integer(c_int) :: fbuf(1)
    integer(c_int), contiguous, pointer :: my_rflag(:)
    integer :: i, off, request_id

    call shmem_int32_wait_until(d%req_flag(1), SHMEM_CMP_GT, 0_c_int32_t)
    request_id = d%req_flag(1)
    if (request_id /= expected_request) call fail('unexpected request id')
    if (d%req_layer(1) /= expected_layer) call fail('unexpected layer id')
    if (d%req_nsel(1) /= 1) call fail('unexpected selected expert count')

    do i = 1, TEST_EMBD
      response(i) = value + real(i, real32)
    end do
    off = (me - 1) * TEST_EMBD + 1
    call shmem_float_put_nbi(d%resp_out(off:off + TEST_EMBD - 1), &
         response, int(TEST_EMBD, c_size_t), 0_c_int)
    call c_f_pointer(c_ptr_add(d%rflag_cp, int(me - 1, c_size_t) * 4_c_size_t), &
         my_rflag, [1])
    fbuf(1) = request_id
    call shmem_putmem_nbi(my_rflag, fbuf, 4_c_size_t, 0_c_int)
    call shmem_quiet()
  end subroutine

  logical function expect_response_slot(d, worker_id, value) result(ok)
    type(dispatch_t), intent(in) :: d
    integer, intent(in) :: worker_id
    real(real32), intent(in) :: value
    integer :: i, off

    ok = .true.
    off = (worker_id - 1) * TEST_EMBD
    do i = 1, TEST_EMBD
      if (d%resp_out(off + i) /= value + real(i, real32)) ok = .false.
    end do
    if (.not. ok) write(*, '(a,i0)') 'FAIL: unexpected response slot for worker ', worker_id
  end function

  logical function expect_zero_slot(d, worker_id) result(ok)
    type(dispatch_t), intent(in) :: d
    integer, intent(in) :: worker_id
    integer :: off

    off = (worker_id - 1) * TEST_EMBD
    ok = all(d%resp_out(off + 1:off + TEST_EMBD) == 0.0_real32)
    if (.not. ok) write(*, '(a,i0)') 'FAIL: inactive response slot was not cleared for worker ', worker_id
  end function

  subroutine fail(msg)
    character(len=*), intent(in) :: msg
    write(*, '(a,i0,a,a)') 'FAIL: PE ', me, ': ', trim(msg)
    call shmem_finalize()
    error stop 1
  end subroutine

end program test_dispatch_skip_inactive
