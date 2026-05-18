program test_dispatch_init
  use iso_c_binding, only: c_associated
  use shmem
  use dispatch, only: dispatch_t, dispatch_init, dispatch_free
  implicit none

  integer, parameter :: TEST_EMBD = 8
  integer, parameter :: TEST_USED = 2
  integer, parameter :: EXPECTED_MAX_WORKERS = 16

  type(dispatch_t) :: d
  character(len=64) :: mode
  integer :: me, npes, n_workers

  call shmem_init()
  me = shmem_my_pe()
  npes = shmem_n_pes()

  mode = 'valid'
  if (command_argument_count() >= 1) call get_command_argument(1, mode)

  select case (trim(mode))
  case ('valid')
    if (npes < 2) then
      if (me == 0) write(*, '(a)') 'FAIL: valid mode needs at least 2 PEs'
      call shmem_finalize()
      error stop 1
    end if
    n_workers = npes - 1
    call dispatch_init(d, n_workers, TEST_EMBD, TEST_USED)
    call assert_valid_dispatch(d, n_workers)
    call dispatch_free(d)
    call assert_freed_dispatch(d)
    if (me == 0) write(*, '(a)') 'PASS dispatch_init valid'
    call shmem_finalize()

  case ('too_many_workers')
    call dispatch_init(d, EXPECTED_MAX_WORKERS + 1, TEST_EMBD, TEST_USED)
    if (me == 0) write(*, '(a)') 'FAIL: dispatch_init accepted too many workers'
    call dispatch_free(d)
    call shmem_finalize()
    error stop 1

  case default
    if (me == 0) write(*, '(a,a)') 'FAIL: unknown mode ', trim(mode)
    call shmem_finalize()
    error stop 1
  end select

contains

  subroutine assert_valid_dispatch(d, n_workers)
    type(dispatch_t), intent(in) :: d
    integer, intent(in) :: n_workers

    if (.not. d%ready) call fail('dispatch not ready')
    if (d%n_workers /= n_workers) call fail('n_workers not recorded')
    if (d%n_embd /= TEST_EMBD) call fail('n_embd not recorded')
    if (d%n_used /= TEST_USED) call fail('n_used not recorded')
    if (.not. c_associated(d%flag_cp)) call fail('req_flag allocation is NULL')
    if (.not. c_associated(d%act_cp)) call fail('req_act allocation is NULL')
    if (.not. c_associated(d%nsel_cp)) call fail('req_nsel allocation is NULL')
    if (.not. c_associated(d%ids_cp)) call fail('req_ids allocation is NULL')
    if (.not. c_associated(d%wts_cp)) call fail('req_wts allocation is NULL')
    if (.not. c_associated(d%layer_cp)) call fail('req_layer allocation is NULL')
    if (.not. c_associated(d%rflag_cp)) call fail('resp_flags allocation is NULL')
    if (.not. c_associated(d%rout_cp)) call fail('resp_out allocation is NULL')
    if (.not. c_associated(d%rflag_w_cps(n_workers))) call fail('worker flag pointer is NULL')
    if (size(d%req_act) /= TEST_EMBD) call fail('req_act shape mismatch')
    if (size(d%req_ids) /= TEST_USED) call fail('req_ids shape mismatch')
    if (size(d%req_wts) /= TEST_USED) call fail('req_wts shape mismatch')
    if (size(d%resp_flags) /= EXPECTED_MAX_WORKERS) call fail('resp_flags shape mismatch')
    if (size(d%resp_out) /= TEST_EMBD * EXPECTED_MAX_WORKERS) call fail('resp_out shape mismatch')
    if (d%req_flag(1) /= 0) call fail('req_flag not zeroed')
    if (d%req_nsel(1) /= 0) call fail('req_nsel not zeroed')
    if (d%req_layer(1) /= 0) call fail('req_layer not zeroed')
    if (any(d%resp_flags /= 0)) call fail('resp_flags not zeroed')
  end subroutine

  subroutine assert_freed_dispatch(d)
    type(dispatch_t), intent(in) :: d

    if (d%ready) call fail('dispatch still ready after free')
    if (associated(d%req_flag)) call fail('req_flag pointer still associated after free')
    if (associated(d%req_act)) call fail('req_act pointer still associated after free')
    if (c_associated(d%flag_cp)) call fail('req_flag c_ptr still associated after free')
    if (c_associated(d%rout_cp)) call fail('resp_out c_ptr still associated after free')
  end subroutine

  subroutine fail(message)
    character(len=*), intent(in) :: message
    write(*, '(a,i0,a,a)') 'PE ', me, ': FAIL: ', trim(message)
    call shmem_finalize()
    error stop 1
  end subroutine

end program test_dispatch_init
